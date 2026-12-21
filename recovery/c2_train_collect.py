"""C2 Data Collection & Matched-Budget Multi-Seed Trainer (P0-B, P0-C, and P1).

Subcommands:
  1. `collect_post_slip`     : Collect strictly post-override (0..24) slip recovery rollouts
                               under isolated OSMesa environments (works for both DEV and P1
                               held-out tasks libero5/libero9 using their own frozen models).
  2. `collect_normal_explore`: P0-C matched-time clean exploration rollouts on the EXACT same
                               0..24 initial states using the same action generator, branch
                               count, length, and recording initial grasp-state differences.
  3. `train_matched`         : Matched multi-seed training (default seeds 42, 123, 456) for
                               `expert` (512 clean), `post_slip` (435 shared clean + 77 slip),
                               and optionally `normal_explore` (435 shared clean + 77 clean-explore).
                               Enforces identical init_sha256, expert normalization, first 435
                               windows per update, fixed epoch 80, grouped seed split, and
                               optional verified reuse of existing seed-42 matched pairs.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import fcntl
from recovery.c1_protocol import obs_sha256
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from recal_dp.models.forward_world_model import ActionConditionedWorldModel, load_world_model
from recal_dp.train_world_model import MultiHorizonTransitionDataset, load_libero_visual_episodes, split_episodes
from recovery.a3_step_reset import new_visual_env
from recovery.c2_metrics import (
    DEV_TASKS,
    HORIZONS,
    NEW_TASKS,
    file_sha256,
    require,
    verify_matched_arm_metas,
)
from recovery.collect import features, sample, step, write_json
from recovery.gate3_ood_wm import (
    copy_norm_buffers,
    eval_loader,
    infinite_loader,
    sample_explore_chunk,
    split_segments_by_seed,
)
from recovery.stage2b_protocol import check_seeds, read_segments
from scripts.settled_replay import ForkState

ROOT = Path(__file__).resolve().parents[1]


def resolve_task_checkpoints(task: str, model_root: Path) -> Dict[str, Path]:
    tid = int(task[-1])
    ck = model_root / "checkpoints"
    return {
        "dp": ck / f"baseline1_dp_libero_10_task{tid}_visual/best.pt",
        "encoder": ck / f"visual_stage_dp_libero_10_task{tid}/latest.pt",
        "wm": ck / f"world_model_libero_10_task{tid}_stage_dp_seed42/best.pt",
    }


@contextmanager
def locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def frozen_weights(task, model_root):
    ck = resolve_task_checkpoints(task, model_root)
    weights = {key: file_sha256(path) for key, path in ck.items()}
    if task in NEW_TASKS:
        cal = json.loads((model_root / "calibration.json").read_text())
        require(
            cal["task"] == task
            and cal["weights"] == weights
            and cal["ids"] == list(range(25))
            and all((p.parent / ".done").is_file() for p in ck.values()),
            "Unfrozen P1 models",
        )
    return weights


def checked_cache(path, task, weights, normal=False, post_sha=None):
    segments = read_segments(path, task, 0, 25, 20, 4, 32)
    sidecar = path.with_suffix(".meta.json")
    if not sidecar.is_file():
        # Only P0-B uses the verified legacy cache. No inferred branch IDs for P0-C.
        require(not normal and task in {"libero2", "libero3"}, "Missing C2 cache provenance")
        manifest = ROOT / "checkpoints/stage2b_matched_1123329" / task / "pair.json"
        require(file_sha256(path) == json.loads(manifest.read_text())["source_sha256"], "Unknown historical cache")
        return segments, None
    meta = json.loads(sidecar.read_text())
    kind = "normal_explore" if normal else "post_slip"
    require(
        meta["protocol"] == f"c2_{kind}_collect_v2"
        and meta["renderer"] == "osmesa"
        and meta["task"] == task
        and meta["weights_sha256"] == weights
        and meta["cache_sha256"] == file_sha256(path),
        "Cache or model mismatch",
    )
    if normal:
        require(post_sha and meta["post_slip_cache_sha256"] == post_sha, "Unpaired P0-C caches")
    with np.load(path, allow_pickle=False) as z:
        ids = z["branch_ids"]
    require(
        ids.shape == (len(segments),) and ids.dtype.kind in "iu" and np.all((ids >= 0) & (ids < 4)),
        "Invalid branch IDs",
    )
    keys = set()
    for seg, idx in zip(segments, ids):
        seg["branch"] = int(idx)
        keys.add((seg["seed"], int(idx)))
    require(len(keys) == len(segments), "Repeated branch ID")
    return segments, meta


def load_task_policy_encoder_wm(task: str, model_root: Path, device: torch.device):
    import triton  # noqa: F401
    from recal_dp.eval_peer_baselines import load_libero_b1
    from recal_dp.train_world_model import load_frozen_libero_obs_encoder

    tid = int(task[-1])
    ckpts = resolve_task_checkpoints(task, model_root)
    for k, p in ckpts.items():
        require(p.is_file(), f"Missing {k} checkpoint for {task}: {p}")

    policy = load_libero_b1("libero_10", tid, model_root, device).policy
    enc, enc_used = load_frozen_libero_obs_encoder(
        model_root, "libero_10", tid, "stage_dp", device, visual_ckpt_override=str(ckpts["encoder"])
    )
    base_wm, base_meta = load_world_model(str(ckpts["wm"]), device)
    return policy, enc, base_wm, base_meta, ckpts, enc_used


def save_segment_cache(
    cache_path: Path,
    task: str,
    segments: List[Dict],
    start_seed: int,
    max_seed_exclusive: int,
    target_slips: int,
    n_branches: int,
    post_steps: int,
    meta_payload: Optional[dict] = None,
) -> Path:
    require(len(segments) >= 4, f"Too few segments ({len(segments)}) for {task}")
    check_seeds([x["seed"] for x in segments], start_seed, max_seed_exclusive, target_slips, n_branches)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "config_json": np.array(
            json.dumps([task, start_seed, max_seed_exclusive, target_slips, n_branches, post_steps])
        ),
        "n_segments": np.array(len(segments), dtype=np.int64),
        "segment_seeds": np.array([s["seed"] for s in segments], dtype=np.int64),
    }
    require(
        not cache_path.exists() and not cache_path.with_suffix(".meta.json").exists(),
        f"Refusing to overwrite {cache_path}",
    )
    save_dict["branch_ids"] = np.asarray([ep["branch"] for ep in segments], dtype=np.int64)
    for i, ep in enumerate(segments):
        save_dict[f"exo_{i}"] = ep["exo"].astype(np.float32)
        save_dict[f"prop_{i}"] = ep["prop"].astype(np.float32)
        save_dict[f"act_{i}"] = ep["action"].astype(np.float32)

    tmp = cache_path.with_suffix(f".{os.getpid()}.part.npz")
    np.savez_compressed(tmp, **save_dict)
    tmp.replace(cache_path)

    if meta_payload is not None:
        meta_payload = dict(meta_payload, cache_sha256=file_sha256(cache_path))
        write_json(cache_path.with_suffix(".meta.json"), meta_payload)
    return cache_path


def _extract_grasp_state(env, raw_obs: dict) -> dict:
    eef = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64)
    grip = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float64)
    obj_dz = {}
    for k in getattr(env, "target_pos_keys", []):
        if k in raw_obs and k in getattr(env, "init_obj_z", {}):
            obj_dz[k] = round(float(raw_obs[k][2] - env.init_obj_z[k]), 5)
    return {
        "eef_pos": [round(float(x), 5) for x in eef],
        "gripper_qpos": [round(float(x), 5) for x in grip],
        "obj_z_delta": obj_dz,
    }


def _run_explore_branches_from_fork(
    env,
    policy,
    enc,
    act_std: np.ndarray,
    base_obs: dict,
    base_hist: list,
    seed: int,
    n_branches: int,
    post_steps: int,
    device: torch.device,
) -> List[Dict]:
    """Fork `n_branches` diverse 32-step exploratory trajectories from exact `ForkState(env)`."""
    snap = ForkState(env)
    segs: List[Dict] = []
    for b_idx in range(n_branches):
        snap.restore()
        rng = np.random.default_rng(9100000 + 100 * seed + b_idx)
        torch.manual_seed(9100000 + 100 * seed + b_idx)
        b_obs = base_obs
        b_hist = deque(base_hist, maxlen=2)
        b_q = deque()
        exo_l, prop_l, act_l = [], [], []

        for step_j in range(post_steps):
            require(int(env.slip_steps_remaining) == 0, "Override unexpectedly active during explore branch")
            v, p = features(b_obs, enc, device)
            if not b_q:
                dp_chunk = sample(policy, b_hist, device)
                if step_j == 0:
                    chunk = sample_explore_chunk(rng, dp_chunk, act_std, kind=b_idx % 4)
                elif step_j == 8 and (b_idx % 2 == 1):
                    chunk = sample_explore_chunk(rng, dp_chunk, act_std, kind=None)
                else:
                    chunk = dp_chunk
                b_q.extend(chunk)
            cmd = b_q.popleft()
            exo_l.append(v.astype(np.float32))
            prop_l.append(p.astype(np.float32))
            act_l.append(cmd.astype(np.float32))
            b_obs, done, ok = step(env, cmd, True)
            b_hist.append(b_obs)
            if done or ok:
                break

        if len(act_l) > max(HORIZONS) + 2:
            segs.append(
                {
                    "seed": int(seed),
                    "branch": b_idx,
                    "exo": np.stack(exo_l, axis=0),
                    "prop": np.stack(prop_l, axis=0),
                    "action": np.stack(act_l, axis=0),
                }
            )
    return segs


# ---------------------------------------------------------------------------
# Subcommand 1: Collect Post-Slip Rollouts (0..24, isolated OSMesa envs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_collect_post_slip(args) -> None:
    task = args.task
    require(task in DEV_TASKS | NEW_TASKS and task.startswith("libero"), f"Unsupported LIBERO task: {task}")
    require(
        0 <= args.start < args.stop <= 25,
        f"Development collection must stay inside [0, 25): [{args.start}, {args.stop})",
    )
    device = torch.device(args.device)
    model_root = args.model_root if task in NEW_TASKS else ROOT

    policy, enc, base_wm, _, ckpts, _ = load_task_policy_encoder_wm(task, model_root, device)
    act_std = base_wm.act_std.cpu().numpy()

    segments: List[Dict] = []
    seed_records: List[dict] = []
    slipped_seeds = 0
    limit = 670
    t0 = time.time()

    for seed in range(args.start, args.stop):
        if slipped_seeds >= args.target_slips:
            break
        env = new_visual_env(task, "slip")
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(770000 + seed)
            env.env.seed(seed)
            _, raw = env.reset(init_state_idx=seed)
            obs = env.extract_visual_obs(raw)
            hist = deque([obs, obs], maxlen=2)
            q = deque()
            onset_hash = None
            reached = False
            fork_t = -1
            last_raw = raw

            for t in range(limit):
                if env.perturbation_step >= 0 and env.slip_steps_remaining == 0:
                    reached = True
                    fork_t = t
                    break
                if not q:
                    q.extend(sample(policy, hist, device))
                cmd = q.popleft()
                _, _, done, info = env.step(cmd)
                last_raw = info["obs_dict"]
                obs = env.extract_visual_obs(last_raw)
                hist.append(obs)
                if env.perturbation_step == t + 1:
                    onset_hash = obs_sha256(obs)
                if done or info.get("success", False):
                    break

            if not reached:
                seed_records.append(
                    {
                        "seed": seed,
                        "collected": False,
                        "reason": "no_post_override_slip",
                        "onset": int(env.perturbation_step),
                    }
                )
                continue

            require(onset_hash and fork_t == int(env.perturbation_step) + 8, "Unexpected slip interval")
            grasp_st = _extract_grasp_state(env, last_raw)
            segs = _run_explore_branches_from_fork(
                env, policy, enc, act_std, obs, list(hist), seed, args.n_branches, args.post_steps, device
            )
            if segs:
                slipped_seeds += 1
                segments.extend(segs)
                seed_records.append(
                    {
                        "seed": seed,
                        "collected": True,
                        "onset_step": int(env.perturbation_step),
                        "fork_step": int(fork_t),
                        "onset_hash": onset_hash,
                        "n_branches": len(segs),
                        "branch_lengths": [len(s["action"]) for s in segs],
                        "grasp_state": grasp_st,
                    }
                )
                print(
                    f"[C2-PostSlip | {task}] {slipped_seeds}/{args.target_slips} seed={seed} "
                    f"onset={env.perturbation_step} fork_t={fork_t} segs={len(segments)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
            else:
                seed_records.append(
                    {
                        "seed": seed,
                        "collected": False,
                        "reason": "branches_too_short",
                        "onset": int(env.perturbation_step),
                    }
                )
        finally:
            env.close()

    meta = {
        "protocol": "c2_post_slip_collect_v2",
        "task": task,
        "renderer": os.environ.get("MUJOCO_GL", "unknown"),
        "seed_bounds": [args.start, args.stop],
        "target_slips": args.target_slips,
        "collected_slips": slipped_seeds,
        "n_segments": len(segments),
        "n_branches": args.n_branches,
        "post_steps": args.post_steps,
        "weights_sha256": {k: file_sha256(p) for k, p in ckpts.items()},
        "seed_records": seed_records,
    }
    save_segment_cache(
        args.out,
        task,
        segments,
        args.start,
        args.stop,
        args.target_slips,
        args.n_branches,
        args.post_steps,
        meta_payload=meta,
    )
    print(f"[C2-PostSlip | {task}] Done: {slipped_seeds} seeds, {len(segments)} segments -> {args.out}", flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: P0-C Collect Matched Normal-Explore Rollouts (0..24, clean env)
# ---------------------------------------------------------------------------


def balance_segment_budgets(
    post_slip_segs: List[Dict], normal_explore_segs: List[Dict], min_len: int = max(HORIZONS) + 3,
) -> Tuple[List[Dict], List[Dict], dict]:
    """Deterministically match BOTH segment pools to exact common seeds, branch counts, and lengths.

    Guarantees identical valid transition window count across K in {1, 4, 8} on every seed.
    """
    ps_by_s: Dict[int, List[Dict]] = {}
    ne_by_s: Dict[int, List[Dict]] = {}
    for s in post_slip_segs:
        ps_by_s.setdefault(int(s["seed"]), []).append(s)
    for s in normal_explore_segs:
        ne_by_s.setdefault(int(s["seed"]), []).append(s)

    common_seeds = sorted(set(ps_by_s.keys()) & set(ne_by_s.keys()))
    require(len(common_seeds) >= 2, f"Too few common seeds between post_slip and normal_explore: {common_seeds}")

    bal_ps, bal_ne = [], []
    per_seed_audit = {}
    for seed in common_seeds:
        p_list, n_list = ps_by_s[seed], ne_by_s[seed]
        by_id = lambda seq: {s["branch"]: s for s in seq}
        ps, ne = by_id(p_list), by_id(n_list)
        require(len(ps) == len(p_list) and len(ne) == len(n_list), "Duplicate branch per seed")
        matched = sorted(ps.keys() & ne.keys())
        kept_lens = []
        for i in matched:
            L = min(len(ps[i]["action"]), len(ne[i]["action"]))
            if L < min_len:
                continue
            bal_ps.append(
                {
                    "seed": seed,
                    "branch": i,
                    "exo": ps[i]["exo"][:L].copy(),
                    "prop": ps[i]["prop"][:L].copy(),
                    "action": ps[i]["action"][:L].copy(),
                }
            )
            bal_ne.append(
                {
                    "seed": seed,
                    "branch": i,
                    "exo": ne[i]["exo"][:L].copy(),
                    "prop": ne[i]["prop"][:L].copy(),
                    "action": ne[i]["action"][:L].copy(),
                }
            )
            kept_lens.append(L)
        if kept_lens:
            per_seed_audit[str(seed)] = {
                "ps_orig_branches": len(p_list),
                "ne_orig_branches": len(n_list),
                "matched_branches": len(kept_lens),
                "matched_lengths": kept_lens,
                "matched_branch_ids": [
                    i for i in matched if min(len(ps[i]["action"]), len(ne[i]["action"])) >= min_len
                ],
            }

    require(len(per_seed_audit) >= 2, "Too few usable matched initial states")
    # Verify exact transition window parity via MultiHorizonTransitionDataset window count formula
    max_h = max(HORIZONS)
    win_ps = sum(max(0, len(s["action"]) - max_h - 1) for s in bal_ps)
    win_ne = sum(max(0, len(s["action"]) - max_h - 1) for s in bal_ne)
    require(win_ps == win_ne and win_ps > 0, f"Budget balance mismatch: {win_ps} vs {win_ne}")

    summary = {
        "ps_orig_seeds": sorted(ps_by_s.keys()),
        "ne_orig_seeds": sorted(ne_by_s.keys()),
        "common_matched_seeds": sorted(int(k) for k in per_seed_audit.keys()),
        "n_common_seeds": len(per_seed_audit),
        "n_matched_segments_each": len(bal_ps),
        "n_matched_windows_each": int(win_ps),
        "per_seed": per_seed_audit,
    }
    return bal_ps, bal_ne, summary


@torch.no_grad()
def run_collect_normal_explore(args) -> None:
    task = args.task
    require(task in DEV_TASKS | NEW_TASKS and task.startswith("libero"), f"Unsupported LIBERO task: {task}")
    device = torch.device(args.device)
    model_root = args.model_root if task in NEW_TASKS else ROOT

    ps_segs, pm = checked_cache(args.post_slip_cache, task, frozen_weights(task, model_root))
    require(pm is not None, "P0-C requires fresh, branch-indexed post-slip data")
    target_seeds = sorted({s["seed"] for s in ps_segs})
    ps_fork_info = {rec["seed"]: rec for rec in pm["seed_records"] if rec["collected"]}
    require(set(ps_fork_info) == set(target_seeds), "Missing matched onset record")

    policy, enc, base_wm, _, ckpts, _ = load_task_policy_encoder_wm(task, model_root, device)
    act_std = base_wm.act_std.cpu().numpy()

    segments: List[Dict] = []
    seed_records: List[dict] = []
    limit = 670
    t0 = time.time()

    for seed in target_seeds:
        slip = ps_fork_info[seed]
        matched_fork_t = slip["fork_step"]
        ps_grasp = slip["grasp_state"]
        require(0 < slip["onset_step"] == matched_fork_t - 8, "Invalid paired fork time")

        # Step 2: Run CLEAN (no perturbation) env to exact matched_fork_t, then run identical explore branches
        env = new_visual_env(task, "none")
        try:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(770000 + seed)
            env.env.seed(seed)
            _, raw = env.reset(init_state_idx=seed)
            obs = env.extract_visual_obs(raw)
            hist = deque([obs, obs], maxlen=2)
            q = deque()
            reached = False
            last_raw = raw

            for t in range(min(limit, matched_fork_t + 1)):
                if t == slip["onset_step"]:
                    require(obs_sha256(obs) == slip["onset_hash"], f"Slip/normal prefix drift at seed {seed}")
                if t == matched_fork_t:
                    reached = True
                    break
                if not q:
                    q.extend(sample(policy, hist, device))
                _, _, done, info = env.step(q.popleft())
                last_raw = info["obs_dict"]
                obs = env.extract_visual_obs(last_raw)
                hist.append(obs)
                if done or info.get("success", False):
                    break

            if not reached:
                seed_records.append(
                    {
                        "seed": seed,
                        "collected": False,
                        "reason": "clean_finished_before_matched_fork_step",
                        "matched_fork_step": matched_fork_t,
                        "clean_end_step": t + 1,
                    }
                )
                continue

            ne_grasp = _extract_grasp_state(env, last_raw)
            segs = _run_explore_branches_from_fork(
                env, policy, enc, act_std, obs, list(hist), seed, args.n_branches, args.post_steps, device
            )
            if segs:
                segments.extend(segs)
                seed_records.append(
                    {
                        "seed": seed,
                        "collected": True,
                        "matched_fork_step": matched_fork_t,
                        "n_branches": len(segs),
                        "branch_lengths": [len(s["action"]) for s in segs],
                        "normal_explore_grasp_state": ne_grasp,
                        "post_slip_grasp_state": ps_grasp,
                    }
                )
                print(
                    f"[C2-NormalExplore | {task}] seed={seed} fork_t={matched_fork_t} "
                    f"segs={len(segments)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )
            else:
                seed_records.append(
                    {
                        "seed": seed,
                        "collected": False,
                        "reason": "branches_too_short",
                        "matched_fork_step": matched_fork_t,
                    }
                )
        finally:
            env.close()

    # Record matched budget audit against post_slip_cache right away
    _, _, budget_audit = balance_segment_budgets(ps_segs, segments)
    meta = {
        "protocol": "c2_normal_explore_collect_v2",
        "task": task,
        "renderer": os.environ.get("MUJOCO_GL", "unknown"),
        "post_slip_cache": str(args.post_slip_cache),
        "post_slip_cache_sha256": file_sha256(args.post_slip_cache),
        "n_segments_raw": len(segments),
        "budget_match_preview": budget_audit,
        "weights_sha256": {k: file_sha256(p) for k, p in ckpts.items()},
        "seed_records": seed_records,
    }
    save_segment_cache(args.out, task, segments, 0, 25, 20, args.n_branches, args.post_steps, meta_payload=meta)
    print(
        f"[C2-NormalExplore | {task}] Done: {len(segments)} raw segments | "
        f"common_seeds={budget_audit['n_common_seeds']} matched_windows={budget_audit['n_matched_windows_each']} -> {args.out}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 3: Matched Multi-Seed Training (P0-B, P0-C, and P1)
# ---------------------------------------------------------------------------


def _train_single_arm(
    task: str,
    arm_name: str,
    clean_eps: List[Dict],
    extra_segments: Optional[List[Dict]],
    base_wm: ActionConditionedWorldModel,
    base_meta: dict,
    encoder_ckpt_used: str,
    out_ckpt: Path,
    device: torch.device,
    seed: int,
    epochs: int = 80,
    batch_size: int = 512,
    lr: float = 1e-3,
    ood_ratio: float = 0.15,
    extra_source_sha: Optional[str] = None,
) -> dict:
    """Train one matched arm with exact shared first-435 expert windows, init, and fixed epoch 80."""
    require(arm_name in ("expert", "post_slip", "normal_explore"), f"Unknown arm: {arm_name}")
    if out_ckpt.exists():
        raise FileExistsError(f"Refusing to overwrite existing matched checkpoint: {out_ckpt}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    tr_clean, va_clean = split_episodes(clean_eps, val_ratio=0.1, seed=42)
    ds_tr_clean = MultiHorizonTransitionDataset(tr_clean, horizons=HORIZONS)
    ds_va_clean = MultiHorizonTransitionDataset(va_clean, horizons=HORIZONS)

    # Freeze data membership across initialization seeds (including the historical seed-42 pair).
    require(
        extra_segments is not None and len(extra_segments) > 0, "Matched training requires reference extra_segments"
    )
    tr_ood, va_ood = split_segments_by_seed(extra_segments, val_ratio=0.15, seed=42)
    ds_tr_ood = MultiHorizonTransitionDataset(tr_ood, horizons=HORIZONS)
    ds_va_ood = MultiHorizonTransitionDataset(va_ood, horizons=HORIZONS)

    n_ood_bs = max(1, int(round(batch_size * ood_ratio)))  # 77 for batch_size=512, ood_ratio=0.15
    n_clean_bs = max(1, batch_size - n_ood_bs)  # 435

    is_expert = arm_name == "expert"
    filler = ds_tr_clean if is_expert else ds_tr_ood

    def gen(offset: int) -> torch.Generator:
        return torch.Generator().manual_seed(seed + offset)

    # Identical generator(seed+1) guarantees the first 435 windows are IDENTICAL per update across arms!
    clean_loader = DataLoader(
        ds_tr_clean,
        batch_size=n_clean_bs,
        generator=gen(1),
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
    )
    require(
        len(clean_loader) > 0 and len(filler) > 0 and len(ds_va_ood) > 0,
        "Insufficient transitions for training/val",
    )

    if len(filler) >= n_ood_bs:
        ood_loader = DataLoader(
            filler,
            batch_size=n_ood_bs,
            generator=gen(2),
            shuffle=True,
            drop_last=True,
            num_workers=1,
            pin_memory=True,
        )
    else:
        sampler = RandomSampler(
            filler, generator=gen(3), replacement=True, num_samples=max(n_ood_bs * 4, len(ds_tr_ood))
        )
        ood_loader = DataLoader(
            filler,
            batch_size=n_ood_bs,
            generator=gen(2),
            sampler=sampler,
            drop_last=True,
            num_workers=1,
            pin_memory=True,
        )

    va_clean_loader = DataLoader(ds_va_clean, batch_size=batch_size, shuffle=False, num_workers=1)
    va_ood_loader = DataLoader(ds_va_ood, batch_size=batch_size, shuffle=False, num_workers=1)

    # Identical weight initialization across all arms of the same seed
    torch.manual_seed(seed)
    model = ActionConditionedWorldModel(
        exo_dim=base_wm.exo_dim,
        prop_dim=base_wm.prop_dim,
        action_dim=7,
        horizons=HORIZONS,
        hidden_dim=int(base_meta.get("hidden_dim", 256)),
        dropout=0.05,
        wrist_slice=base_meta.get("wrist_slice", None),
    ).to(device)
    copy_norm_buffers(model, base_wm)
    init_hash = hashlib.sha256(
        b"".join(t.detach().cpu().numpy().tobytes() for t in model.state_dict().values())
    ).hexdigest()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ood_iter = infinite_loader(ood_loader)
    t0 = time.time()

    torch.manual_seed(seed + 10)
    total_updates = 0
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_steps = 0
        for b_clean in clean_loader:
            b_ood = next(ood_iter)
            batch = {
                key: torch.cat([b_clean[key], b_ood[key]], dim=0).to(device, non_blocking=True) for key in b_clean
            }
            loss = 0.0
            for k in HORIZONS:
                lk, _, _ = model.compute_horizon_loss(
                    k,
                    batch[f"v_prev_{k}"],
                    batch[f"v_curr_{k}"],
                    batch["v_next"],
                    batch[f"p_prev_{k}"],
                    batch[f"p_curr_{k}"],
                    batch["p_next"],
                    batch[f"acts_{k}"],
                )
                loss = loss + lk
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss += float(loss.item())
            n_steps += 1
            total_updates += 1
        sched.step()
        tr_loss /= max(1, n_steps)

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            vc = eval_loader(model, va_clean_loader, device)
            vo = eval_loader(model, va_ood_loader, device)
            require(np.isfinite(vc) and np.isfinite(vo), f"Non-finite validation loss at ep={ep}")
            print(
                f"[C2-Train | {task} | s={seed} | {arm_name:14s}] Ep {ep:2d}/{epochs} | "
                f"tr={tr_loss:.4f} | va_clean={vc:.4f} | va_extra={vo:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    vc_final, vo_final = vc, vo
    ood_seeds_all = sorted({int(s["seed"]) for s in extra_segments})
    tr_ood_seeds = [] if is_expert else sorted({int(s["seed"]) for s in tr_ood})
    va_ood_seeds = sorted({int(s["seed"]) for s in va_ood})

    payload = {
        "epoch": epochs,
        "benchmark": base_meta.get("benchmark", "libero"),
        "tag": f"{task}_c2_{arm_name}",
        "exo_dim": base_wm.exo_dim,
        "prop_dim": base_wm.prop_dim,
        "action_dim": 7,
        "horizons": HORIZONS,
        "hidden_dim": int(base_meta.get("hidden_dim", 256)),
        "dropout": 0.05,
        "wrist_slice": base_meta.get("wrist_slice", None),
        "encoder_source": base_meta.get("encoder_source", "stage_dp"),
        "encoder_ckpt": encoder_ckpt_used,
        "encoder_sha256": file_sha256(encoder_ckpt_used) if Path(encoder_ckpt_used).is_file() else None,
        "split_seed": 42,
        "lr": lr,
        "ood_ratio": 0.0 if is_expert else (n_ood_bs / batch_size),
        "matched_arm": arm_name,
        "init_sha256": init_hash,
        "selection": "fixed_final",
        "updates": total_updates,
        "batch_size": batch_size,
        "seed": int(seed),
        "train_ood_seeds": tr_ood_seeds,
        "validation_ood_seeds": va_ood_seeds,
        "ood_seeds": ood_seeds_all,
        "n_ood_seeds": len(ood_seeds_all),
        "n_clean_tr": len(ds_tr_clean),
        "n_ood_tr": 0 if is_expert else len(ds_tr_ood),
        "extra_source_sha256": extra_source_sha,
        "clean_val_mse": vc_final,
        "ood_val_mse": vo_final,
        "model_state_dict": model.state_dict(),
    }
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_ckpt.with_suffix(".part.pt")
    torch.save(payload, tmp)
    tmp.replace(out_ckpt)
    return payload


def run_train_matched(args) -> None:
    task = args.task
    require(task in DEV_TASKS | NEW_TASKS and task.startswith("libero"), f"Unsupported task: {task}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    model_root = args.model_root if task in NEW_TASKS else ROOT

    arms = list(args.arms)
    require("expert" in arms and "post_slip" in arms, "Arms must include 'expert' and 'post_slip'")
    has_ne = "normal_explore" in arms

    require((args.epochs, args.batch_size, args.lr) == (80, 512, 1e-3), "Use frozen training settings")
    require(len(set(args.seeds)) == len(args.seeds) and set(args.seeds) <= {42, 123, 456}, "Bad training seeds")
    require(
        sorted(arms) == sorted(["expert", "post_slip"] + (["normal_explore"] if has_ne else [])),
        "Unexpected training arms",
    )
    weights = frozen_weights(task, model_root)
    ps_segs, ps_meta = checked_cache(args.post_slip_cache, task, weights)
    require((ps_meta is not None) == (has_ne or task in NEW_TASKS), "Unexpected calibration source for phase")
    ps_sha = file_sha256(args.post_slip_cache)
    ne_segs = None
    ne_sha = None
    budget_summary = None

    if has_ne:
        require(task in {"libero2", "libero3"}, "Normal exploration is a P0-C control")
        require(
            args.normal_explore_cache is not None and args.normal_explore_cache.is_file(),
            "P0-C requires --normal_explore_cache",
        )
        ne_segs_raw, _ = checked_cache(args.normal_explore_cache, task, weights, normal=True, post_sha=ps_sha)
        ne_sha = file_sha256(args.normal_explore_cache)
        ps_segs, ne_segs, budget_summary = balance_segment_budgets(ps_segs, ne_segs_raw)
        print(
            f"[C2-Train | {task}] P0-C Balanced Budgets: common_seeds={budget_summary['n_common_seeds']}, "
            f"segs_each={budget_summary['n_matched_segments_each']}, windows_each={budget_summary['n_matched_windows_each']}",
            flush=True,
        )

    ckpts = resolve_task_checkpoints(task, model_root)
    base_wm, base_meta = load_world_model(str(ckpts["wm"]), device)
    tid = int(task[-1])
    import triton  # Load before LIBERO/LLVM, as in Gate 3.

    clean_eps, _, _, enc_used = load_libero_visual_episodes(
        ROOT, "libero_10", tid, "stage_dp", device, visual_ckpt_override=str(ckpts["encoder"])
    )

    task_out: Path = args.out_root / task
    task_out.mkdir(parents=True, exist_ok=True)
    contract = dict(
        task=task,
        weights=weights,
        arms=sorted(arms),
        post_slip=ps_sha,
        normal_explore=ne_sha,
        budget=budget_summary,
        split_seed=42,
        trainer=file_sha256(__file__),
    )
    manifest = task_out / "training.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == contract, "Training inputs changed; use a new tag")
    else:
        require(not list(task_out.glob("seed_*/*.pt")), "Missing cohort manifest")
        write_json(manifest, contract)
    if budget_summary is not None:
        write_json(task_out / "budget_match.json", budget_summary)

    for seed in args.seeds:
        sdir = task_out / f"seed_{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        pair_meta_p = sdir / "pair.json"

        if (
            not pair_meta_p.exists()
            and args.reuse_pair_dir is not None
            and seed == 42
            and not has_ne
            and (args.reuse_pair_dir / "pair.json").is_file()
        ):
            # Only resume a partial copy if the saved bytes match the historical manifest.
            source = args.reuse_pair_dir
            hp = json.loads((source / "pair.json").read_text())
            partial = [arm for arm in ("expert", "post_slip") if (sdir / f"{arm}.pt").exists()]
            if not partial or torch.load(sdir / f"{partial[0]}.pt", map_location="cpu", weights_only=False).get(
                "matched_arm"
            ) in ("clean", "ood"):
                require(hp["task"] == task and hp["source_sha256"] == ps_sha, "Stale historical source")
                loaded = {}
                for name, alias in (("clean", "expert"), ("ood", "post_slip")):
                    dst = sdir / f"{alias}.pt"
                    if not dst.exists():
                        tmp = dst.with_suffix(".partial")
                        shutil.copy2(source / f"{name}.pt", tmp)
                        require(file_sha256(tmp) == hp["weights"][name], "Incomplete historical source")
                        tmp.replace(dst)
                    require(file_sha256(dst) == hp["weights"][name], "Partial copy differs from original")
                    loaded[alias] = torch.load(dst, map_location="cpu", weights_only=False)
                prov = verify_matched_arm_metas(task, 42, loaded)
                require(
                    prov["encoder_sha256"] == weights["encoder"]
                    and all(prov[k] == hp[k] for k in ("init_sha256", "epoch", "selection", "updates")),
                    "Historical metadata mismatch",
                )
                write_json(
                    pair_meta_p,
                    dict(
                        prov,
                        reused_from=str(source),
                        post_slip_source_sha256=ps_sha,
                        weights={a: file_sha256(sdir / f"{a}.pt") for a in arms},
                    ),
                )
        if pair_meta_p.is_file():
            print(f"[C2-Train | {task} | s={seed}] Already completed ({pair_meta_p}), verifying...", flush=True)
            pair = json.loads(pair_meta_p.read_text())
            require(
                pair["post_slip_source_sha256"] == ps_sha
                and pair.get("normal_explore_source_sha256") == ne_sha
                and pair["weights"] == {a: file_sha256(sdir / f"{a}.pt") for a in arms},
                "Completed pair source or weights changed",
            )
            loaded = {a: torch.load(sdir / f"{a}.pt", map_location="cpu", weights_only=False) for a in arms}
            prov = verify_matched_arm_metas(task, seed, loaded)
            require(all(pair.get(k) == v for k, v in prov.items()), "Completed pair metadata changed")
            continue

        metas = {}
        for aname in arms:
            extra_s = ne_segs if aname == "normal_explore" else ps_segs
            extra_sha = ne_sha if aname == "normal_explore" else ps_sha
            arm_path = sdir / f"{aname}.pt"
            if arm_path.exists():
                cached = torch.load(arm_path, map_location="cpu", weights_only=False)
                require(
                    cached.get("extra_source_sha256") == extra_sha
                    and cached.get("matched_arm") == aname
                    and cached.get("encoder_sha256") == weights["encoder"]
                    and cached.get("seed") == seed
                    and cached.get("epoch") == 80,
                    "Orphan arm mismatch",
                )
                metas[aname] = cached
                continue
            metas[aname] = _train_single_arm(
                task=task,
                arm_name=aname,
                clean_eps=clean_eps,
                extra_segments=extra_s,
                base_wm=base_wm,
                base_meta=base_meta,
                encoder_ckpt_used=enc_used,
                out_ckpt=sdir / f"{aname}.pt",
                device=device,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                ood_ratio=0.15,
                extra_source_sha=extra_sha,
            )

        prov = verify_matched_arm_metas(task, seed, metas)
        write_json(
            pair_meta_p,
            {
                **prov,
                "post_slip_source_sha256": ps_sha,
                "normal_explore_source_sha256": ne_sha,
                "budget_balanced": budget_summary is not None,
                "weights": {a: file_sha256(sdir / f"{a}.pt") for a in arms},
            },
        )
        print(f"[C2-Train | {task} | s={seed}] Verified matched arms {arms} -> {pair_meta_p}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="C2 Data Collection & Matched Multi-Seed Trainer (P0-B, P0-C, P1)")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("collect_post_slip")
    ps.add_argument("task", choices=sorted(t for t in DEV_TASKS | NEW_TASKS if t.startswith("libero")))
    ps.add_argument("--out", type=Path, required=True)
    ps.add_argument("--model_root", type=Path, default=ROOT)
    ps.add_argument("--start", type=int, default=0)
    ps.add_argument("--stop", type=int, default=25)
    ps.add_argument("--target_slips", type=int, default=20)
    ps.add_argument("--n_branches", type=int, default=4)
    ps.add_argument("--post_steps", type=int, default=32)
    ps.add_argument("--device", type=str, default="cuda:0")

    pn = sub.add_parser("collect_normal_explore")
    pn.add_argument("task", choices=sorted(t for t in DEV_TASKS | NEW_TASKS if t.startswith("libero")))
    pn.add_argument("--post_slip_cache", type=Path, required=True)
    pn.add_argument("--out", type=Path, required=True)
    pn.add_argument("--model_root", type=Path, default=ROOT)
    pn.add_argument("--n_branches", type=int, default=4)
    pn.add_argument("--post_steps", type=int, default=32)
    pn.add_argument("--device", type=str, default="cuda:0")

    pt = sub.add_parser("train_matched")
    pt.add_argument("task", choices=sorted(t for t in DEV_TASKS | NEW_TASKS if t.startswith("libero")))
    pt.add_argument("--post_slip_cache", type=Path, required=True)
    pt.add_argument("--normal_explore_cache", type=Path, default=None)
    pt.add_argument("--arms", nargs="+", default=["expert", "post_slip"])
    pt.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    pt.add_argument("--out_root", type=Path, required=True)
    pt.add_argument("--model_root", type=Path, default=ROOT)
    pt.add_argument("--reuse_pair_dir", type=Path, default=None)
    pt.add_argument("--epochs", type=int, default=80)
    pt.add_argument("--batch_size", type=int, default=512)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--device", type=str, default="cuda:0")

    args = p.parse_args()
    require(args.task in {"libero2", "libero3"} | NEW_TASKS, "Unregistered C2 task")
    if args.cmd == "train_matched":
        with locked(args.out_root / args.task / ".lock"):
            run_train_matched(args)
        return
    require(
        os.environ.get("MUJOCO_GL") == os.environ.get("PYOPENGL_PLATFORM") == "osmesa", "Collection requires OSMesa"
    )
    require((args.n_branches, args.post_steps) == (4, 32), "Frozen collection budget is 4 x 32")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with locked(args.out.with_suffix(".lock")):
        weights = frozen_weights(args.task, args.model_root if args.task in NEW_TASKS else ROOT)
        normal = args.cmd == "collect_normal_explore"
        if not normal:
            require((args.start, args.stop, args.target_slips) == (0, 25, 20), "Frozen split required")
        if args.out.exists():
            _, meta = checked_cache(
                args.out, args.task, weights, normal, file_sha256(args.post_slip_cache) if normal else None
            )
            require(meta is not None, "Unexpected legacy output")
            print("Verified completed cache", args.out)
        elif normal:
            run_collect_normal_explore(args)
        else:
            run_collect_post_slip(args)


if __name__ == "__main__":
    main()
