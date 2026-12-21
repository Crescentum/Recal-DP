"""Gate Test 3 (v2): Post-Slip OOD-Calibrated Action-Dynamics World Model (WM_dyn).

Fixes all three methodological issues identified in v1 review:
  1. Exact fixed-ratio mixed batching (`--ood_ratio`, default 0.15 => 85% clean
     expert transitions + 15% post-slip OOD transitions in EVERY gradient step,
     strictly controlled across ToolHang / LIBERO-4 / LIBERO-8 regardless of
     expert dataset size).
  2. Pure Post-Slip Recovery Data Collection:
     - Uses FULL episode horizon (`nominal + 150`, e.g. 850 on ToolHang so late
       slips up to step 700 are covered).
     - Runs pure untouched frozen DP until a real slip occurs AND the 8-step
       forced gripper-open override completes (`slip_steps_remaining == 0`).
     - Discards episodes where no slip occurs.
     - Records transitions STRICTLY post-override (`assert slip_steps_remaining == 0`
       at every recorded step), eliminating action-override mismatch.
     - Forks `n_branches=4` diverse 32-step post-slip exploration/recovery
       branches from each post-slip ForkState (grouped train/val split by seed).
  3. Complete Before-vs-After Ranking & Dynamics Audit:
     - Evaluates BOTH baseline clean-only WM and new OOD-calibrated WM_dyn on:
       (a) factual_mse vs static_mse vs shifted_mse vs mean_action_mse
       (b) within-state Spearman rank correlation between WM-predicted and
           realized expert-manifold distances:
               rho = Spearman(d(s_hat_{t+k}, D_E), d(s_{t+k}, D_E))
       (c) recomputed Gate 2 manifold-distance Top-1 & pair_accuracy!
"""
from __future__ import annotations

import argparse
import hashlib
from recovery.stage2b_protocol import check_train_range, check_seeds, read_segments
from collections import deque
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from recal_dp.eval_stage_correction import TASKS, load_lowdim, load_visual
from recal_dp.models.forward_world_model import ActionConditionedWorldModel, load_world_model
from recal_dp.train_world_model import (
    MultiHorizonTransitionDataset,
    load_libero_visual_episodes,
    load_robomimic_episodes,
    split_episodes,
)
from recovery.collect import features, sample, step, write_json
from recovery.gate2_manifold import (
    analyze_condition,
    build_expert_bank,
    load_fork_records,
    save_json,
)
from scripts.settled_replay import ForkState

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (1, 4, 8)

# Strictly disjoint from eval cohorts (ToolHang eval: 410000..410015; LIBERO eval: 41..49)
DEFAULT_EXPLORE_CFG = {
    "tool_hang": dict(start=500000, target_slips=20, max_seed_exclusive=500060),
    "libero2": dict(start=0, target_slips=20, max_seed_exclusive=25),
    "libero3": dict(start=0, target_slips=20, max_seed_exclusive=25),
    "libero4": dict(start=0, target_slips=20, max_seed_exclusive=40),
    "libero8": dict(start=0, target_slips=20, max_seed_exclusive=40),
}


def resolve_baseline_wm(task: str) -> Path:
    if task in ("tool_hang", "square", "can"):
        return ROOT / f"checkpoints/world_model_{task}_ph_seed42/best.pt"
    tid = int(task[-1])
    return ROOT / f"checkpoints/world_model_libero_10_task{tid}_stage_dp_seed42/best.pt"


def sample_explore_chunk(
    rng: np.random.Generator,
    dp_chunk: np.ndarray,
    act_std: np.ndarray,
    kind: Optional[int] = None,
) -> np.ndarray:
    """Sample an unlabeled 8-step exploratory or physical recovery action chunk."""
    if kind is None:
        kind = int(rng.integers(0, 4))
    scale6 = np.maximum(act_std[:6], 0.08).astype(np.float32)
    if kind == 0:
        out = dp_chunk.copy()
        sigma = float(rng.choice([0.5, 0.8, 1.2]))
        out[:, :6] += rng.normal(0.0, sigma, size=(8, 6)).astype(np.float32) * scale6[None, :]
        if rng.random() < 0.5:
            out[:, 6] = -1.0 if rng.random() < 0.7 else 1.0
    elif kind == 1:
        vel = rng.uniform(-0.7, 0.7, size=(1, 6)).astype(np.float32)
        vel[:, 3:6] *= 0.4
        grip = np.full((8, 1), -1.0 if rng.random() < 0.6 else 1.0, dtype=np.float32)
        out = np.concatenate([np.repeat(vel, 8, axis=0), grip], axis=1)
    elif kind == 2:
        p = int(rng.integers(0, 4))
        out = np.zeros((8, 7), dtype=np.float32)
        if p == 0:
            out[:, 2] = 0.50
            out[:, 6] = -1.0
        elif p == 1:
            out[:4, 2] = -0.50
            out[:4, 6] = -1.0
            out[4:, 2] = -0.20
            out[4:, 6] = 1.0
        elif p == 2:
            out[:, 0] = float(rng.choice([-0.35, 0.35]))
            out[:, 2] = 0.35
            out[:, 6] = -1.0
        else:
            out[:, 6] = -1.0
    else:
        steps = rng.normal(0.0, 0.5, size=(8, 6)).astype(np.float32)
        steps[:, 3:6] *= 0.35
        grip = np.full((8, 1), -1.0 if rng.random() < 0.5 else 1.0, dtype=np.float32)
        out = np.concatenate([steps, grip], axis=1)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


@torch.no_grad()
def collect_post_slip_rollouts(
    task: str,
    start_seed: int,
    target_slips: int,
    max_seed_exclusive: int,
    n_branches: int,
    post_steps: int,
    cache_path: Path,
    device: torch.device,
    force: bool = False,
    phase1: bool = False,
) -> List[Dict]:
    """Collect pure post-slip, post-override diverse recovery trajectory segments."""
    check_train_range(task, start_seed, max_seed_exclusive)
    if phase1 and cache_path.exists():
        raise FileExistsError(cache_path)
    if cache_path.exists() and not force:
        print(f"[Gate3] Verifying cached post-slip rollouts from {cache_path}", flush=True)
        return read_segments(cache_path, task, start_seed, max_seed_exclusive,
                             target_slips, n_branches, post_steps)

    visual = task.startswith("libero")
    pert, nom, _ = TASKS[task]
    limit = nom + 150  # FULL horizon (850 for ToolHang, 670 for LIBERO)
    if visual:
        env, ctrl, enc, wm_path = load_visual(int(task[-1]), pert, True, True, device)
    else:
        env, ctrl, enc, wm_path = load_lowdim(task, pert, limit, True, device)
    base_wm, _ = load_world_model(str(wm_path), device)
    act_std = base_wm.act_std.cpu().numpy()

    segments: List[Dict] = []
    slipped_seeds = 0
    attempted = 0
    t0 = time.time()

    try:
        for seed in range(start_seed, max_seed_exclusive):
            if slipped_seeds >= target_slips:
                break
            attempted += 1
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(770000 + seed)
            if visual:
                env.perturbation = pert
                env.env.seed(seed)
                _, raw = env.reset(init_state_idx=seed)
                obs = env.extract_visual_obs(raw)
            else:
                env.mode = pert
                env.env.seed_state_map.pop(seed, None)
                env.seed(seed)
                obs = env.reset()

            hist = deque([obs, obs], maxlen=2)
            q = deque()
            reached_post_slip = False

            # Phase A: Run PURE frozen DP untouched until real slip + 8-step override finishes
            for t in range(limit):
                if env.perturbation_step >= 0 and env.slip_steps_remaining == 0:
                    reached_post_slip = True
                    break
                if not q:
                    q.extend(sample(ctrl.policy, hist, device))
                cmd = q.popleft()
                obs, done, ok = step(env, cmd, visual)
                hist.append(obs)
                if done or ok:
                    break

            if not reached_post_slip:
                print(
                    f"[Gate3-Collect | {task}] seed={seed} skipped (no real slip, onset={env.perturbation_step})",
                    flush=True,
                )
                continue

            # Phase B: Strictly post-override diverse recovery branches from exact ForkState
            slipped_seeds += 1
            onset = int(env.perturbation_step)
            snap = ForkState(env)
            base_obs = obs
            base_hist = list(hist)

            if phase1:
                prev_v, prev_p = features(base_hist[0], enc, device)
                start_idx = len(segments)
            for b_idx in range(n_branches):
                snap.restore()
                rng = np.random.default_rng(9100000 + 100 * seed + b_idx)
                torch.manual_seed(9100000 + 100 * seed + b_idx)
                b_obs = base_obs
                b_hist = deque(base_hist, maxlen=2)
                b_q = deque()
                exo_l, prop_l, act_l = [], [], []

                for step_j in range(post_steps):
                    assert env.slip_steps_remaining == 0, "Override unexpectedly active during post-slip collection"
                    v, p = features(b_obs, enc, device)
                    if not b_q:
                        if phase1 and step_j == 8:
                            # Common continuation randomness for all candidates at this fork.
                            torch.manual_seed(9200000 + seed)
                        dp_chunk = sample(ctrl.policy, b_hist, device)
                        if step_j == 0:
                            chunk = sample_explore_chunk(rng, dp_chunk, act_std, kind=b_idx % 4)
                        elif not phase1 and step_j == 8 and (b_idx % 2 == 1):
                            chunk = sample_explore_chunk(rng, dp_chunk, act_std, kind=None)
                        else:
                            chunk = dp_chunk
                        b_q.extend(chunk)
                    cmd = b_q.popleft()
                    exo_l.append(v.astype(np.float32))
                    prop_l.append(p.astype(np.float32))
                    act_l.append(cmd.astype(np.float32))
                    b_obs, done, ok = step(env, cmd, visual)
                    b_hist.append(b_obs)
                    if done or ok:
                        break

                if phase1 and len(act_l) == 16:
                    # The terminal observation at exactly K16 still gives a valid label.
                    v, p = features(b_obs, enc, device)
                    exo_l.append(v.astype(np.float32))
                    prop_l.append(p.astype(np.float32))
                    act_l.append(np.zeros(7, dtype=np.float32))  # endpoint only, never fed to model
                if len(act_l) > (16 if phase1 else max(HORIZONS) + 2):
                    segments.append(
                        {
                            "seed": int(seed),
                            "exo": np.stack(exo_l, axis=0),
                            "prop": np.stack(prop_l, axis=0),
                            "action": np.stack(act_l, axis=0),
                        }
                    )

                    if phase1:
                        segments[-1].update(prev_exo=prev_v.astype(np.float32), prev_prop=prev_p.astype(np.float32), branch=b_idx)
            if phase1 and len(segments) - start_idx < 2:
                del segments[start_idx:]
                slipped_seeds -= 1
            print(f"[Gate3-Collect | {task}] slipped={slipped_seeds}/{target_slips} (tried={attempted}, seed={seed}, onset={onset}, segs={len(segments)}, elapsed={time.time()-t0:.1f}s)",
                flush=True,
            )
    finally:
        if visual:
            env.close()

    if len(segments) < 4:
        raise RuntimeError(f"Collected too few post-slip segments ({len(segments)}) for {task}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    check_seeds([x["seed"] for x in segments], start_seed, max_seed_exclusive, target_slips, n_branches)
    save_dict = {
        "config_json": np.array(json.dumps([task, start_seed, max_seed_exclusive, target_slips, n_branches, post_steps])),
        "n_segments": np.array(len(segments), dtype=np.int64),
        "segment_seeds": np.array([s["seed"] for s in segments], dtype=np.int64),
    }
    if phase1:
        save_dict["protocol"] = np.array("phase1_frozen_dp_v3")
    for i, ep in enumerate(segments):
        if phase1:
            for key in ("prev_exo", "prev_prop", "branch"):
                save_dict[f"{key}_{i}"] = ep[key]
        save_dict[f"exo_{i}"] = ep["exo"]
        save_dict[f"prop_{i}"] = ep["prop"]
        save_dict[f"act_{i}"] = ep["action"]
    import os
    tmp = cache_path.with_suffix(f".{os.getpid()}.part.npz")
    np.savez_compressed(tmp, **save_dict)
    if phase1:
        try:
            os.link(tmp, cache_path)
        finally:
            tmp.unlink()
    else:
        tmp.replace(cache_path)
    print(f"[Gate3-Collect] Saved {len(segments)} pure post-slip segments -> {cache_path}", flush=True)
    return segments


def split_segments_by_seed(segments: List[Dict], val_ratio: float = 0.15, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    uniq_seeds = sorted({int(s["seed"]) for s in segments})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq_seeds)
    n_val = max(1, int(round(len(uniq_seeds) * val_ratio)))
    val_seeds = set(perm[:n_val].tolist())
    tr = [s for s in segments if int(s["seed"]) not in val_seeds]
    va = [s for s in segments if int(s["seed"]) in val_seeds]
    return tr, va


def copy_norm_buffers(dst: ActionConditionedWorldModel, src: ActionConditionedWorldModel) -> None:
    for name in ("exo_mean", "exo_std", "prop_mean", "prop_std", "act_mean", "act_std"):
        getattr(dst, name).copy_(getattr(src, name))
    for k in HORIZONS:
        getattr(dst, f"d_exo_std_{k}").copy_(getattr(src, f"d_exo_std_{k}"))
        getattr(dst, f"d_prop_std_{k}").copy_(getattr(src, f"d_prop_std_{k}"))


def eval_loader(model: ActionConditionedWorldModel, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            bmse = 0.0
            for k in HORIZONS:
                _, me, mp = model.compute_horizon_loss(
                    k,
                    batch[f"v_prev_{k}"],
                    batch[f"v_curr_{k}"],
                    batch[f"v_next_{k}"] if f"v_next_{k}" in batch else batch["v_next"],
                    batch[f"p_prev_{k}"],
                    batch[f"p_curr_{k}"],
                    batch[f"p_next_{k}"] if f"p_next_{k}" in batch else batch["p_next"],
                    batch[f"acts_{k}"],
                )
                bmse += 0.5 * (me + mp)
            total += bmse / len(HORIZONS)
            n += 1
    return total / max(1, n)


def infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def train_ood_wm(
    task: str,
    ood_segments: List[Dict],
    out_ckpt: Path,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 512,
    lr: float = 1e-3,
    ood_ratio: float = 0.15,
    seed: int = 42,
    matched_arm: Optional[str] = None,
) -> Path:
    """Train WM_dyn with EXACT fixed-ratio batching: (1 - ood_ratio) clean + ood_ratio post-slip OOD."""
    if matched_arm not in (None, "clean", "ood"):
        raise ValueError(matched_arm)
    if matched_arm and out_ckpt.exists():
        raise FileExistsError(out_ckpt)
    if task in ("libero2", "libero3"):
        check_seeds([x["seed"] for x in ood_segments], 0, 25, 20, 4)
    torch.manual_seed(seed)
    np.random.seed(seed)

    base_wm_path = resolve_baseline_wm(task)
    base_wm, base_meta = load_world_model(str(base_wm_path), device)

    if task in ("tool_hang", "square", "can"):
        ds_path = str(ROOT / f"data/robomimic/datasets/{task}/ph/low_dim.hdf5")
        clean_eps, exo_dim, prop_dim = load_robomimic_episodes(ds_path)
    else:
        try:
            import triton  # noqa: F401
        except Exception:
            pass
        tid = int(task[-1])
        clean_eps, exo_dim, prop_dim, _ = load_libero_visual_episodes(
            ROOT, "libero_10", tid, "stage_dp", device
        )

    tr_clean, va_clean = split_episodes(clean_eps, val_ratio=0.1, seed=seed)
    tr_ood, va_ood = split_segments_by_seed(ood_segments, val_ratio=0.15, seed=seed)

    ds_tr_clean = MultiHorizonTransitionDataset(tr_clean, horizons=HORIZONS)
    ds_tr_ood = MultiHorizonTransitionDataset(tr_ood, horizons=HORIZONS)
    ds_va_clean = MultiHorizonTransitionDataset(va_clean, horizons=HORIZONS)
    ds_va_ood = MultiHorizonTransitionDataset(va_ood, horizons=HORIZONS)

    # Exact per-batch fixed ratio (e.g., 435 clean + 77 OOD = 512 => 15.0% OOD per step)
    n_ood_bs = max(1, int(round(batch_size * ood_ratio)))
    n_clean_bs = max(1, batch_size - n_ood_bs)

    # In the matched arms only the last 77 examples change source. Independent
    # generators keep the common 435 examples, initialization and dropout aligned.
    filler = ds_tr_clean if matched_arm == "clean" else ds_tr_ood
    def gen(offset):
        return torch.Generator().manual_seed(seed + offset) if matched_arm else None

    clean_loader = DataLoader(
        ds_tr_clean, batch_size=n_clean_bs, generator=gen(1), shuffle=True, drop_last=True, num_workers=2, pin_memory=True
    )
    if not len(clean_loader) or not len(filler) or not len(ds_va_ood):
        raise ValueError("Insufficient transitions for training or validation")
    if len(filler) >= n_ood_bs:
        ood_loader = DataLoader(
            filler, batch_size=n_ood_bs, generator=gen(2), shuffle=True, drop_last=True, num_workers=1, pin_memory=True
        )
    else:
        sampler = RandomSampler(filler, generator=gen(3), replacement=True, num_samples=max(n_ood_bs * 4, len(ds_tr_ood)))
        ood_loader = DataLoader(
            filler, batch_size=n_ood_bs, generator=gen(2), sampler=sampler, drop_last=True, num_workers=1, pin_memory=True
        )

    va_clean_loader = DataLoader(ds_va_clean, batch_size=batch_size, shuffle=False, num_workers=1)
    va_ood_loader = DataLoader(ds_va_ood, batch_size=batch_size, shuffle=False, num_workers=1)

    if matched_arm:
        torch.manual_seed(seed)
    model = ActionConditionedWorldModel(
        exo_dim=exo_dim,
        prop_dim=prop_dim,
        action_dim=7,
        horizons=HORIZONS,
        hidden_dim=int(base_meta.get("hidden_dim", 256)),
        dropout=0.05,
        wrist_slice=base_meta.get("wrist_slice", None),
    ).to(device)
    copy_norm_buffers(model, base_wm)

    init_hash = hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes()
                                       for t in model.state_dict().values())).hexdigest()
    n_ood_report = 0 if matched_arm == "clean" else n_ood_bs
    base_clean_mse = eval_loader(base_wm, va_clean_loader, device)
    base_ood_mse = eval_loader(base_wm, va_ood_loader, device)
    print(
        f"[Gate3-Train | {task}] clean_tr={len(ds_tr_clean)} ood_tr={len(ds_tr_ood)} | "
        f"arm={matched_arm} FIXED BATCH={batch_size-n_ood_report} clean + {n_ood_report} ood | "
        f"Baseline WM: clean_val={base_clean_mse:.4f}, post_slip_ood_val={base_ood_mse:.4f}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_score = float("inf")
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    ood_iter = infinite_loader(ood_loader)
    t0 = time.time()

    if matched_arm:
        torch.manual_seed(seed+10)
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n_steps = 0
        for b_clean in clean_loader:
            b_ood = next(ood_iter)
            batch = {
                key: torch.cat([b_clean[key], b_ood[key]], dim=0).to(device, non_blocking=True)
                for key in b_clean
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
        sched.step()
        tr_loss /= max(1, n_steps)

        if ep % 10 == 0 or ep == 1 or ep == epochs:
            vc = eval_loader(model, va_clean_loader, device)
            vo = eval_loader(model, va_ood_loader, device)
            score = 0.5 * vc + 0.5 * vo
            # Validation is diagnostic only for paired ablations.
            if not np.isfinite(score):
                raise ValueError("Non-finite validation loss")
            save_now = (ep == epochs) if matched_arm else (score < best_score)
            best_score = min(best_score, score)
            if save_now:
                torch.save(
                    {
                        "epoch": ep,
                        "benchmark": base_meta.get("benchmark"),
                        "tag": f"{task}_post_slip_ood_dyn",
                        "exo_dim": exo_dim,
                        "prop_dim": prop_dim,
                        "action_dim": 7,
                        "horizons": HORIZONS,
                        "hidden_dim": int(base_meta.get("hidden_dim", 256)),
                        "dropout": 0.05,
                        "wrist_slice": base_meta.get("wrist_slice", None),
                        "encoder_source": base_meta.get("encoder_source"),
                        "encoder_ckpt": base_meta.get("encoder_ckpt"),
                        "ood_ratio": n_ood_report / batch_size,
                        "matched_arm": matched_arm,
                        "init_sha256": init_hash,
                        "selection": "fixed_final" if matched_arm else "best_mixed_val",
                        "updates": ep * len(clean_loader),
                        "batch_size": batch_size,
                        "seed": seed,
                        "train_ood_seeds": [] if not n_ood_report else sorted({int(s["seed"]) for s in tr_ood}),
                        "validation_ood_seeds": sorted({int(s["seed"]) for s in va_ood}),
                        "n_clean_tr": len(ds_tr_clean),
                        "n_ood_tr": len(ds_tr_ood) if n_ood_report else 0,
                        "ood_seeds": sorted({int(s["seed"]) for s in ood_segments}),
                        "n_ood_seeds": len({int(s["seed"]) for s in ood_segments}),
                        "best_val_mse": best_score,
                        "selected_val_mse": score,
                        "clean_val_mse": vc,
                        "ood_val_mse": vo,
                        "base_clean_val_mse": base_clean_mse,
                        "base_ood_val_mse": base_ood_mse,
                        "model_state_dict": model.state_dict(),
                    },
                    out_ckpt,
                )
            print(
                f"[Gate3-Train | {task}] Ep {ep:3d}/{epochs} | tr={tr_loss:.4f} | clean_val={vc:.4f} | ood_val={vo:.4f} | best={best_score:.4f}",
                flush=True,
            )

    print(f"[Gate3-Train] Done in {time.time()-t0:.1f}s -> {out_ckpt}", flush=True)
    return out_ckpt


@torch.no_grad()
def eval_dynamics_mse(model: ActionConditionedWorldModel, fork_dir: Path, device: torch.device) -> dict:
    cfg = json.loads((fork_dir / "config.json").read_text())
    stats = {}
    for mode in cfg["modes"]:
        group = []
        for seed in range(cfg["start"], cfg["start"] + cfg["n"]):
            jp = fork_dir / f"{seed}_{mode}.json"
            npzp = jp.with_suffix(".npz")
            if not (jp.exists() and npzp.exists()):
                continue
            r = json.loads(jp.read_text())
            if r.get("intervention") is None:
                continue
            with np.load(npzp, allow_pickle=False) as z:
                group.append(dict(z))
        if not group:
            continue

        K = int(group[0]["actions"].shape[0])
        ctx = torch.tensor(np.stack([d["context"] for d in group]), device=device, dtype=torch.float32)
        v0, p0, v, p = torch.split(ctx, [model.exo_dim, model.prop_dim] * 2, dim=1)
        inputs = [t.repeat_interleave(K, 0) for t in (v0, v, p0, p)]
        acts = torch.tensor(np.stack([d["actions"] for d in group]), device=device, dtype=torch.float32)

        stats[mode] = {}
        for k in HORIZONS:
            def run(a):
                mu, _, mp, _ = model.forward_horizon(k, *inputs, a.flatten(0, 1)[:, :k])
                return torch.cat([mu, mp], dim=1).reshape(len(group), K, -1)

            factual = run(acts)
            swap = run(torch.roll(acts, 1, 1))
            avg = run(acts.mean(dim=1, keepdim=True).expand_as(acts))
            gold = torch.tensor(np.stack([d[f"target{k}"] for d in group]), device=device, dtype=torch.float32)

            def mse(pred):
                e = (gold - pred).square().mean(-1)
                return float(e.nanmean()) if e.isfinite().any() else None

            f_mse = mse(factual)
            s_mse = mse(swap)
            a_mse = mse(avg)
            st_mse = mse(torch.zeros_like(gold))
            stats[mode][str(k)] = {
                "states": len(group),
                "K": K,
                "factual_mse": round(f_mse, 5) if f_mse is not None else None,
                "static_mse": round(st_mse, 5) if st_mse is not None else None,
                "shifted_mse": round(s_mse, 5) if s_mse is not None else None,
                "mean_action_mse": round(a_mse, 5) if a_mse is not None else None,
                "beats_static_delta": round(f_mse - st_mse, 5) if (f_mse is not None and st_mse is not None) else None,
                "action_discrim_delta": round(s_mse - f_mse, 5) if (f_mse is not None and s_mse is not None) else None,
                "action_response": round(float((swap - factual).square().mean()), 5),
            }
    return stats


def eval_manifold_ranking(
    model: ActionConditionedWorldModel,
    bank: Dict[str, torch.Tensor],
    fork_dir: Path,
    device: torch.device,
    k_nn: int = 5,
) -> dict:
    """Recompute WM predictions with `model` and evaluate Spearman alignment + Gate 2 Top-1/pair_acc."""
    cfg, rows = load_fork_records(fork_dir)
    out = {}
    for mode in cfg["modes"]:
        sub = [r for r in rows if r["mode"] == mode]
        if not sub:
            continue
        out[mode] = analyze_condition(sub, model, bank, device, k_nn=k_nn)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Gate Test 3 (v2): Post-Slip OOD-Calibrated WM_dyn")
    p.add_argument("task", choices=("tool_hang", "libero2", "libero3", "libero4", "libero8"))
    p.add_argument("--eval_dirs", nargs="*", type=Path, default=[], help="Optional fork dirs for before/after eval; omit for standalone training")
    p.add_argument("--explore_start", type=int, default=None)
    p.add_argument("--n_explore", type=int, default=None, help="Target number of actual slipped seeds")
    p.add_argument("--max_seed_exclusive", type=int, default=None, help="Hard exclusive upper bound on exploration seeds")
    p.add_argument("--n_branches", type=int, default=4, help="Diverse post-slip branches per slipped seed")
    p.add_argument("--post_steps", type=int, default=32, help="Post-override steps per branch")
    p.add_argument("--ood_ratio", type=float, default=0.15, help="Exact per-batch OOD fraction (default 0.15 = 85/15)")
    p.add_argument("--ood_repeat", type=int, default=None, help="(Deprecated; ignored in favor of --ood_ratio)")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--k_nn", type=int, default=5)
    p.add_argument("--force_collect", action="store_true")
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ecfg = DEFAULT_EXPLORE_CFG[args.task]
    start_seed = args.explore_start if args.explore_start is not None else ecfg["start"]
    target_slips = args.n_explore if args.n_explore is not None else ecfg["target_slips"]
    max_seed_excl = args.max_seed_exclusive if args.max_seed_exclusive is not None else ecfg["max_seed_exclusive"]
    check_train_range(args.task, start_seed, max_seed_excl)

    out_root = ROOT / f"results/gate_tests/gate3_ood_wm_{args.task}"
    out_root.mkdir(parents=True, exist_ok=True)
    cache_path = out_root / "post_slip_rollouts_v2.npz"
    ood_ckpt = ROOT / f"checkpoints/world_model_{args.task}_ood_pilot/best.pt"

    if not args.skip_train:
        ood_segs = collect_post_slip_rollouts(
            args.task,
            start_seed,
            target_slips,
            max_seed_excl,
            args.n_branches,
            args.post_steps,
            cache_path,
            device,
            force=args.force_collect,
        )
        train_ood_wm(
            args.task,
            ood_segs,
            ood_ckpt,
            device,
            epochs=args.epochs,
            ood_ratio=args.ood_ratio,
        )

    base_wm_path = resolve_baseline_wm(args.task)
    base_wm, _ = load_world_model(str(base_wm_path), device)
    ood_wm, ood_meta = load_world_model(str(ood_ckpt), device)
    if args.task in ("libero2", "libero3"):
        check_seeds(ood_meta.get("ood_seeds", []), start_seed, max_seed_excl, target_slips, 1)
    bank = build_expert_bank(args.task, base_wm, device) if args.eval_dirs else None

    comparison = {
        "task": args.task,
        "protocol": "gate3_post_slip_fixed_ratio_v2",
        "standalone_train_only": len(args.eval_dirs) == 0,
        "baseline_wm": str(base_wm_path),
        "ood_wm": str(ood_ckpt),
        "training_summary": {
            "start_seed": start_seed,
            "target_slips": target_slips,
            "max_seed_exclusive": max_seed_excl,
            "n_ood_seeds": ood_meta.get("n_ood_seeds"),
            "ood_seeds": ood_meta.get("ood_seeds"),
            "ood_ratio_per_batch": ood_meta.get("ood_ratio"),
            "n_clean_tr": ood_meta.get("n_clean_tr"),
            "n_ood_tr": ood_meta.get("n_ood_tr"),
            "base_clean_val": ood_meta.get("base_clean_val_mse"),
            "base_ood_val": ood_meta.get("base_ood_val_mse"),
            "new_clean_val": ood_meta.get("clean_val_mse"),
            "new_ood_val": ood_meta.get("ood_val_mse"),
        },
        "eval_dirs": {},
    }

    for d in args.eval_dirs:
        b_mse = eval_dynamics_mse(base_wm, d, device)
        o_mse = eval_dynamics_mse(ood_wm, d, device)
        b_man = eval_manifold_ranking(base_wm, bank, d, device, k_nn=args.k_nn)
        o_man = eval_manifold_ranking(ood_wm, bank, d, device, k_nn=args.k_nn)

        comparison["eval_dirs"][str(d)] = {
            "dynamics_mse": {"baseline_wm": b_mse, "ood_wm": o_mse},
            "manifold_ranking": {"baseline_wm": b_man, "ood_wm": o_man},
        }
        save_json(
            d / "gate2_ood_wm_report.json",
            {
                "run_dir": str(d),
                "task": args.task,
                "wm_ckpt": str(ood_ckpt),
                "wm_recomputed": True,
                "k_nn": args.k_nn,
                "conditions": o_man,
            },
        )

        print(f"\n================ Before vs After on {d} ================", flush=True)
        for mode in b_mse:
            print(f"  [mode={mode}]", flush=True)
            for k in ("1", "4", "8"):
                b, o = b_mse[mode][k], o_mse[mode][k]
                print(
                    f"    MSE k={k} | static={b['static_mse']} | "
                    f"BASE(fact={b['factual_mse']}, shift={b['shifted_mse']}, resp={b['action_response']}) -> "
                    f"OOD(fact={o['factual_mse']}, shift={o['shifted_mse']}, resp={o['action_response']})",
                    flush=True,
                )
            if mode in b_man and mode in o_man:
                for tag in ("k4_exo", "k4_joint", "k8_exo", "k8_joint"):
                    brho = b_man[mode]["wm_vs_real_alignment"][tag]["mean_spearman"]
                    orho = o_man[mode]["wm_vs_real_alignment"][tag]["mean_spearman"]
                    bws = b_man[mode]["wm_predicted_signals"][tag]
                    ows = o_man[mode]["wm_predicted_signals"][tag]
                    print(
                        f"    RANK {tag:8s} | Spearman(wm,real): BASE={brho} -> OOD={orho} | "
                        f"pair_acc: BASE={bws.get('within_state_pair_acc')} -> OOD={ows.get('within_state_pair_acc')} | "
                        f"top1: BASE={bws.get('top1_successes')} -> OOD={ows.get('top1_successes')} (cont={bws.get('continued_successes')})",
                        flush=True,
                    )

    out_json = out_root / "gate3_wm_comparison.json"
    write_json(out_json, comparison)
    print(f"\n[Gate3] Saved comparison -> {out_json}", flush=True)
    print("GATE 3 COMPLETE", out_root)


if __name__ == "__main__":
    main()
