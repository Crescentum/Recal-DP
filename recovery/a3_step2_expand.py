"""A3 Follow-Up Step 2: Incremental A3 Expansion (Slip + Clean) & Verified Merge Evaluator.

Separates collection and evaluation from training so existing frozen A3 Final/Best
weights (`checkpoints/phase1_a3_k16_libero{2,3}_*`) are reused with ZERO retraining
and ZERO overwriting of Pilot directories.

Subcommands:
  1. `collect_expand` : Collects K8+K16 shared-ForkState episodes for `slip` and/or
                        `clean` modes into a fresh isolated output directory.
  2. `merge_and_eval` : Validates & merges Pilot (25..29) + Expansion (30..49) (or
                        full 25..49) with zero duplicate/missing seeds, evaluates
                        Real K8/K16, Clean/OOD Final (and Best sensitivity) K8 vs
                        Causal-K16 vs Oracle-A16 across 12-way, 13-way, and True 2-way,
                        stratifies by empty vs partial queue, evaluates Clean, and
                        checks the Step 2 pre-registered K16-vs-K8 decision gate.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from hs_dp.eval_stage_correction import TASKS, load_lowdim, load_visual
from hs_dp.models.forward_world_model import CausalWorldModelMonitor, load_world_model
from recovery.collect import features, sample, step, write_json
from recovery.gate2_manifold import (
    build_expert_bank,
    concordance,
    knn_distance,
    resolve_wm_path,
    save_json,
    spearman_corr,
)
from recovery.phase1_a3_horizon import (
    HORIZONS_K16,
    LongHorizonWorldModel,
    branch_k16,
    complete_diagnostics,
    load_k16_world_model,
    validate_cohort,
)
from recovery.proposals import (
    DIVERSE_SPECS,
    CausalTrigger,
    build_causal_fifo_proxy,
    sample_dp12_and_diverse12,
)
from recovery.stage2_collect import HELDOUT_DEFAULTS, PERTURBATION_CHOICES, TRIGGER_CHOICES
from recovery.stage2_eval import (
    compute_recovery_utilization,
    paired_comparison,
    select_from_scores,
    wilson_ci95,
)
from recovery.stage2b_protocol import digest as file_sha256
from scripts.settled_replay import ForkState
from recovery.a3_step_reset import new_visual_env, scene_hash
from recovery.a3_step1_audit import obs_sha256, collect_runtime_provenance


def checked_model(path, device, task):
    model, meta = load_k16_world_model(str(path), device)
    if meta.get("task") != task:
        raise ValueError(f"Wrong checkpoint for {task}: {path}")
    return model


def verify_audit(report, task):
    rows = report["tasks"][task]["seeds"]
    if (report.get("reset_protocol") != "fresh_scene_v1" or report.get("repeats", 0) < 2
            or set(rows) != {str(i) for i in range(25, 30)}
            or any(len(r["repeat_checks"]) != report["repeats"] - 1
                   or not all(x.get("identical") is True for x in r["repeat_checks"]) for r in rows.values())):
        raise ValueError(f"Missing or unstable fresh-scene audit for {task}")


def validate_runtime(report, task, runtime):
    verify_audit(report, task)
    ref = report["tasks"][task]["provenance"]
    for key in ("gpu", "torch", "cuda", "numpy", "env_flags", "checkpoint_sha256"):
        if runtime[key] != ref[key]:
            raise ValueError(f"Audit mismatch for {task}: {key}")
    for name, digest in ref["code_sha256"].items():
        if runtime["code_sha256"].get(name) != digest:
            raise ValueError(f"Source changed since audit: {name}")


def check_audited_seed(row, record):
    ref = record["trace_run0"]
    fields = ("task", "seed", "threshold", "perturbation", "scene_sha256", "reset_state_sha256", "reset_obs_sha256")
    if any(row.get(k) != ref[k] for k in fields):
        raise ValueError(f"Initial condition drift at {row['seed']}")
    if ref["triggered"]:
        d = row.get("data", {})
        q = row.get("queue")
        if (any(row.get(k) != ref["fork"][k] for k in ("intervention", "state_sha256", "queue", "first_alarm",
                "override_remaining", "onset", "before_rng_sha256", "tail_rng_sha256", "div12_actions_sha256"))
                or array_sha256(d["context"]) != ref["fork"]["context_sha256"]
                or (q and array_sha256(d["pending"][:q]) != ref["fork"]["pending_sha256"])):
            raise ValueError(f"Fork drift at {row['seed']}")
    elif (row.get("intervention") is not None or row["continued"].get("steps") != ref["t_end"]
          or bool(row["continued"]["success"]) != ref["no_fork_success"]):
        raise ValueError(f"No-trigger rollout changed at {row['seed']}")


def verify_pair(slip, clean):
    by_seed = {x["seed"]: x for x in slip}
    for r in clean:
        s = by_seed.get(r["seed"])
        if s is not None and any(s.get(k) != r.get(k) for k in
                                 ("scene_sha256", "reset_obs_sha256", "reset_state_sha256")):
            raise ValueError(f"Slip/clean start mismatch at seed {r['seed']}")


ROOT = Path(__file__).resolve().parents[1]
REVERSE_IDX = next(i for i, (nm, _) in enumerate(DIVERSE_SPECS) if nm == "prim_reverse_cmd")
DIV_NAMES = [nm for nm, _ in DIVERSE_SPECS]
DIV_FAMILIES = [fm for _, fm in DIVERSE_SPECS]


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def load_a3_episode(path: Path, expected_task: str, expected_seed: int, expected_mode: str) -> dict:
    r = json.loads(path.read_text())
    if (r["task"], int(r["seed"]), r["mode"], r["trigger_mode"]) != (
        expected_task, expected_seed, expected_mode, "falling_edge"
    ):
        raise ValueError(f"A3 episode metadata mismatch at {path}")
    default, nom, tau = TASKS[expected_task]
    if (r.get("perturbation") != ("none" if expected_mode == "clean" else default)
            or r.get("threshold", tau) != tau
            or r.get("limit", None) not in (None, nom + (0 if expected_mode == "clean" else 150))
            or r["continued"]["success"] not in (True, False)):
        raise ValueError(f"Wrong perturbation, threshold, budget or outcome at {path}")
    r["baseline"] = int(r["continued"]["success"])
    r["_source_path"] = str(path)
    if r.get("intervention") is not None:
        if not r.get("verified"):
            raise ValueError(f"Unverified A3 fork at {path}")
        if [c["name"] for c in r["div12_candidates"]] != DIV_NAMES:
            raise ValueError(f"Candidate order mismatch at {path}")
        r["y_div12"] = np.array([int(c["success"]) for c in r["div12_candidates"]], dtype=np.int64)
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
            r["data"] = dict(z)
        d = r["data"]
        dim = d["context"].size // 2
        if (not 0 <= r["queue"] <= 8 or not r.get("state_sha256")
                or d["context"].shape != (2*dim,) or d["pending"].shape != (8, 7)
                or d["div12_actions"].shape != (12, 8, 7) or d["div12_actions16"].shape != (12, 16, 7)
                or not all(np.isfinite(d[k]).all() for k in ("context", "pending", "div12_actions"))
                or any(d[f"scale{k}"].shape != (dim,) or not (d[f"scale{k}"] > 0).all()
                       or not np.isfinite(d[f"scale{k}"]).all() or d[f"div12_target{k}"].shape != (12, dim)
                       for k in HORIZONS_K16)
                or not np.isin(r["y_div12"], [0, 1]).all()
                or r.get("div12_actions_sha256", array_sha256(d["div12_actions"])) != array_sha256(d["div12_actions"])
                or ("npz_sha256" in r and r["npz_sha256"] != file_sha256(path.with_suffix(".npz")))):
            raise ValueError(f"Corrupt A3 fork at {path}")
    return r


def merge_task_records(
    task: str,
    dirs: Sequence[Path],
    mode: str,
    start: int = 25,
    n: int = 25,
    allow_partial: bool = False,
) -> Tuple[List[dict], List[dict]]:
    """Merge verified A3 episode JSONs across `dirs`, forbidding duplicate seeds."""
    validate_cohort(task, start, n)
    protocols = set()
    by_seed: Dict[int, dict] = {}
    manifest_rows: List[dict] = []
    expected_seeds = list(range(start, start + n))

    for d in dirs:
        cfg_p = d / "config.json"
        if not cfg_p.exists():
            raise FileNotFoundError(f"Missing config.json in {d}")
        cfg = json.loads(cfg_p.read_text())
        protocols.add(cfg.get("protocol"))
        if (len(protocols) > 1 or cfg.get("protocol") not in ("phase1_a3_k16_collection_v2", "a3_step2_expand_v2")
                or cfg["task"] != task or cfg["trigger"] != "falling_edge"
                or cfg.get("perturbation") != TASKS[task][0] or cfg.get("frozen_threshold") != TASKS[task][2]
                or cfg.get("diverse_names") != DIV_NAMES or cfg.get("horizons") != list(HORIZONS_K16)):
            raise ValueError(f"Incompatible config in {d}")

        for seed in expected_seeds:
            ep_p = d / f"{seed}_{mode}.json"
            if not ep_p.exists():
                continue
            if mode not in cfg.get("modes", [cfg.get("mode")]) or not cfg["start"] <= seed < cfg["start"] + cfg["n"]:
                raise ValueError(f"Out-of-protocol episode: {ep_p}")
            if seed in by_seed:
                raise ValueError(f"Duplicate seed={seed} for {task}/{mode} across {by_seed[seed]['_source_path']} and {ep_p}")
            row = load_a3_episode(ep_p, task, seed, mode)
            if cfg["protocol"] == "a3_step2_expand_v2" and task.startswith("libero"):
                needed = ["reset_obs_sha256", "reset_state_sha256", "scene_sha256"]
                if row.get("intervention") is not None:
                    needed.extend(("npz_sha256", "before_rng_sha256", "tail_rng_sha256", "div12_actions_sha256"))
                if any(not row.get(k) for k in needed):
                    raise ValueError(f"Missing episode provenance: {ep_p}")
            by_seed[seed] = row
            manifest_rows.append({
                "task": task,
                "mode": mode,
                "seed": seed,
                "source_dir": str(d),
                "fork": row.get("intervention") is not None,
                "intervention": row.get("intervention"),
                "queue": row.get("queue"),
                "override_remaining": row.get("override_remaining"),
                "state_sha256": row.get("state_sha256"),
                "complete_k16": complete_diagnostics(row),
                "fifo_success": row["baseline"],
            })

    missing = [s for s in expected_seeds if s not in by_seed]
    if missing and not allow_partial:
        raise ValueError(f"Missing seeds for {task}/{mode}: {missing}")
    ordered = [by_seed[s] for s in sorted(by_seed.keys())]
    manifest_rows.sort(key=lambda x: x["seed"])
    return ordered, manifest_rows


@torch.no_grad()
def collect_expand(args) -> None:
    """Collect K8+K16 shared-ForkState episodes for `slip` and/or `clean` into an isolated dir."""
    task = args.task
    default_pert, nom, threshold = TASKS[task]
    pert_used = args.perturbation or default_pert
    hcfg = HELDOUT_DEFAULTS[task]
    start = args.start if args.start is not None else hcfg["start"]
    n = args.n if args.n is not None else hcfg["n"]
    validate_cohort(task, start, n)
    if args.trigger != "falling_edge" or pert_used != default_pert or len(set(args.modes)) != len(args.modes):
        raise ValueError("Expected frozen falling_edge and default perturbation, unique modes")

    if not args.k16_ckpt.is_file():
        raise FileNotFoundError(f"Frozen K16 checkpoint not found: {args.k16_ckpt}")

    modes = list(args.modes)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "protocol": "a3_step2_expand_v2",
        "task": task,
        "trigger": args.trigger,
        "perturbation": pert_used,
        "modes": modes,
        "frozen_threshold": float(threshold),
        "k16_ckpt": str(args.k16_ckpt),
        "k16_ckpt_sha256": file_sha256(args.k16_ckpt),
        "start": start,
        "n": n,
        "horizons": list(HORIZONS_K16),
        "diverse_names": DIV_NAMES,
        "diverse_families": DIV_FAMILIES,
    }
    cfg_path = out_dir / "config.json"
    if not cfg_path.exists() and any(out_dir.glob("*_*.json")):
        raise ValueError("Cannot resume records without their collection config")

    visual = task.startswith("libero")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")

    if visual:
        env, ctrl, enc, wm_path = load_visual(int(task[-1]), pert_used, True, True, device)
    else:
        env, ctrl, enc, wm_path = load_lowdim(task, pert_used, nom + 150, True, device)

    k16m, meta = load_k16_world_model(str(args.k16_ckpt), device)
    if meta.get("task") != task:
        raise ValueError(f"Checkpoint task mismatch: {meta.get('task')} vs {task}")
    scale16 = torch.cat([k16m.d_exo_std_16, k16m.d_prop_std_16]).cpu().numpy()

    try:
        prov = collect_runtime_provenance(task, wm_path)
        prov["code_sha256"]["recovery/a3_step2_expand.py"] = file_sha256(Path(__file__))
        audit_rows = {}
        if args.audit_report:
            report = json.loads(args.audit_report.read_text())
            validate_runtime(report, task, prov)
            cfg["audit_sha256"] = file_sha256(args.audit_report)
            audit_rows = report["tasks"][task]["seeds"]
        cfg["runtime"] = prov
        if cfg_path.exists() and json.loads(cfg_path.read_text()) != cfg:
            raise ValueError(f"Conflicting protocol, runtime or checkpoint in {cfg_path}")
        write_json(cfg_path, cfg)
        det_wm, _ = load_world_model(str(wm_path), device)
        act_std = det_wm.act_std.cpu().numpy()

        for seed in range(start, start + n):
            for mode in modes:
                tag = out_dir / f"{seed}_{mode}.json"
                if tag.exists():
                    saved = load_a3_episode(tag, task, seed, mode)
                    if mode == "slip" and str(seed) in audit_rows:
                        check_audited_seed(saved, audit_rows[str(seed)])
                    continue

                is_clean = mode == "clean"
                ep_pert = "none" if is_clean else pert_used
                limit = nom if is_clean else (nom + 150)

                t_ep0 = time.perf_counter()
                if visual:
                    env.close()
                    env = new_visual_env(task, ep_pert)
                random.seed(seed)
                np.random.seed(seed)
                if visual:
                    env.perturbation = ep_pert
                    env.env.seed(seed)
                    _, raw = env.reset(init_state_idx=seed)
                    obs = env.extract_visual_obs(raw)
                else:
                    env.mode = ep_pert
                    env.env.seed_state_map.pop(seed, None)
                    env.seed(seed)
                    obs = env.reset()

                torch.manual_seed(820000 + seed)
                monitor = CausalWorldModelMonitor(det_wm, device)
                trigger = CausalTrigger(args.trigger, threshold, max_wait=8)
                hist, states, q = deque([obs, obs], maxlen=2), deque(maxlen=2), deque()
                trace = hashlib.sha256()
                last_cmd: Optional[np.ndarray] = None
                row = dict(
                    task=task,
                    mode=mode,
                    trigger_mode=args.trigger,
                    seed=int(seed),
                    perturbation=ep_pert,
                    limit=int(limit),
                    threshold=float(threshold),
                    intervention=None,
                    verified=False,
                )
                if visual:
                    row.update(scene_sha256=scene_hash(env), reset_obs_sha256=obs_sha256(obs),
                               reset_state_sha256=hashlib.sha256(ForkState(env).read_state()).hexdigest())
                    if mode == "clean" and (out_dir / f"{seed}_slip.json").exists():
                        verify_pair([json.loads((out_dir / f"{seed}_slip.json").read_text())], [row])
                ok = False
                t_end = 0
                arrays = None
                for t in range(limit):
                    t_end = t + 1
                    x = features(obs, enc, device)
                    states.append(x)
                    sc = float(monitor.observe(*x)["wm_exo_k8"])
                    for v in (obs.values() if visual else [obs]):
                        trace.update(np.ascontiguousarray(v))

                    if trigger.update(t, sc):
                        t_fork0 = time.perf_counter()
                        snap = ForkState(env)
                        row.update(
                            intervention=int(t),
                            onset=int(env.perturbation_step),
                            first_alarm=trigger.first_alarm,
                            override_remaining=int(env.slip_steps_remaining),
                            state_sha256=hashlib.sha256(snap.read_state()).hexdigest(),
                            prefix_sha256=trace.hexdigest(),
                            queue=len(q),
                            prefix_wall_ms=round(1000.0 * (t_fork0 - t_ep0), 2),
                        )
                        _, div12, before_rng, tail_rng = sample_dp12_and_diverse12(
                            ctrl.policy, hist, q, last_cmd, act_std, seed, device
                        )
                        row.update(before_rng_sha256=array_sha256(before_rng.cpu().numpy()),
                                   tail_rng_sha256=array_sha256(tail_rng.cpu().numpy()))
                        probe = div12[0][0]
                        probe_obs = obs_sha256(step(env, probe, visual)[0])
                        exp_st = snap.read_state()
                        snap.restore()
                        replay_obs = obs_sha256(step(env, probe, visual)[0])
                        if exp_st != snap.read_state() or probe_obs != replay_obs:
                            raise RuntimeError(f"Physics replay mismatch at seed={seed} mode={mode}")
                        row["verified"] = True

                        v0, p0 = states[0]
                        v, p = states[1]
                        origin = np.concatenate((v, p)).astype(np.float32)
                        sdim = origin.shape[0]
                        div12_arr = np.stack(div12, axis=0)
                        row["div12_actions_sha256"] = array_sha256(div12_arr)
                        arrays = {
                            "context": np.concatenate((v0, p0, v, p)).astype(np.float32),
                            "div12_actions": div12_arr,
                            "div12_actions16": np.full((12, 16, 7), np.nan, dtype=np.float32),
                            "pending": np.zeros((8, 7), dtype=np.float32),
                        }
                        if q:
                            arrays["pending"][: len(q)] = np.stack(list(q), axis=0)
                        for k in HORIZONS_K16:
                            sc_k = (
                                torch.cat([getattr(det_wm, f"d_exo_std_{k}"), getattr(det_wm, f"d_prop_std_{k}")]).cpu().numpy()
                                if k in (1, 4, 8)
                                else scale16
                            )
                            arrays[f"scale{k}"] = sc_k
                            arrays[f"div12_target{k}"] = np.full((12, sdim), np.nan, dtype=np.float32)

                        if mode == "slip" and str(seed) in audit_rows:
                            check_audited_seed(dict(row, data=arrays), audit_rows[str(seed)])
                        row["div12_candidates"] = []
                        for i, chunk in enumerate(div12):
                            snap.restore()
                            res, realized, acts16 = branch_k16(env, ctrl.policy, hist, chunk, tail_rng, limit - t, enc, device)
                            res["name"] = DIV_NAMES[i]
                            res["family"] = DIV_FAMILIES[i]
                            row["div12_candidates"].append(res)
                            arrays["div12_actions16"][i] = acts16
                            for k, xk in realized.items():
                                arrays[f"div12_target{k}"][i] = (xk - origin) / arrays[f"scale{k}"]

                        if q:
                            snap.restore()
                            cont, _, _ = branch_k16(env, ctrl.policy, hist, list(q), before_rng, limit - t, enc, device)
                            row["continued"] = cont
                        else:
                            row["continued"] = dict(row["div12_candidates"][0])
                        row["fork_branches_wall_ms"] = round(1000.0 * (time.perf_counter() - t_fork0), 2)
                        break

                    if not q:
                        q.extend(sample(ctrl.policy, hist, device))
                    cmd = q.popleft()
                    last_cmd = cmd.copy()
                    monitor.record_action(last_cmd)
                    trace.update(np.ascontiguousarray(cmd))
                    obs, done, ok = step(env, cmd, visual)
                    hist.append(obs)
                    if ok or done:
                        break

                if row["intervention"] is None:
                    row.update(
                        onset=int(env.perturbation_step),
                        continued=dict(success=bool(ok), steps=int(t_end)),
                        prefix_wall_ms=round(1000.0 * (time.perf_counter() - t_ep0), 2),
                    )

                if arrays is None and mode == "slip" and str(seed) in audit_rows:
                    check_audited_seed(row, audit_rows[str(seed)])
                if arrays is not None:
                    tmp = tag.with_suffix(".part.npz")
                    np.savez_compressed(tmp, **arrays)
                    tmp.replace(tag.with_suffix(".npz"))
                    row["npz_sha256"] = file_sha256(tag.with_suffix(".npz"))
                write_json(tag, row)
                print(
                    f"[A3-Expand | {task} | {mode:5s}] seed={seed} fork={row['intervention']} "
                    f"q={row.get('queue')} ov={row.get('override_remaining')} cont={int(row['continued']['success'])}",
                    flush=True,
                )
    finally:
        if visual:
            env.close()
    print("A3 STEP 2 EXPANSION COLLECTION COMPLETE", out_dir, flush=True)


@torch.no_grad()
def evaluate_a3_task(
    rows: List[dict],
    clean_det_wm,
    k16_models: Dict[str, LongHorizonWorldModel],
    bank: Dict[str, torch.Tensor],
    device: torch.device,
    k_nn: int = 5,
) -> dict:
    """Evaluate Real K8/K16 and Clean/OOD K8 vs Causal-K16 vs Oracle-A16 across 12/13/2-way + queue strata."""
    n = len(rows)
    b0 = np.array([r["baseline"] for r in rows], dtype=np.int64)
    rev = np.array([int(r["y_div12"][REVERSE_IDX]) if "y_div12" in r else r["baseline"] for r in rows], dtype=np.int64)
    ub2_13 = np.array([max(int(r["y_div12"].max()), r["baseline"]) if "y_div12" in r else r["baseline"] for r in rows], dtype=np.int64)
    sr_b0, sr_ub2 = float(b0.mean()), float(ub2_13.mean())

    exo_dim, prop_dim = clean_det_wm.exo_dim, clean_det_wm.prop_dim
    exo_mean, exo_std = clean_det_wm.exo_mean.cpu().numpy(), clean_det_wm.exo_std.cpu().numpy()

    complete_mask = np.array([complete_diagnostics(r) for r in rows], dtype=bool)
    n_excluded_diag = int((~complete_mask).sum())
    forks = [r for r in rows if "y_div12" in r]

    def pack_vec(vec: np.ndarray, mask: Optional[np.ndarray] = None) -> dict:
        v = vec if mask is None else vec[mask]
        ref_b0 = b0 if mask is None else b0[mask]
        ref_rev = rev if mask is None else rev[mask]
        ref_ub2 = ub2_13 if mask is None else ub2_13[mask]
        ok = int(v.sum())
        nn = len(v)
        ci_lo, ci_hi = wilson_ci95(ok, nn)
        return {
            "successes": ok,
            "n": nn,
            "success_rate": round(ok / max(1, nn), 4),
            "ci95_wilson": [ci_lo, ci_hi],
            "vs_fifo": paired_comparison(v, ref_b0),
            "vs_fixed_reverse": paired_comparison(v, ref_rev),
            "recovery_utilization": compute_recovery_utilization(float(v.mean()) if nn else 0.0, float(ref_b0.mean()) if nn else 0.0, float(ref_ub2.mean()) if nn else 0.0),
        }

    def queue_strata_summary(vec: np.ndarray) -> dict:
        out = {}
        for label, pred_fn in [
            ("queue_empty_0", lambda r: "y_div12" in r and int(r["queue"]) == 0),
            ("queue_partial_1_7", lambda r: "y_div12" in r and 0 < int(r["queue"]) < 8),
            ("queue_full_8", lambda r: "y_div12" in r and int(r["queue"]) >= 8),
        ]:
            m = np.array([pred_fn(r) for r in rows], dtype=bool)
            if int(m.sum()) > 0:
                out[label] = pack_vec(vec, m)
        return out

    # Realized K8 / K16 12-way diagnostics (common complete_mask only!)
    real_res = {}
    for k in (8, 16):
        out12 = b0.copy()
        pas = []
        for idx, r in enumerate(rows):
            if "y_div12" not in r or not complete_mask[idx]:
                continue
            d = r["data"]
            origin = d["context"][exo_dim + prop_dim :]
            st = origin[None, :] + d[f"div12_target{k}"] * d[f"scale{k}"][None, :]
            e = (st[:, :exo_dim] - exo_mean) / exo_std
            dist = knn_distance(torch.from_numpy(e.astype(np.float32)).to(device), bank["exo"], k_nn=k_nn)
            c = concordance(r["y_div12"], -dist)
            if c is not None:
                pas.append(c)
            out12[idx] = int(r["y_div12"][int(np.argmin(dist))])
        real_res[f"real_k{k}"] = {
            "12way_complete_only": pack_vec(out12, complete_mask),
            "pair_acc_12": round(float(np.mean(pas)), 4) if pas else None,
            "n_mixed_forks": len(pas),
            "excluded_incomplete_k16": n_excluded_diag,
        }

    models_out = {}
    raw_vecs = {"b0": b0, "rev": rev, "ub2_13": ub2_13}
    for mlabel, model in k16_models.items():
        var_out = {}
        for variant in ("wm_k8", "wm_k16_causal_a8", "wm_k16_oracle_a16"):
            k = 8 if variant == "wm_k8" else 16
            is_oracle_a16 = variant == "wm_k16_oracle_a16"
            m_scale = torch.cat([getattr(model, f"d_exo_std_{k}"), getattr(model, f"d_prop_std_{k}")]).cpu().numpy()
            out12, out13, out2 = b0.copy(), b0.copy(), b0.copy()
            pas, rhos = [], []

            for idx, r in enumerate(rows):
                if "y_div12" not in r:
                    continue
                if is_oracle_a16 and not complete_mask[idx]:
                    continue
                d = r["data"]
                ctx = d["context"]
                c_t = torch.as_tensor(ctx, dtype=torch.float32, device=device)[None]
                v0, p0, v, p = torch.split(c_t, [exo_dim, prop_dim] * 2, dim=1)
                origin = ctx[exo_dim + prop_dim :]
                fifo_a8 = build_causal_fifo_proxy(d["pending"], r["queue"], d["div12_actions"][0])[None, :, :]

                if variant == "wm_k8":
                    a13 = np.concatenate([d["div12_actions"], fifo_a8], axis=0)
                    at = torch.as_tensor(a13, dtype=torch.float32, device=device)
                    mu_e, _, mu_p, _ = model.forward_horizon(8, v0.expand(13, -1), v.expand(13, -1), p0.expand(13, -1), p.expand(13, -1), at)
                elif variant == "wm_k16_causal_a8":
                    a13 = np.concatenate([d["div12_actions"], fifo_a8], axis=0)
                    at = torch.as_tensor(a13, dtype=torch.float32, device=device)
                    mu_e, _, mu_p, _ = model.forward_k16_from_a8(v0.expand(13, -1), v.expand(13, -1), p0.expand(13, -1), p.expand(13, -1), at)
                else:
                    at = torch.as_tensor(d["div12_actions16"], dtype=torch.float32, device=device)
                    mu_e, _, mu_p, _ = model.forward_horizon(16, v0.expand(12, -1), v.expand(12, -1), p0.expand(12, -1), p.expand(12, -1), at)

                pred_delta = torch.cat([mu_e, mu_p], dim=-1).cpu().numpy()
                pred_st = origin[None, :] + pred_delta * m_scale[None, :]
                ep = (pred_st[:, :exo_dim] - exo_mean) / exo_std
                dist = knn_distance(torch.from_numpy(ep.astype(np.float32)).to(device), bank["exo"], k_nn=k_nn)

                y12 = r["y_div12"]
                y13 = np.concatenate([y12, [r["baseline"]]])
                out12[idx] = int(y12[int(np.argmin(dist[:12]))])
                if not is_oracle_a16:
                    out13[idx] = int(y13[select_from_scores(-dist, True, 0.0)])
                    # True 2-way B0 (FIFO=12 vs Reverse=REVERSE_IDX; B0 raw distance is pool-size invariant)
                    out2[idx] = int(y12[REVERSE_IDX]) if dist[REVERSE_IDX] < dist[12] else int(r["baseline"])

                if complete_mask[idx]:
                    c = concordance(y12, -dist[:12])
                    if c is not None:
                        pas.append(c)
                    real_st = origin[None, :] + d[f"div12_target{k}"] * d[f"scale{k}"][None, :]
                    er = (real_st[:, :exo_dim] - exo_mean) / exo_std
                    d_real = knn_distance(torch.from_numpy(er.astype(np.float32)).to(device), bank["exo"], k_nn=k_nn)
                    rho = spearman_corr(dist[:12], d_real)
                    if rho is not None:
                        rhos.append(rho)

            raw_vecs[f"{mlabel}_{variant}_12"] = out12
            raw_vecs[f"{mlabel}_{variant}_13"] = out13
            raw_vecs[f"{mlabel}_{variant}_2"] = out2
            var_out[variant] = {
                "horizon": k,
                "causal": not is_oracle_a16,
                "12way": pack_vec(out12, complete_mask if is_oracle_a16 else None),
                "13way": None if is_oracle_a16 else pack_vec(out13),
                "2way_fifo_vs_reverse": None if is_oracle_a16 else pack_vec(out2),
                "queue_strata_13way": None if is_oracle_a16 else queue_strata_summary(out13),
                "queue_strata_2way": None if is_oracle_a16 else queue_strata_summary(out2),
                "pair_acc_12_complete": round(float(np.mean(pas)), 4) if pas else None,
                "n_mixed_forks": len(pas),
                "spearman_vs_real_complete": round(float(np.mean(rhos)), 4) if rhos else None,
            }
        models_out[mlabel] = var_out

    return {
        "n_episodes": n,
        "n_forks": len(forks),
        "trigger_rate": round(len(forks) / max(1, n), 4),
        "excluded_incomplete_k16": n_excluded_diag,
        "baselines": {
            "FIFO": pack_vec(b0),
            "Fixed_Reverse": pack_vec(rev),
            "UB2_Diverse12_Oracle_13way": pack_vec(ub2_13),
        },
        "factual_real_states": real_res,
        "models": models_out,
        "_raw_vecs": raw_vecs,
    }


def evaluate_step2_decision_gate(
    per_task_slip: Dict[str, dict],
    per_task_clean: Dict[str, dict],
) -> dict:
    """Step 2 Pre-Registered Gate: OOD Final, B0, 13-way Causal K16 vs K8."""
    deltas_by_task = {}
    total_k8, total_k16, total_n = 0, 0, 0
    for t, res in per_task_slip.items():
        k8_ok = res["models"]["ood_final"]["wm_k8"]["13way"]["successes"]
        k16_ok = res["models"]["ood_final"]["wm_k16_causal_a8"]["13way"]["successes"]
        nt = res["n_episodes"]
        deltas_by_task[t] = {"k8": k8_ok, "k16": k16_ok, "delta": k16_ok - k8_ok, "n": nt}
        total_k8 += k8_ok
        total_k16 += k16_ok
        total_n += nt

    clean_net_loss = None
    if per_task_clean:
        c_fifo = sum(r["baselines"]["FIFO"]["successes"] for r in per_task_clean.values())
        c_k16 = sum(r["models"]["ood_final"]["wm_k16_causal_a8"]["13way"]["successes"] for r in per_task_clean.values())
        clean_net_loss = int(c_fifo - c_k16)
        c_k8 = sum(r["models"]["ood_final"]["wm_k8"]["13way"]["successes"] for r in per_task_clean.values())

    pooled_gain = total_k16 - total_k8
    no_task_drop = all(v["delta"] >= 0 for v in deltas_by_task.values())
    complete = (set(per_task_slip) == set(per_task_clean) == {"libero2", "libero3"}
                and all(x["n_episodes"] == 25 for g in (per_task_slip, per_task_clean) for x in g.values()))
    clean_ok = clean_net_loss is not None and clean_net_loss <= 1
    adopt_k16 = bool(complete and pooled_gain >= 2 and no_task_drop and clean_ok)

    return {
        "primary_comparison": "ood_final | B0_global_knn | 13way | causal_K16 vs K8",
        "per_task": deltas_by_task,
        "pooled_k8": total_k8,
        "pooled_k16": total_k16,
        "pooled_n": total_n,
        "pooled_net_gain": pooled_gain,
        "no_task_drop": no_task_drop,
        "eligible": complete,
        "clean_net_loss_vs_k8": int(c_k8 - c_k16) if per_task_clean else None,
        "clean_net_loss_episodes": clean_net_loss,
        "clean_ok_le_1": clean_ok,
        "adopt_k16_over_k8": adopt_k16,
        "recommended_horizon": ("k16_causal_a8" if adopt_k16 else "k8") if complete else None,
    }


def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def run_merge_and_eval(args) -> None:
    device = torch.device(args.device)
    torch.set_num_threads(1)

    task_specs = []
    for raw in args.task_spec:
        # Format: task=dir1,dir2|clean_dir1,clean_dir2|ckpt_root
        tname, rest = raw.split("=", 1)
        parts = rest.split("|")
        slip_dirs = [Path(x) for x in parts[0].split(",") if x]
        clean_dirs = [Path(x) for x in parts[1].split(",") if x] if len(parts) > 1 and parts[1] else slip_dirs
        ckpt_root = Path(parts[2])
        if any(t[0] == tname for t in task_specs):
            raise ValueError(f"Duplicate task {tname}")
        task_specs.append((tname, slip_dirs, clean_dirs, ckpt_root))

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    full_report = {
        "protocol": "a3_step2_merge_eval_v1",
        "seed_range": [args.start, args.start + args.n - 1],
        "tasks": {},
        "manifest": [],
    }
    slip_by_task: Dict[str, dict] = {}
    clean_by_task: Dict[str, dict] = {}

    for task, slip_dirs, clean_dirs, ckpt_root in task_specs:
        det_wm, _ = load_world_model(str(resolve_wm_path(task, None)), device)
        bank = build_expert_bank(task, det_wm, device)

        k16_models = {}
        for label, rel in [
            ("clean_final", "clean_s42/final.pt"),
            ("ood_final", "ood_s42/final.pt"),
            ("clean_best", "clean_s42/best.pt"),
            ("ood_best", "ood_s42/best.pt"),
        ]:
            p = ckpt_root / rel
            if p.exists() or label.endswith("_final"):
                k16_models[label] = checked_model(p, device, task)
        for d in set(slip_dirs + clean_dirs):
            cfg = json.loads((d / "config.json").read_text())
            if "k16_ckpt_sha256" in cfg and cfg["k16_ckpt_sha256"] != file_sha256(ckpt_root / "ood_s42/final.pt"):
                raise ValueError(f"Frozen checkpoint changed: {d}")

        slip_rows, slip_man = merge_task_records(task, slip_dirs, "slip", args.start, args.n, allow_partial=args.allow_partial)
        slip_res = evaluate_a3_task(slip_rows, det_wm, k16_models, bank, device, k_nn=args.k_nn)
        slip_by_task[task] = slip_res
        full_report["manifest"].extend(slip_man)

        t_entry = {"slip": strip_private(slip_res)}
        clean_rows, clean_man = merge_task_records(task, clean_dirs, "clean", args.start, args.n, allow_partial=args.allow_partial)
        verify_pair(slip_rows, clean_rows)
        if clean_rows:
            clean_res = evaluate_a3_task(clean_rows, det_wm, k16_models, bank, device, k_nn=args.k_nn)
            clean_by_task[task] = clean_res
            t_entry["clean"] = strip_private(clean_res)
            full_report["manifest"].extend(clean_man)

        full_report["tasks"][task] = t_entry
        print(
            f"[A3-Step2 | {task}] n={slip_res['n_episodes']} FIFO={slip_res['baselines']['FIFO']['successes']} "
            f"Rev={slip_res['baselines']['Fixed_Reverse']['successes']} "
            f"OOD_K8_13={slip_res['models']['ood_final']['wm_k8']['13way']['successes']} "
            f"OOD_K16_13={slip_res['models']['ood_final']['wm_k16_causal_a8']['13way']['successes']} "
            f"OOD_K8_2w={slip_res['models']['ood_final']['wm_k8']['2way_fifo_vs_reverse']['successes']} "
            f"OOD_K16_2w={slip_res['models']['ood_final']['wm_k16_causal_a8']['2way_fifo_vs_reverse']['successes']}",
            flush=True,
        )

    gate = evaluate_step2_decision_gate(slip_by_task, clean_by_task)
    if args.k_nn != 5 or args.start != 25 or args.n != 25:
        gate.update(eligible=False, adopt_k16_over_k8=False, recommended_horizon=None)
    for mode, group in (("slip",slip_by_task),("clean",clean_by_task)):
        if group:
            vectors = [x["_raw_vecs"] for x in group.values()]
            def pooled(key):
                return np.concatenate([x[key] for x in vectors])
            gate[mode + "_paired_k16_vs_k8"] = paired_comparison(
                pooled("ood_final_wm_k16_causal_a8_13"), pooled("ood_final_wm_k8_13"))
    full_report["decision_gate"] = gate
    print("\n=== STEP 2 K16-vs-K8 DECISION GATE ===")
    print(json.dumps(full_report["decision_gate"], indent=2), flush=True)

    save_json(out_dir / "a3_step2_merged_report.json", full_report)
    save_json(out_dir / "a3_step2_manifest.json", {"manifest": full_report["manifest"]})
    print(f"[A3-Step2] Saved -> {out_dir / 'a3_step2_merged_report.json'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="A3 Follow-Up Step 2: Expansion Collection & Verified Merge Evaluation")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect_expand")
    pc.add_argument("task", choices=("tool_hang", "libero2", "libero3", "libero4", "libero8"))
    pc.add_argument("out", type=Path)
    pc.add_argument("--audit_report", type=Path, help="Require successful fresh-scene repeat audit")
    pc.add_argument("--k16_ckpt", type=Path, required=True, help="Frozen A3 K16 checkpoint (for scale16 verification; zero retraining)")
    pc.add_argument("--trigger", choices=TRIGGER_CHOICES, default="falling_edge")
    pc.add_argument("--perturbation", choices=PERTURBATION_CHOICES, default=None)
    pc.add_argument("--modes", nargs="+", choices=("slip", "clean"), default=["slip", "clean"])
    pc.add_argument("--start", type=int, default=30)
    pc.add_argument("--n", type=int, default=20)

    pm = sub.add_parser("merge_and_eval")
    pm.add_argument("--task_spec", nargs="+", required=True, help="task=slip_dir1,slip_dir2|clean_dir1|ckpt_root")
    pm.add_argument("--out_dir", type=Path, required=True)
    pm.add_argument("--start", type=int, default=25)
    pm.add_argument("--n", type=int, default=25)
    pm.add_argument("--k_nn", type=int, default=5)
    pm.add_argument("--allow_partial", action="store_true")
    pm.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    args = p.parse_args()
    if args.cmd == "collect_expand":
        collect_expand(args)
    else:
        run_merge_and_eval(args)


if __name__ == "__main__":
    main()
