"""Gate Test 1: Diverse Recovery Proposal Headroom Probe.

Breaks the Proposal Collapse observed in frozen-DP Best-of-8 resampling by
testing heterogeneous 8-step recovery interventions from the EXACT same
verified MuJoCo ForkState, then handing control back to the frozen DP with
common random numbers:
  - Family A (dp_base, 2): standard frozen DP draws (candidate 0 = natural draw)
  - Family B (dp_noisy, 4): action-space exploration noise (sigma=0.4/0.8) +
                            negative-FIFO repulsion away from pending chunk
  - Family C (primitives, 6): task-agnostic 8-step physical recovery primitives
                            (retreat+open, lift+hold, descend+regrasp,
                             retract_xy, pause+settle, reverse_last_cmd)

Outputs per-seed JSON + NPZ (directly compatible with `gate2_manifold.py` and
`gate3_ood_wm.py`) and an aggregated `gate1_summary.json` reporting per-family
and per-primitive Oracle rescue headroom plus action/state diversity.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from hs_dp.eval_stage_correction import TASKS, load_lowdim, load_visual
from hs_dp.models.forward_world_model import CausalWorldModelMonitor, load_world_model
from recovery.collect import Alarm, branch, features, predict, sample, step, write_json
from scripts.settled_replay import ForkState

KS = (1, 4, 8)
MODES = ("oracle", "wm")

CANDIDATE_SPECS: List[Tuple[str, str]] = [
    ("dp_0", "dp_base"),
    ("dp_1", "dp_base"),
    ("noisy_s04_a", "dp_noisy"),
    ("noisy_s04_open", "dp_noisy"),
    ("noisy_s08_a", "dp_noisy"),
    ("neg_fifo_repel", "dp_noisy"),
    ("prim_retreat_open", "primitives"),
    ("prim_lift_hold", "primitives"),
    ("prim_descend_grasp", "primitives"),
    ("prim_retract_xy", "primitives"),
    ("prim_pause_settle", "primitives"),
    ("prim_reverse_cmd", "primitives"),
]


def clip_action(chunk: np.ndarray) -> np.ndarray:
    out = np.asarray(chunk, dtype=np.float32).copy()
    out[:, :6] = np.clip(out[:, :6], -1.0, 1.0)
    out[:, 6] = np.clip(out[:, 6], -1.0, 1.0)
    return out


def build_diverse_candidates(
    policy,
    hist,
    q: deque,
    last_cmd: Optional[np.ndarray],
    act_std: np.ndarray,
    seed: int,
    device: torch.device,
) -> Tuple[List[np.ndarray], torch.Tensor, torch.Tensor]:
    """Generate 12 heterogeneous 8-step candidate chunks.

    Returns (candidates, before_rng, tail_rng) where candidate 0 is the exact
    natural next DP draw and tail_rng is shared across all 12 branches.
    """
    before_rng = torch.cuda.get_rng_state()
    dp0 = sample(policy, hist, device)
    tail_rng = torch.cuda.get_rng_state()

    torch.cuda.manual_seed(31000000 + 32 * seed + 1)
    dp1 = sample(policy, hist, device)

    rng = np.random.default_rng(41000000 + 32 * seed)
    scale6 = np.maximum(act_std[:6], 0.05).astype(np.float32)

    # Family B: action-space exploration + negative FIFO repulsion
    n1 = dp0.copy()
    n1[:, :6] += rng.normal(0.0, 0.4, size=(8, 6)).astype(np.float32) * scale6[None, :]

    n2 = dp0.copy()
    n2[:, :6] += rng.normal(0.0, 0.4, size=(8, 6)).astype(np.float32) * scale6[None, :]
    n2[:, 6] = -1.0

    n3 = dp0.copy()
    n3[:, :6] += rng.normal(0.0, 0.8, size=(8, 6)).astype(np.float32) * scale6[None, :]

    neg_fifo = dp0.copy()
    if len(q) > 0:
        pend = np.stack(list(q), axis=0).astype(np.float32)
        m = min(8, len(pend))
        diff = dp0[:m, :6] - pend[:m, :6]
        # If dp0 and pending are nearly collinear, inject orthogonal XY push + lift
        if float(np.linalg.norm(diff)) < 0.15:
            neg_fifo[:, 0] = -0.5 * pend[0, 0] + rng.normal(0.0, 0.25)
            neg_fifo[:, 1] = -0.5 * pend[0, 1] + rng.normal(0.0, 0.25)
            neg_fifo[:, 2] = np.clip(dp0[:, 2] + 0.35, -1.0, 1.0)
        else:
            neg_fifo[:m, :6] = dp0[:m, :6] + 1.2 * diff
        neg_fifo[:, 6] = -1.0
    else:
        neg_fifo[:, :2] = -0.5 * dp0[:, :2]
        neg_fifo[:, 2] = np.clip(dp0[:, 2] + 0.35, -1.0, 1.0)
        neg_fifo[:, 6] = -1.0

    # Family C: 6 task-agnostic physical recovery primitives (8 steps each)
    grip_curr = float(last_cmd[6]) if last_cmd is not None else float(dp0[0, 6])

    p_retreat_open = np.tile(np.array([0.0, 0.0, 0.50, 0.0, 0.0, 0.0, -1.0], dtype=np.float32), (8, 1))
    p_lift_hold = np.tile(np.array([0.0, 0.0, 0.40, 0.0, 0.0, 0.0, grip_curr], dtype=np.float32), (8, 1))

    p_descend_grasp = np.zeros((8, 7), dtype=np.float32)
    p_descend_grasp[:4, 2] = -0.50
    p_descend_grasp[:4, 6] = -1.0
    p_descend_grasp[4:, 2] = -0.20
    p_descend_grasp[4:, 6] = 1.0

    p_retract_xy = np.tile(np.array([-0.30, 0.0, 0.35, 0.0, 0.0, 0.0, -1.0], dtype=np.float32), (8, 1))
    p_pause_settle = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32), (8, 1))

    p_reverse_cmd = np.zeros((8, 7), dtype=np.float32)
    if last_cmd is not None:
        p_reverse_cmd[:, :3] = np.clip(-0.6 * last_cmd[:3], -0.6, 0.6)
    else:
        p_reverse_cmd[:, :3] = np.clip(-0.6 * dp0[0, :3], -0.6, 0.6)
    p_reverse_cmd[:, 6] = -1.0

    candidates = [
        clip_action(c)
        for c in (
            dp0,
            dp1,
            n1,
            n2,
            n3,
            neg_fifo,
            p_retreat_open,
            p_lift_hold,
            p_descend_grasp,
            p_retract_xy,
            p_pause_settle,
            p_reverse_cmd,
        )
    ]
    assert len(candidates) == len(CANDIDATE_SPECS)
    return candidates, before_rng, tail_rng


def fork_diverse(env, policy, model, hist, states, q, last_cmd, remaining, encoder, device, seed, row):
    snap = ForkState(env)
    row["state_sha256"] = hashlib.sha256(snap.read_state()).hexdigest()
    row["queue"] = len(q)
    act_std = model.act_std.cpu().numpy()
    candidates, before_rng, tail_rng = build_diverse_candidates(
        policy, hist, q, last_cmd, act_std, seed, device
    )
    chunks = np.stack(candidates, axis=0)  # (12, 8, 7)
    data = predict(model, states, chunks, device)
    data["pending"] = np.zeros((8, 7), dtype=np.float32)
    if q:
        data["pending"][: len(q)] = np.stack(list(q), axis=0)
    origin = np.concatenate(states[-1])
    for k in KS:
        data[f"target{k}"] = np.full_like(data[f"mu{k}"], np.nan)

    # Exact one-step physics replay check before accepting any branch labels
    probe = candidates[0][0]
    step(env, probe, encoder is not None)
    expected = snap.read_state()
    snap.restore()
    step(env, probe, encoder is not None)
    if expected != snap.read_state():
        raise RuntimeError("Physics replay mismatch")
    row["verified"] = True
    row["candidate_names"] = [n for n, _ in CANDIDATE_SPECS]
    row["candidate_families"] = [f for _, f in CANDIDATE_SPECS]
    row["candidates"] = []

    for i, chunk in enumerate(candidates):
        snap.restore()
        result, realized = branch(env, policy, hist, chunk, tail_rng, remaining, encoder, device, True)
        result["name"] = CANDIDATE_SPECS[i][0]
        result["family"] = CANDIDATE_SPECS[i][1]
        row["candidates"].append(result)
        for k, x in realized.items():
            data[f"target{k}"][i] = (x - origin) / data[f"scale{k}"]
        print(f"  branch {row['mode']} seed={seed} [{i:2d}:{result['name']}] ok={result['success']} steps={result['steps_from_fork']}", flush=True)

    if q:
        snap.restore()
        row["continued"], _ = branch(env, policy, hist, list(q), before_rng, remaining, encoder, device, False)
    else:
        row["continued"] = {
            "success": row["candidates"][0]["success"],
            "steps_from_fork": row["candidates"][0]["steps_from_fork"],
        }

    # Family-level best-of summary
    row["best_by_family"] = {}
    for fam in ("dp_base", "dp_noisy", "primitives"):
        row["best_by_family"][fam] = any(c["success"] for c in row["candidates"] if c["family"] == fam)
    row["best_by_family"]["all"] = any(c["success"] for c in row["candidates"])
    return data


@torch.no_grad()
def run_episode(task, mode, seed, env, policy, encoder, model, device):
    visual = encoder is not None
    pert, nominal, threshold = TASKS[task]
    limit = nominal + 150
    random.seed(seed)
    np.random.seed(seed)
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

    torch.manual_seed(820000 + seed)
    monitor = CausalWorldModelMonitor(model, device)
    alarm = Alarm(threshold)
    hist, states, q = deque([obs, obs], maxlen=2), deque(maxlen=2), deque()
    trace = hashlib.sha256()
    history: List[float] = []
    last_cmd: Optional[np.ndarray] = None
    row = dict(
        task=task,
        mode=mode,
        seed=seed,
        perturbation=pert,
        limit=limit,
        threshold=threshold,
        intervention=None,
        verified=False,
        alarm_delay=8,
    )
    ok = False
    for t in range(limit):
        x = features(obs, encoder, device)
        states.append(x)
        sc = round(float(monitor.observe(*x)["wm_exo_k8"]), 4)
        history.append(sc)
        live = alarm.update(t, sc)
        for v in (obs.values() if visual else [obs]):
            trace.update(np.ascontiguousarray(v))
        fire = (env.perturbation_step >= 0 and t == env.perturbation_step + 8) if mode == "oracle" else live
        if fire:
            row.update(
                intervention=t,
                onset=int(env.perturbation_step),
                first_alarm=alarm.first,
                prefix=trace.hexdigest(),
                surprise=history[-9:],
                override_remaining=int(env.slip_steps_remaining),
            )
            print(f"[Gate1] fork {mode} seed={seed} t={t} onset={env.perturbation_step} alarm={alarm.first} q={len(q)}", flush=True)
            data = fork_diverse(env, policy, model, hist, states, q, last_cmd, limit - t, encoder, device, seed, row)
            return row, data
        if not q:
            q.extend(sample(policy, hist, device))
        cmd = q.popleft()
        last_cmd = cmd.copy()
        monitor.record_action(last_cmd)
        trace.update(np.ascontiguousarray(cmd))
        obs, done, ok = step(env, cmd, visual)
        hist.append(obs)
        if ok or done:
            break
    row.update(
        first_alarm=alarm.first,
        onset=int(env.perturbation_step),
        continued=dict(success=ok, steps=t + 1),
        peak=max(history) if history else 0.0,
    )
    return row, None


def summarize_gate1(out_dir: Path, cfg: dict, act_mean: np.ndarray, act_std: np.ndarray) -> dict:
    report = {"config": cfg, "conditions": {}}
    for mode in cfg["modes"]:
        rows = []
        act_stds, tgt8_stds = [], []
        for seed in range(cfg["start"], cfg["start"] + cfg["n"]):
            p = out_dir / f"{seed}_{mode}.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            rows.append(r)
            npz_p = p.with_suffix(".npz")
            if r.get("intervention") is not None and npz_p.exists():
                with np.load(npz_p, allow_pickle=False) as z:
                    an = (z["actions"] - act_mean[None, None, :]) / act_std[None, None, :]
                    act_stds.append(float(an.std(axis=0).mean()))
                    if np.isfinite(z["target8"]).all():
                        tgt8_stds.append(float(z["target8"].std(axis=0).mean()))

        if not rows:
            continue
        n = len(rows)
        forks = [r for r in rows if r.get("intervention") is not None]
        skipped_ok = sum(int(r["continued"]["success"]) for r in rows if r.get("intervention") is None)
        cont_ok = sum(int(r["continued"]["success"]) for r in rows)

        fam_stats = {}
        for fam in ("dp_base", "dp_noisy", "primitives", "all"):
            ok_cnt = skipped_ok + sum(int(r["best_by_family"][fam]) for r in forks)
            rescued = sum(int((not r["continued"]["success"]) and r["best_by_family"][fam]) for r in forks)
            fam_stats[fam] = {
                "oracle_best_successes": ok_cnt,
                "oracle_best_rate": round(ok_cnt / n, 4),
                "rescued_from_fifo_fail": rescued,
                "oracle_or_continue_successes": cont_ok + rescued,
                "headroom_vs_continue_pp": round(100.0 * rescued / n, 2),
            }

        per_cand = {}
        for idx, (cname, fam) in enumerate(CANDIDATE_SPECS):
            c_ok = skipped_ok + sum(int(r["candidates"][idx]["success"]) for r in forks)
            wins = sum(int(r["candidates"][idx]["success"] and not r["continued"]["success"]) for r in forks)
            losses = sum(int((not r["candidates"][idx]["success"]) and r["continued"]["success"]) for r in forks)
            per_cand[cname] = {
                "family": fam,
                "successes": c_ok,
                "rate": round(c_ok / n, 4),
                "wins_vs_continue": wins,
                "losses_vs_continue": losses,
            }

        mixed = sum(
            int(len({int(c["success"]) for c in r["candidates"]}) > 1) for r in forks
        )
        all_fail = sum(
            int((not r["continued"]["success"]) and (not r["best_by_family"]["all"])) for r in forks
        )
        report["conditions"][mode] = {
            "n": n,
            "forks": len(forks),
            "mixed_outcome_states": mixed,
            "continued_successes": cont_ok,
            "continued_rate": round(cont_ok / n, 4),
            "all_candidates_and_fifo_fail": all_fail,
            "mean_cand_action_std_normed": round(float(np.mean(act_stds)), 4) if act_stds else None,
            "mean_realized_target8_std": round(float(np.mean(tgt8_stds)), 4) if tgt8_stds else None,
            "families": fam_stats,
            "per_candidate": per_cand,
        }
    write_json(out_dir / "gate1_summary.json", report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Gate Test 1: Diverse Recovery Headroom Probe")
    p.add_argument("task", choices=("tool_hang", "libero4", "libero8"))
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        task=args.task,
        start=args.start,
        n=args.n,
        modes=args.modes,
        k=len(CANDIDATE_SPECS),
        candidate_names=[n for n, _ in CANDIDATE_SPECS],
        protocol="gate1_diverse_headroom_v1",
    )
    write_json(args.out / "config.json", cfg)

    visual = args.task.startswith("libero")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")

    pert, nom, _ = TASKS[args.task]
    if visual:
        env, ctrl, enc, wm_path = load_visual(int(args.task[-1]), pert, True, True, device)
    else:
        env, ctrl, enc, wm_path = load_lowdim(args.task, pert, nom + 150, True, device)

    try:
        if visual and args.start + args.n > len(env.init_states):
            raise ValueError("Initial state index exceeds LIBERO init_states")
        model, _ = load_world_model(str(wm_path), device)
        print(f"[Gate1] Loaded {args.task} | {torch.cuda.get_device_name(0)} | wm={wm_path.name}", flush=True)
        for seed in range(args.start, args.start + args.n):
            for mode in args.modes:
                tag = args.out / f"{seed}_{mode}.json"
                if tag.exists():
                    continue
                row, arrays = run_episode(args.task, mode, seed, env, ctrl.policy, enc, model, device)
                if arrays is not None:
                    tmp = tag.with_suffix(".part.npz")
                    np.savez_compressed(tmp, **arrays)
                    tmp.replace(tag.with_suffix(".npz"))
                write_json(tag, row)
        summary = summarize_gate1(
            args.out, cfg, model.act_mean.cpu().numpy(), model.act_std.cpu().numpy()
        )
        print("\n=== GATE 1 SUMMARY ===")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if visual:
            env.close()
    print("GATE 1 COMPLETE", args.out)


if __name__ == "__main__":
    main()