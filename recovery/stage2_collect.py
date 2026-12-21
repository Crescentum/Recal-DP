"""Stage 2 / Stage 2B Collection: Shared-ForkState Equal-Budget DP-12 vs Diverse-12.

At the single frozen trigger step t_r (chosen from Stage 1 on Pilot seeds),
saves ONE verified MuJoCo ForkState and executes:
  - Continued (Vanilla DP FIFO continuation; exact real execution, zero future leakage)
  - DP-12: 12 standard frozen DP draws (dp_0 = natural draw = DP + WM-Abort)
  - Diverse-12: reuses exact (dp_0, dp_1) from DP-12 + 10 heterogeneous recovery chunks
                (4 action-space noisy/repel including frozen `noisy_s08_a` + 6 physical primitives)

Supports Stage 2B cross-task (`libero2`, `libero3`) and cross-perturbation
(`--perturbation eef_impulse`, freezing original slip threshold and weights) validation.
All recovery branches share exact `tail_rng` and remaining episode budget.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random
from typing import Dict, List, Optional

import numpy as np
import torch

from recal_dp.eval_stage_correction import TASKS, load_lowdim, load_visual
from recal_dp.models.forward_world_model import CausalWorldModelMonitor, load_world_model
from recovery.collect import branch, features, sample, step, write_json
from recovery.proposals import (
    DIVERSE_SPECS,
    CausalTrigger,
    sample_dp12_and_diverse12,
)
from scripts.settled_replay import ForkState
from recovery.stage2b_protocol import check_cohort, record_event

KS = (1, 4, 8)
TASK_CHOICES = ("tool_hang", "libero2", "libero3", "libero4", "libero8")
TRIGGER_CHOICES = ("delay0", "delay2", "delay4", "delay8", "falling_edge", "oracle")
PERTURBATION_CHOICES = ("slip", "late_slip", "impulse", "eef_impulse")
MODE_CHOICES = ("slip", "eef_impulse", "perturbed", "clean")

HELDOUT_DEFAULTS = {
    "tool_hang": dict(
        start=600000,
        n=30,
        provenance="Strictly unseen held-out seeds; disjoint from WM_det, OOD-WM (500000..500021), and Pilot (410000..410015).",
    ),
    "libero2": dict(
        start=25,
        n=25,
        provenance="Disjoint from WM_det calibration (0..24) and OOD-WM training (strictly within 0..24); note: historically evaluated in earlier Final baseline visual runs.",
    ),
    "libero3": dict(
        start=25,
        n=25,
        provenance="Disjoint from WM_det calibration (0..24) and OOD-WM training (strictly within 0..24); note: historically evaluated in earlier Final baseline visual runs.",
    ),
    "libero4": dict(
        start=25,
        n=16,
        provenance="Disjoint from WM_det calibration (0..24), OOD-WM training (0..19), and Pilot screening (41..49); note: historically evaluated in earlier Final Stage-DP runs.",
    ),
    "libero8": dict(
        start=25,
        n=16,
        provenance="Disjoint from WM_det calibration (0..24), OOD-WM training (0..19), and Pilot screening (41..49); note: historically evaluated in earlier Final Stage-DP runs.",
    ),
}


def resolve_provenance(task: str, perturbation: str, start: int, n: int, override: Optional[str]) -> str:
    if override:
        return override
    if task == "libero4" and perturbation == "eef_impulse":
        return (
            f"Stage 2B cross-perturbation test ({perturbation}: lateral end-effector displacement "
            f"with forced gripper opening) on init states {start}..{start + n - 1} with frozen slip "
            f"threshold (11.7853) and frozen slip OOD-WM (zero retraining/recalibration). "
            f"Stratified reporting: 25..40 Primary (unseen in Pilot screening; previously evaluated under slip in Stage 2), "
            f"41..49 Secondary (previously used in slip Pilot), 25..49 Extended; 0..24 strictly reserved for WM calibration & OOD training."
        )
    return HELDOUT_DEFAULTS[task]["provenance"]


def fork_stage2(
    env,
    policy,
    model,
    hist,
    states,
    q: deque,
    last_cmd: Optional[np.ndarray],
    remaining: int,
    encoder,
    device: torch.device,
    seed: int,
    row: dict,
) -> dict:
    """Execute shared-ForkState DP-12, Diverse-12 (reusing dp_0 & dp_1), and Continued FIFO."""
    visual = encoder is not None
    snap = ForkState(env)
    row["state_sha256"] = hashlib.sha256(snap.read_state()).hexdigest()
    row["queue"] = len(q)

    act_std = model.act_std.cpu().numpy()
    dp12, div12, before_rng, tail_rng = sample_dp12_and_diverse12(
        policy, hist, q, last_cmd, act_std, seed, device
    )

    dp12_arr = np.stack(dp12, axis=0)   # (12, 8, 7)
    div12_arr = np.stack(div12, axis=0)  # (12, 8, 7)
    assert np.array_equal(dp12_arr[:2], div12_arr[:2]), "dp_0/dp_1 sharing invariant violated"

    v0, p0 = states[0]
    v, p = states[1]
    origin = np.concatenate((v, p)).astype(np.float32)
    data: Dict[str, np.ndarray] = {
        "context": np.concatenate((v0, p0, v, p)).astype(np.float32),
        "dp12_actions": dp12_arr,
        "div12_actions": div12_arr,
        "pending": np.zeros((8, 7), dtype=np.float32),
    }
    if q:
        data["pending"][: len(q)] = np.stack(list(q), axis=0)

    state_dim = origin.shape[0]
    for k in KS:
        sc = torch.cat(
            [getattr(model, f"d_exo_std_{k}"), getattr(model, f"d_prop_std_{k}")]
        ).cpu().numpy()
        data[f"scale{k}"] = sc
        data[f"dp12_target{k}"] = np.full((12, state_dim), np.nan, dtype=np.float32)
        data[f"div12_target{k}"] = np.full((12, state_dim), np.nan, dtype=np.float32)

    # Exact 1-step physics replay verification before trusting any counterfactual branches
    probe = dp12[0][0]
    step(env, probe, visual)
    expected = snap.read_state()
    snap.restore()
    step(env, probe, visual)
    if expected != snap.read_state():
        raise RuntimeError(f"Physics replay mismatch at seed={seed}")
    row["verified"] = True

    # 1. Execute all 12 standard DP draws (DP-12)
    row["dp12_candidates"] = []
    for i, chunk in enumerate(dp12):
        snap.restore()
        res, realized = branch(env, policy, hist, chunk, tail_rng, remaining, encoder, device, capture=True)
        if visual and i == 0 and not q:
            record_event(env, res)
        res["name"] = f"dp_{i}"
        row["dp12_candidates"].append(res)
        for k, x in realized.items():
            data[f"dp12_target{k}"][i] = (x - origin) / data[f"scale{k}"]

    # 2. Assemble Diverse-12: reuse exact dp_0 & dp_1 outcomes/targets, execute 10 remaining diverse branches
    row["div12_candidates"] = []
    for i in range(2):
        shared_res = dict(row["dp12_candidates"][i])
        shared_res["name"] = DIVERSE_SPECS[i][0]
        shared_res["family"] = DIVERSE_SPECS[i][1]
        shared_res["shared_with"] = f"dp12_{i}"
        row["div12_candidates"].append(shared_res)
        for k in KS:
            data[f"div12_target{k}"][i] = data[f"dp12_target{k}"][i].copy()

    for i in range(2, len(div12)):
        snap.restore()
        res, realized = branch(env, policy, hist, div12[i], tail_rng, remaining, encoder, device, capture=True)
        res["name"] = DIVERSE_SPECS[i][0]
        res["family"] = DIVERSE_SPECS[i][1]
        res["shared_with"] = None
        row["div12_candidates"].append(res)
        for k, x in realized.items():
            data[f"div12_target{k}"][i] = (x - origin) / data[f"scale{k}"]

    # 3. Independent real FIFO continuation (never feeds future replanned actions back into scoring!)
    if q:
        snap.restore()
        cont, _ = branch(env, policy, hist, list(q), before_rng, remaining, encoder, device, capture=False)
        if visual:
            record_event(env, cont)
        row["continued"] = cont
    else:
        row["continued"] = {k: v for k, v in row["dp12_candidates"][0].items() if k != "name"}
        row["continued"]["shared_with"] = "dp12_0"

    row["dp12_oracle"] = any(c["success"] for c in row["dp12_candidates"])
    row["div12_oracle"] = any(c["success"] for c in row["div12_candidates"])
    return data


@torch.no_grad()
def collect_one(
    task: str,
    mode: str,
    trigger_mode: str,
    seed: int,
    env,
    policy,
    encoder,
    model,
    device: torch.device,
    perturbation_override: Optional[str] = None,
    fifo_replay: Optional[dict] = None,
):
    visual = encoder is not None
    default_pert, nominal, threshold = TASKS[task]
    pert_active = perturbation_override or default_pert
    is_clean = (mode == "clean")
    limit = nominal + (0 if is_clean else 150)
    perturbation = "none" if is_clean else pert_active

    random.seed(seed)
    np.random.seed(seed)
    if visual:
        env.perturbation = perturbation
        env.env.seed(seed)
        _, raw = env.reset(init_state_idx=seed)
        obs = env.extract_visual_obs(raw)
    else:
        env.mode = perturbation
        env.env.seed_state_map.pop(seed, None)
        env.seed(seed)
        obs = env.reset()

    torch.manual_seed(820000 + seed)
    monitor = CausalWorldModelMonitor(model, device)
    trigger = None if trigger_mode == "oracle" else CausalTrigger(trigger_mode, threshold, max_wait=8)
    hist, states, q = deque([obs, obs], maxlen=2), deque(maxlen=2), deque()
    trace = hashlib.sha256()
    history: List[float] = []
    last_cmd: Optional[np.ndarray] = None

    row = dict(
        task=task,
        mode=mode,
        trigger_mode=trigger_mode,
        seed=int(seed),
        perturbation=perturbation,
        limit=int(limit),
        threshold=float(threshold),
        intervention=None,
        verified=False,
    )

    ok = False
    t_end = 0
    for t in range(limit):
        t_end = t + 1
        x = features(obs, encoder, device)
        states.append(x)
        sc = float(monitor.observe(*x)["wm_exo_k8"])  # Same precision as Stage 1.
        history.append(round(sc, 4))

        for v in (obs.values() if visual else [obs]):
            trace.update(np.ascontiguousarray(v))

        if trigger_mode == "oracle":
            fire = (not is_clean) and (env.perturbation_step >= 0) and (t == env.perturbation_step + 8)
            first_alarm = None
        else:
            fire = trigger.update(t, sc)
            first_alarm = trigger.first_alarm

        if fire:
            row.update(
                intervention=int(t),
                onset=int(env.perturbation_step),
                first_alarm=first_alarm,
                prefix=trace.hexdigest(),
                surprise=history[-9:],
                override_remaining=int(env.slip_steps_remaining),
            )
            print(
                f"[Stage2] fork {mode:11s} seed={seed} t={t} onset={env.perturbation_step} alarm={first_alarm} q={len(q)} ov={env.slip_steps_remaining}",
                flush=True,
            )
            if fifo_replay is not None:
                # Old jobs recorded only the prefix. Repeat the exact B0 branch
                # (including clipped dp0 for an empty queue) without other forks.
                snap = ForkState(env)
                row["queue"] = len(q)
                row["state_sha256"] = hashlib.sha256(snap.read_state()).hexdigest()
                for field in ("task", "mode", "seed", "trigger_mode", "perturbation",
                              "threshold", "intervention", "prefix", "queue", "state_sha256"):
                    if row[field] != fifo_replay[field]:
                        raise ValueError(f"FIFO replay mismatch for {field} at seed {seed}")
                chunk = list(q) if q else np.clip(sample(policy, hist, device), -1, 1)
                rng = torch.cuda.get_rng_state()
                snap.restore()
                cont, _ = branch(env, policy, hist, chunk, rng, limit-t, encoder, device, capture=False)
                if any(cont[k] != fifo_replay["continued"][k] for k in ("success", "steps_from_fork")):
                    raise ValueError(f"FIFO replay outcome mismatch at seed {seed}")
                record_event(env, cont)
                row["continued"] = cont
                return row, None
            data = fork_stage2(env, policy, model, hist, states, q, last_cmd, limit - t, encoder, device, seed, row)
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
        first_alarm=None if trigger is None else trigger.first_alarm,
        onset=int(env.perturbation_step),
        continued=dict(success=bool(ok), steps=int(t_end)),
        peak=float(max(history)) if history else 0.0,
    )
    if fifo_replay is not None:
        raise ValueError(f"Missing original trigger on replay at seed {seed}")
    if visual:
        record_event(env, row["continued"])
    return row, None


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2 / 2B Collection: Equal-Budget DP-12 vs Diverse-12")
    p.add_argument("task", choices=TASK_CHOICES)
    p.add_argument("out", type=Path)
    p.add_argument("--trigger", choices=TRIGGER_CHOICES, required=True, help="Frozen trigger rule selected from Stage 1")
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--perturbation", choices=PERTURBATION_CHOICES, default=None, help="Optional perturbation override (keeps frozen threshold!)")
    p.add_argument("--modes", nargs="+", choices=MODE_CHOICES, default=None)
    p.add_argument("--protocol", type=str, default="stage2_paired_contribution_v1")
    p.add_argument("--provenance", type=str, default=None)
    args = p.parse_args()

    default_pert, nom, threshold = TASKS[args.task]
    pert_used = args.perturbation or default_pert
    if args.modes is None:
        pert_mode = "slip" if pert_used == default_pert else pert_used
        modes = [pert_mode, "clean"]
    else:
        modes = list(args.modes)

    hcfg = HELDOUT_DEFAULTS[args.task]
    start = args.start if args.start is not None else hcfg["start"]
    n = args.n if args.n is not None else hcfg["n"]

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        task=args.task,
        trigger=args.trigger,
        perturbation=pert_used,
        default_perturbation=default_pert,
        cross_perturbation=bool(pert_used != default_pert),
        frozen_threshold=float(threshold),
        start=start,
        n=n,
        modes=modes,
        dp_k=12,
        diverse_k=len(DIVERSE_SPECS),
        diverse_names=[nm for nm, _ in DIVERSE_SPECS],
        diverse_families=[fm for _, fm in DIVERSE_SPECS],
        cohort_provenance=resolve_provenance(args.task, pert_used, start, n, args.provenance),
        protocol=args.protocol,
    )
    check_cohort(cfg)
    manifest = args.out / "config.json"
    if manifest.exists():
        prev = json.loads(manifest.read_text())
        if prev.get("protocol") != cfg["protocol"] or prev.get("frozen_threshold") != cfg["frozen_threshold"]:
            raise ValueError("Refusing to mix protocols or thresholds")
        prev_pert = prev.get("perturbation", TASKS[prev["task"]][0])
        if (prev["task"], prev["trigger"], prev_pert, prev["start"], prev["n"], prev["modes"]) != (
            cfg["task"], cfg["trigger"], cfg["perturbation"], cfg["start"], cfg["n"], cfg["modes"]
        ):
            raise ValueError(f"Conflicting config in {manifest}")
    write_json(manifest, cfg)

    visual = args.task.startswith("libero")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")

    if visual:
        env, ctrl, enc, wm_path = load_visual(int(args.task[-1]), pert_used, True, True, device)
    else:
        env, ctrl, enc, wm_path = load_lowdim(args.task, pert_used, nom + 150, True, device)

    try:
        if visual and start + n > len(env.init_states):
            raise ValueError("LIBERO init_states index wrap")
        model, _ = load_world_model(str(wm_path), device)
        print(
            f"[Stage2] task={args.task} pert={pert_used} tau={threshold:.4f} trigger={args.trigger} "
            f"modes={modes} seeds=[{start}..{start+n-1}] | {torch.cuda.get_device_name(0)}",
            flush=True,
        )
        for seed in range(start, start + n):
            for mode in modes:
                tag = args.out / f"{seed}_{mode}.json"
                if tag.exists():
                    continue
                row, arrays = collect_one(
                    args.task,
                    mode,
                    args.trigger,
                    seed,
                    env,
                    ctrl.policy,
                    enc,
                    model,
                    device,
                    perturbation_override=pert_used,
                )
                if arrays is not None:
                    tmp = tag.with_suffix(".part.npz")
                    np.savez_compressed(tmp, **arrays)
                    tmp.replace(tag.with_suffix(".npz"))
                write_json(tag, row)
                print(
                    f"[Stage2] saved {mode:11s} seed={seed} cont={int(row['continued']['success'])} "
                    f"dp12_ora={row.get('dp12_oracle')} div12_ora={row.get('div12_oracle')}",
                    flush=True,
                )
    finally:
        if visual:
            env.close()
    print("STAGE 2 COLLECTION COMPLETE", args.out)


if __name__ == "__main__":
    main()
