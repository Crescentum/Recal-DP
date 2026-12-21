"""Stage 1: Causal Intervention Timing Verification on Pilot Initializations.

Compares 7 trigger policies on the EXACT same untouched Vanilla DP episode prefix
using a single fixed recovery action (`noisy_s08_a`, identical to Pilot Gate 1)
to isolate the effect of intervention timing from candidate selection:
  1. vanilla_dp    : no intervention (Continue FIFO)
  2. delay0        : first_alarm + 0  (strictly causal)
  3. delay2        : first_alarm + 2  (strictly causal)
  4. delay4        : first_alarm + 4  (strictly causal)
  5. delay8        : first_alarm + 8  (strictly causal, current setting)
  6. falling_edge  : min({t > t_a : e_t < e_{t-1}} U {t_a + 8}) (strictly causal)
  7. oracle_timing : onset + 8        (privileged upper-bound diagnostic)

Important:
  - Runs strictly on Pilot initializations (ToolHang 410000..410015, LIBERO 41..49)
    so Stage 2 held-out initializations remain completely untouched by timing selection.
  - Logs `triggered_during_override` and `override_steps_lost` for every trigger
    policy to quantify whether early triggers get overwritten by the environment's
    forced 8-step gripper-open override.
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

from hs_dp.eval_stage_correction import TASKS, load_lowdim, load_visual
from hs_dp.models.forward_world_model import CausalWorldModelMonitor, load_world_model
from recovery.collect import branch, features, sample, step, write_json
from recovery.proposals import CausalTrigger, build_noisy_s08_a
from scripts.settled_replay import ForkState

CAUSAL_METHODS = ("delay0", "delay2", "delay4", "delay8", "falling_edge")
ALL_METHODS = ("vanilla_dp",) + CAUSAL_METHODS + ("oracle_timing",)

def override_overlap(trigger, steps_run, actual_onset):
    """Post-rollout diagnostic only. Both tasks use one eight-step override."""
    if actual_onset < 0:
        return 0
    end = min(trigger + 8, trigger + steps_run, actual_onset + 8)
    return max(0, end - max(trigger, actual_onset))


PILOT_DEFAULTS = {
    "tool_hang": (410000, 16),
    "libero4": (41, 9),
    "libero8": (41, 9),
}


@torch.no_grad()
def run_seed_timing(task: str, mode: str, seed: int, env, policy, encoder, model, device: torch.device) -> dict:
    """Run one untouched Vanilla DP rollout, snapshot every unique trigger step, then replay fixed `noisy_s08_a`."""
    visual = encoder is not None
    pert, nominal, threshold = TASKS[task]
    limit = nominal + (0 if mode == "clean" else 150)
    perturbation = "none" if mode == "clean" else pert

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
    triggers = {m: CausalTrigger(m, threshold, max_wait=8) for m in CAUSAL_METHODS}
    oracle_fired_step: Optional[int] = None

    hist = deque([obs, obs], maxlen=2)
    q = deque()
    snapshots: Dict[int, dict] = {}
    method_step: Dict[str, Optional[int]] = {m: None for m in CAUSAL_METHODS + ("oracle_timing",)}
    surprise_trace: List[float] = []

    ok = False
    t_end = 0
    for t in range(limit):
        t_end = t + 1
        x = features(obs, encoder, device)
        sc = float(monitor.observe(*x)["wm_exo_k8"])
        surprise_trace.append(round(sc, 4))

        fired_here: List[str] = []
        for m, trig in triggers.items():
            if trig.update(t, sc):
                method_step[m] = t
                fired_here.append(m)

        if mode != "clean" and oracle_fired_step is None and env.perturbation_step >= 0 and t == env.perturbation_step + 8:
            oracle_fired_step = t
            method_step["oracle_timing"] = t
            fired_here.append("oracle_timing")

        if fired_here and t not in snapshots:
            snap = ForkState(env)
            snapshots[t] = {
                "snap": snap,
                "state_sha256": hashlib.sha256(snap.read_state()).hexdigest(),
                "hist": list(hist),
                "cuda_rng": torch.cuda.get_rng_state(),
                "queue": len(q),
                "onset_at_t": int(env.perturbation_step),
                "override_remaining": int(env.slip_steps_remaining),
                "surprise_at_t": round(sc, 4),
            }

        if not q:
            q.extend(sample(policy, hist, device))
        cmd = q.popleft()
        monitor.record_action(cmd.copy())
        obs, done, ok = step(env, cmd, visual)
        hist.append(obs)
        if ok or done:
            break

    final_onset = int(env.perturbation_step)
    first_alarm = triggers["delay0"].first_alarm
    vanilla_res = {"success": bool(ok), "steps": int(t_end)}

    # Replay fixed `noisy_s08_a` once per unique snapshotted trigger step t_r
    act_std = model.act_std.cpu().numpy()
    branch_results: Dict[int, dict] = {}
    for t_r in sorted(snapshots.keys()):
        info = snapshots[t_r]
        snap = info["snap"]
        snap.restore()
        torch.cuda.set_rng_state(info["cuda_rng"])
        dp0 = sample(policy, info["hist"], device)
        tail_rng = torch.cuda.get_rng_state()
        noisy_chunk = build_noisy_s08_a(dp0, act_std, seed)

        # Verify exact 1-step physics replay before accepting branch outcome
        probe = noisy_chunk[0]
        step(env, probe, visual)
        expected = snap.read_state()
        snap.restore()
        step(env, probe, visual)
        if expected != snap.read_state():
            raise RuntimeError(f"Physics replay mismatch at seed={seed}, t_r={t_r}")

        snap.restore()
        res, _ = branch(env, policy, info["hist"], noisy_chunk, tail_rng, limit - t_r, encoder, device, capture=False)
        # Measure the actual intervention branch, including early termination
        # and a slip that begins after the trigger. Never feed this to the policy.
        actual_onset = int(env.perturbation_step)
        branch_results[t_r] = {
            "branch_onset": actual_onset,
            "override_steps_lost": override_overlap(t_r, int(res["steps_from_fork"]), actual_onset),
            "success": bool(res["success"]),
            "steps_from_fork": int(res["steps_from_fork"]),
            "total_steps": int(t_r + res["steps_from_fork"]),
            "verified": True,
            "state_sha256": info["state_sha256"],
            "queue": info["queue"],
            "override_remaining": info["override_remaining"],
            "surprise_at_trigger": info["surprise_at_t"],
        }

    # Assemble per-method records
    methods_out: Dict[str, dict] = {
        "vanilla_dp": {
            "triggered": False,
            "t_trigger": None,
            "success": vanilla_res["success"],
            "total_steps": vanilla_res["steps"],
        }
    }
    first_owner_by_step: Dict[int, str] = {}
    for m in CAUSAL_METHODS + ("oracle_timing",):
        t_r = method_step[m]
        if t_r is None:
            methods_out[m] = {
                "triggered": False,
                "t_trigger": None,
                "delay_after_alarm": None,
                "delay_after_onset": None,
                "triggered_before_slip": False,
                "triggered_during_override": False,
                "override_steps_lost": 0,
                "shared_with": "vanilla_dp",
                "success": vanilla_res["success"],
                "total_steps": vanilla_res["steps"],
            }
        else:
            br = branch_results[t_r]
            shared = first_owner_by_step.get(t_r)
            if shared is None:
                first_owner_by_step[t_r] = m
            before_slip = (final_onset < 0) or (t_r < final_onset)
            methods_out[m] = {
                "triggered": True,
                "t_trigger": int(t_r),
                "delay_after_alarm": int(t_r - first_alarm) if first_alarm is not None else None,
                "delay_after_onset": int(t_r - final_onset) if final_onset >= 0 else None,
                "triggered_before_slip": bool(before_slip),
                "triggered_during_override": bool(br["override_remaining"] > 0),
                "override_steps_lost": br["override_steps_lost"],
                "branch_onset": br["branch_onset"],
                "override_remaining_at_fork": br["override_remaining"],
                "state_sha256": br["state_sha256"],
                "verified": br["verified"],
                "queue": int(br["queue"]),
                "surprise_at_trigger": br["surprise_at_trigger"],
                "shared_with": shared,
                "success": br["success"],
                "total_steps": br["total_steps"],
            }

    return {
        "task": task,
        "mode": mode,
        "seed": int(seed),
        "perturbation": perturbation,
        "limit": int(limit),
        "threshold": float(threshold),
        "onset": final_onset,
        "first_alarm": first_alarm,
        "alarm_delay_from_onset": int(first_alarm - final_onset) if (first_alarm is not None and final_onset >= 0) else None,
        "peak_surprise": float(max(surprise_trace)) if surprise_trace else 0.0,
        "methods": methods_out,
    }


def summarize_stage1(out_dir: Path, cfg: dict) -> dict:
    summary = {"config": cfg, "conditions": {}}
    for mode in cfg["modes"]:
        rows = []
        for seed in range(cfg["start"], cfg["start"] + cfg["n"]):
            p = out_dir / f"{seed}_{mode}.json"
            if p.exists():
                rows.append(json.loads(p.read_text()))
        if not rows:
            continue
        n = len(rows)
        van_ok = sum(int(r["methods"]["vanilla_dp"]["success"]) for r in rows)
        slipped = sum(int(r["onset"] >= 0) for r in rows)
        alarmed = sum(int(r["first_alarm"] is not None) for r in rows)
        alarm_delays = [r["alarm_delay_from_onset"] for r in rows if r["alarm_delay_from_onset"] is not None]

        mstats = {}
        for m in ALL_METHODS:
            ok = sum(int(r["methods"][m]["success"]) for r in rows)
            wins = sum(int(r["methods"][m]["success"] and not r["methods"]["vanilla_dp"]["success"]) for r in rows)
            losses = sum(int((not r["methods"][m]["success"]) and r["methods"]["vanilla_dp"]["success"]) for r in rows)
            trig_rows = [r["methods"][m] for r in rows if r["methods"][m]["triggered"]]
            d_alarm = [x["delay_after_alarm"] for x in trig_rows if x.get("delay_after_alarm") is not None]
            d_onset = [x["delay_after_onset"] for x in trig_rows if x.get("delay_after_onset") is not None]
            ov_lost = [x["override_steps_lost"] for x in trig_rows]
            mstats[m] = {
                "successes": ok,
                "n": n,
                "success_rate": round(ok / n, 4),
                "delta_vs_vanilla_pp": round(100.0 * (ok - van_ok) / n, 2),
                "wins_vs_vanilla": wins,
                "losses_vs_vanilla": losses,
                "triggered": len(trig_rows),
                "triggered_before_slip": sum(int(x.get("triggered_before_slip", False)) for x in trig_rows),
                "triggered_during_override": sum(int(x.get("triggered_during_override", False)) for x in trig_rows),
                "fork_during_override_rate": (sum(int(x["triggered_during_override"]) for x in trig_rows) / len(trig_rows)) if trig_rows else None,
                "total_override_steps_lost": sum(ov_lost),
                "mean_override_steps_lost": round(float(np.mean(ov_lost)), 2) if ov_lost else 0.0,
                "mean_delay_after_alarm": round(float(np.mean(d_alarm)), 2) if d_alarm else None,
                "mean_delay_after_onset": round(float(np.mean(d_onset)), 2) if d_onset else None,
            }

        summary["conditions"][mode] = {
            "n": n,
            "slipped_episodes": slipped,
            "alarmed_episodes": alarmed,
            "mean_alarm_delay_from_onset": round(float(np.mean(alarm_delays)), 2) if alarm_delays else None,
            "methods": mstats,
        }
    write_json(out_dir / "stage1_timing_summary.json", summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1: Causal Intervention Timing Verification")
    p.add_argument("task", choices=("tool_hang", "libero4", "libero8"))
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=None)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--modes", nargs="+", choices=("slip", "clean"), default=["slip", "clean"])
    args = p.parse_args()

    def_start, def_n = PILOT_DEFAULTS[args.task]
    start = args.start if args.start is not None else def_start
    n = args.n if args.n is not None else def_n

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        task=args.task,
        cohort="pilot",
        start=start,
        n=n,
        modes=args.modes,
        fixed_recovery_action="noisy_s08_a",
        protocol="stage1_timing_v2",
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
        if visual and start + n > len(env.init_states):
            raise ValueError("LIBERO init_states index wrap")
        model, _ = load_world_model(str(wm_path), device)
        print(f"[Stage1] task={args.task} pilot [{start}..{start+n-1}] | {torch.cuda.get_device_name(0)}", flush=True)
        for seed in range(start, start + n):
            for mode in args.modes:
                tag = args.out / f"{seed}_{mode}.json"
                if tag.exists():
                    continue
                row = run_seed_timing(args.task, mode, seed, env, ctrl.policy, enc, model, device)
                write_json(tag, row)
                ms = row["methods"]
                print(
                    f"[Stage1] {mode:5s} seed={seed} onset={row['onset']} alarm={row['first_alarm']} | "
                    + " ".join(f"{m}:{int(ms[m]['success'])}(t={ms[m]['t_trigger']})" for m in ALL_METHODS),
                    flush=True,
                )
        summary = summarize_stage1(args.out, cfg)
        print("\n=== STAGE 1 TIMING SUMMARY ===")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if visual:
            env.close()
    print("STAGE 1 COMPLETE", args.out)


if __name__ == "__main__":
    main()
