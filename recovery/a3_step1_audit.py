"""A3 Follow-Up Step 1: Reproducibility Drift Audit & Old-Fork Decision Error Table.

Subcommands:
  1. `repro_audit`     : Repeats prefix execution back-to-back on identical config
                         for selected seeds (default L2 {25,26}, L3 {25,27,29}) and
                         compares step-by-step digests against existing Stage 2B and
                         A3 Pilot records to locate the exact first drift point and
                         produce the pairable-sample manifest. Zero WM retraining.
  2. `old_error_table` : Pure offline audit on the 6 frozen Stage 2/2B datasets
                         categorizing every episode into 5 outcome buckets
                         (reverse_only_win, fifo_only_win, both_win,
                         both_fail_other_saves, all_pool_fail) and tabulating
                         2-way B0/B1/B2 errors & harm by queue state and override.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from hs_dp.eval_stage_correction import TASKS, load_lowdim, load_visual
from hs_dp.models.forward_world_model import CausalWorldModelMonitor, load_world_model
from recovery.collect import features, sample, step, write_json
from recovery.gate2_manifold import resolve_wm_path, save_json
from recovery.phase1_a1_action_sensitivity import DEFAULT_RUNS
from recovery.phase2_progress_scoring import (
    ProgressAwareScorer,
    ScoreConfig,
    build_progress_stage_expert_bank,
    predict_states_and_uncertainty,
)
from recovery.proposals import (
    DIVERSE_SPECS,
    CausalTrigger,
    build_causal_fifo_proxy,
    sample_dp12_and_diverse12,
)
from recovery.stage2_eval import load_stage2_records
from recovery.stage2b_protocol import apply_event_sidecar, digest as file_sha256, observed_event
from scripts.settled_replay import ForkState
from recovery.a3_step_reset import new_visual_env, scene_hash

ROOT = Path(__file__).resolve().parents[1]
REVERSE_IDX = next(i for i, (nm, _) in enumerate(DIVERSE_SPECS) if nm == "prim_reverse_cmd")
DIV_NAMES = [nm for nm, _ in DIVERSE_SPECS]

DEFAULT_A3_PILOT_DIRS = {
    "libero2": ROOT / "results/phase1_dynamics/a3_k16_libero2_1125078",
    "libero3": ROOT / "results/phase1_dynamics/a3_k16_libero3_1125079",
}
DEFAULT_STAGE2B_DIRS = {
    "libero2": ROOT / "results/stage2b_validation/libero2_slip_1121460",
    "libero3": ROOT / "results/stage2b_validation/libero3_slip_1121461",
}


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def obs_sha256(obs) -> str:
    h = hashlib.sha256()
    if isinstance(obs, dict):
        for k in sorted(obs.keys()):
            h.update(k.encode("utf-8"))
            h.update(np.ascontiguousarray(obs[k]).tobytes())
    else:
        h.update(np.ascontiguousarray(obs).tobytes())
    return h.hexdigest()


def collect_runtime_provenance(task: str, wm_path: Path) -> dict:
    tracked_code = [
        "recovery/a3_step1_audit.py",
        "recovery/a3_step_reset.py",
        "recovery/proposals.py",
        "recovery/stage2_collect.py",
        "recovery/phase1_a3_horizon.py",
        "hs_dp/env/libero_adapter.py",
        "hs_dp/eval_stage_correction.py",
    ]
    code_hashes = {rel: file_sha256(ROOT / rel) for rel in tracked_code if (ROOT / rel).exists()}
    ckpt_hashes = {"wm_det": file_sha256(wm_path)}
    if task.startswith("libero"):
        tid = int(task[-1])
        for label, rel in [
            ("vanilla_dp", f"checkpoints/baseline1_dp_libero_10_task{tid}_visual/best.pt"),
            ("visual_encoder_stage_dp", f"checkpoints/visual_stage_dp_libero_10_task{tid}/latest.pt"),
        ]:
            p = ROOT / rel
            ckpt_hashes[label] = file_sha256(p)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "host": platform.node(),
        "gpu": gpu_name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "env_flags": {
            "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
            "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM"),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        },
        "code_sha256": code_hashes,
        "checkpoint_sha256": ckpt_hashes,
    }


@torch.no_grad()
def trace_prefix_to_fork(
    task: str,
    seed: int,
    env,
    policy,
    encoder,
    det_wm,
    device: torch.device,
    trigger_mode: str = "falling_edge",
    perturbation: Optional[str] = None,
) -> dict:
    """Run one episode prefix up to trigger (or end) recording fine-grained reproducibility digests."""
    visual = encoder is not None
    default_pert, nominal, threshold = TASKS[task]
    pert_used = perturbation or default_pert
    limit = nominal + 150

    random.seed(seed)
    np.random.seed(seed)
    if visual:
        env.perturbation = pert_used
        env.env.seed(seed)
        _, raw = env.reset(init_state_idx=seed)
        obs = env.extract_visual_obs(raw)
    else:
        env.mode = pert_used
        env.env.seed_state_map.pop(seed, None)
        env.seed(seed)
        obs = env.reset()

    reset_state_hash = hashlib.sha256(ForkState(env).read_state()).hexdigest()
    reset_obs_hash = obs_sha256(obs)

    torch.manual_seed(820000 + seed)
    monitor = CausalWorldModelMonitor(det_wm, device)
    trigger = CausalTrigger(trigger_mode, threshold, max_wait=8)
    hist, states, q = deque([obs, obs], maxlen=2), deque(maxlen=2), deque()
    last_cmd: Optional[np.ndarray] = None

    replan_events: List[dict] = []
    step_scores: List[dict] = []
    fork_info: Optional[dict] = None
    ok = False
    t_end = 0

    for t in range(limit):
        t_end = t + 1
        v_feat, p_feat = features(obs, encoder, device)
        states.append((v_feat, p_feat))
        sc = float(monitor.observe(v_feat, p_feat)["wm_exo_k8"])
        step_scores.append({
            "t": t,
            "score": round(sc, 6),
            "feat_sha": array_sha256(np.concatenate([v_feat, p_feat])),
            "onset": int(env.perturbation_step),
            "ov": int(env.slip_steps_remaining),
        })

        if trigger.update(t, sc):
            snap = ForkState(env)
            fork_state_hash = hashlib.sha256(snap.read_state()).hexdigest()
            act_std = det_wm.act_std.cpu().numpy()
            dp12, div12, before, tail = sample_dp12_and_diverse12(policy, hist, q, last_cmd, act_std, seed, device)
            fork_info = {
                "before_rng_sha256": array_sha256(before.cpu().numpy()),
                "tail_rng_sha256": array_sha256(tail.cpu().numpy()),
                "context_sha256": array_sha256(np.concatenate((*states[0], *states[1])).astype(np.float32)),
                "intervention": int(t),
                "onset": int(env.perturbation_step),
                "first_alarm": trigger.first_alarm,
                "override_remaining": int(env.slip_steps_remaining),
                "queue": len(q),
                "pending_sha256": array_sha256(np.stack(list(q), axis=0)) if q else None,
                "state_sha256": fork_state_hash,
                "dp12_actions_sha256": array_sha256(np.stack(dp12, axis=0)),
                "div12_actions_sha256": array_sha256(np.stack(div12, axis=0)),
                "trigger_score": round(sc, 6),
                "near_threshold_margin": round(sc - threshold, 6),
            }
            break

        if not q:
            in_hash = obs_sha256(hist[0]) + ":" + obs_sha256(hist[1])
            chunk = sample(policy, hist, device)
            replan_events.append({
                "t": t,
                "hist_sha16": hashlib.sha256(in_hash.encode("utf-8")).hexdigest()[:16],
                "chunk_sha16": array_sha256(chunk)[:16],
                "chunk_first_l2": round(float(np.linalg.norm(chunk[0])), 6),
            })
            q.extend(chunk)
        cmd = q.popleft()
        last_cmd = cmd.copy()
        monitor.record_action(last_cmd)
        obs, done, ok = step(env, cmd, visual)
        hist.append(obs)
        if ok or done:
            break

    return {
        "task": task,
        "seed": int(seed),
        "perturbation": pert_used,
        "threshold": float(threshold),
        "scene_sha256": scene_hash(env) if visual else None,
        "reset_state_sha256": reset_state_hash,
        "reset_obs_sha256": reset_obs_hash,
        "triggered": fork_info is not None,
        "fork": fork_info,
        "t_end": int(t_end),
        "no_fork_success": bool(ok) if fork_info is None else None,
        "onset_final": int(env.perturbation_step),
        "n_replans": len(replan_events),
        "replan_events": replan_events,
        "peak_score": round(max(x["score"] for x in step_scores), 6) if step_scores else 0.0,
        "step_scores": step_scores,
    }


def locate_first_drift(run_a: dict, run_b: dict, threshold: float) -> dict:
    """Identify the exact first step and component where two traces diverge."""
    if run_a.get("scene_sha256") != run_b.get("scene_sha256"):
        return {"identical": False, "first_drift_stage": "fixture_layout", "first_drift_t": 0}
    if run_a["reset_state_sha256"] != run_b["reset_state_sha256"]:
        return {"identical": False, "first_drift_stage": "env_reset_state", "first_drift_t": 0}
    if run_a["reset_obs_sha256"] != run_b["reset_obs_sha256"]:
        return {"identical": False, "first_drift_stage": "env_reset_obs_render", "first_drift_t": 0}

    sa, sb = run_a["step_scores"], run_b["step_scores"]
    ra = {e["t"]: e for e in run_a["replan_events"]}
    rb = {e["t"]: e for e in run_b["replan_events"]}
    n_min = min(len(sa), len(sb))

    for i in range(n_min):
        t = sa[i]["t"]
        if any(sa[i].get(k) != sb[i].get(k) for k in ("t","onset","ov")):
            return {"identical": False, "first_drift_stage": "perturbation", "first_drift_t": t}
        if sa[i]["feat_sha"] != sb[i]["feat_sha"]:
            stage = "visual_encode_or_sim_step" if t > 0 else "visual_encode_t0"
            return {"identical": False, "first_drift_stage": stage, "first_drift_t": t}
        if abs(sa[i]["score"] - sb[i]["score"]) > 1e-5:
            near = abs(sa[i]["score"] - threshold) < 0.25 or abs(sb[i]["score"] - threshold) < 0.25
            return {
                "identical": False,
                "first_drift_stage": "surprise_near_threshold" if near else "wm_surprise_score",
                "first_drift_t": t,
                "score_a": sa[i]["score"],
                "score_b": sb[i]["score"],
            }
        if (t in ra) != (t in rb):
            return {"identical": False, "first_drift_stage": "replan_presence", "first_drift_t": t}
        if t in ra and t in rb:
            if ra[t]["hist_sha16"] != rb[t]["hist_sha16"]:
                return {"identical": False, "first_drift_stage": "dp_replan_input_hist", "first_drift_t": t}
            if ra[t]["chunk_sha16"] != rb[t]["chunk_sha16"]:
                return {"identical": False, "first_drift_stage": "dp_sample_output", "first_drift_t": t}

    fa, fb = run_a.get("fork"), run_b.get("fork")
    if (fa is None) != (fb is None):
        return {"identical": False, "first_drift_stage": "trigger_presence_mismatch", "first_drift_t": n_min}
    if fa is not None and fb is not None:
        for field in sorted(set(fa) | set(fb)):
            if fa.get(field) != fb.get(field):
                return {"identical": False, "first_drift_stage": f"fork_{field}", "first_drift_t": fa["intervention"]}
    if len(sa) != len(sb) or any(run_a.get(k) != run_b.get(k) for k in
            ("t_end", "onset_final", "no_fork_success", "triggered", "threshold", "perturbation")):
        return {"identical": False, "first_drift_stage": "episode_end", "first_drift_t": n_min}
    return {"identical": True, "first_drift_stage": None, "first_drift_t": None}


def compare_against_saved_record(trace: dict, saved_dir: Optional[Path], seed: int, mode: str = "slip") -> Optional[dict]:
    if saved_dir is None:
        return None
    p = saved_dir / f"{seed}_{mode}.json"
    if not p.exists():
        return {"exists": False, "path": str(p)}
    rec = json.loads(p.read_text())
    saved_int = rec.get("intervention")
    saved_sha = rec.get("state_sha256")
    saved_q = rec.get("queue")
    saved_div_sha = None
    npz_p = p.with_suffix(".npz")
    if saved_int is not None and npz_p.exists():
        with np.load(npz_p, allow_pickle=False) as z:
            if "div12_actions" in z:
                saved_div_sha = array_sha256(z["div12_actions"])

    cur_f = trace.get("fork")
    cur_int = None if cur_f is None else cur_f["intervention"]
    cur_sha = None if cur_f is None else cur_f["state_sha256"]
    cur_q = None if cur_f is None else cur_f["queue"]
    cur_div_sha = None if cur_f is None else cur_f["div12_actions_sha256"]

    inputs_match = False
    if (cur_f and saved_int is not None and rec.get("verified") and saved_div_sha
            and rec.get("task") == trace["task"] and rec.get("seed") == seed
            and rec.get("mode") == mode and rec.get("trigger_mode") == "falling_edge"
            and rec.get("perturbation") == trace["perturbation"]
            and rec.get("threshold", trace["threshold"]) == trace["threshold"]):
        with np.load(npz_p, allow_pickle=False) as z:
            inputs_match = bool(cur_sha and cur_sha == saved_sha and cur_div_sha == saved_div_sha
                and all(cur_f.get(k) == rec.get(k) for k in
                        ("intervention","queue","override_remaining","first_alarm","onset"))
                and "context" in z and array_sha256(z["context"]) == cur_f["context_sha256"]
                and "pending" in z and (not cur_q or array_sha256(z["pending"][:cur_q]) == cur_f["pending_sha256"]))
    strict_match = inputs_match and trace.get("scene_sha256") == rec.get("scene_sha256") and all(
        cur_f[k] == rec.get(k) for k in ("before_rng_sha256", "tail_rng_sha256"))
    return {
        "exists": True,
        "saved_intervention": saved_int,
        "current_intervention": cur_int,
        "intervention_delta": (cur_int - saved_int) if (cur_int is not None and saved_int is not None) else None,
        "saved_onset": rec.get("onset"),
        "current_onset": trace["onset_final"] if cur_f is None else cur_f["onset"],
        "queue_match": cur_q is not None and cur_q == saved_q,
        "state_sha_match": cur_sha is not None and cur_sha == saved_sha,
        "div12_actions_sha_match": cur_div_sha is not None and cur_div_sha == saved_div_sha,
        "fork_inputs_match": inputs_match,
        "no_fork_outcome_match": (trace["no_fork_success"] == rec.get("continued", {}).get("success")
                                  if not cur_f and saved_int is None else None),
        "strictly_pairable": bool(strict_match),
    }


def run_repro_audit(args) -> None:
    if args.repeats < 2:
        raise ValueError("At least two repeats required")
    specs = args.targets or ["libero2:25,26", "libero3:25,27,29"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)

    report = {
        "protocol": "a3_step1_repro_audit_v3",
        "reset_protocol": "fresh_scene_v1",
        "repeats": args.repeats,
        "tasks": {},
        "pairable_manifest": [],
    }

    for spec in specs:
        task, seeds_str = spec.split(":", 1)
        seeds = [int(x) for x in seeds_str.split(",") if x.strip()]
        pert, nom, threshold = TASKS[task]
        visual = task.startswith("libero")

        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        if visual:
            env, ctrl, enc, wm_path = load_visual(int(task[-1]), pert, True, True, device)
        else:
            env, ctrl, enc, wm_path = load_lowdim(task, pert, nom + 150, True, device)

        try:
            det_wm, _ = load_world_model(str(wm_path), device)
            prov = collect_runtime_provenance(task, wm_path)
            seed_rows = {}
            for seed in seeds:
                traces = []
                for _ in range(args.repeats):
                    if visual:
                        env.close()
                        env = new_visual_env(task, pert)
                    traces.append(trace_prefix_to_fork(task, seed, env, ctrl.policy, enc, det_wm, device))
                comparisons = [locate_first_drift(traces[0], t, threshold) for t in traces[1:]]
                same_env_drift = next((x for x in comparisons if not x["identical"]), comparisons[0])
                cmp_s2b = compare_against_saved_record(traces[0], DEFAULT_STAGE2B_DIRS.get(task), seed)
                cmp_a3 = compare_against_saved_record(traces[0], DEFAULT_A3_PILOT_DIRS.get(task), seed)

                seed_rows[str(seed)] = {
                    "repeat_checks": comparisons,
                    "same_env_repeat_drift": same_env_drift,
                    "vs_stage2b": cmp_s2b,
                    "vs_a3_pilot": cmp_a3,
                    "trace_run0": traces[0],
                }
                report["pairable_manifest"].append({
                    "task": task,
                    "seed": seed,
                    "same_env_deterministic": same_env_drift["identical"],
                    "pairable_with_stage2b": bool(cmp_s2b and cmp_s2b.get("strictly_pairable")),
                    "pairable_with_a3_pilot": bool(cmp_a3 and cmp_a3.get("strictly_pairable")),
                    "cur_intervention": None if traces[0]["fork"] is None else traces[0]["fork"]["intervention"],
                    "s2b_intervention": None if not cmp_s2b else cmp_s2b.get("saved_intervention"),
                    "a3_intervention": None if not cmp_a3 else cmp_a3.get("saved_intervention"),
                })
                print(
                    f"[ReproAudit] {task} seed={seed} | same_env_det={same_env_drift['identical']} "
                    f"(drift={same_env_drift['first_drift_stage']}@{same_env_drift['first_drift_t']}) "
                    f"| vs_S2B={cmp_s2b} | vs_A3={cmp_a3}",
                    flush=True,
                )
            report["tasks"][task] = {"provenance": prov, "seeds": seed_rows}
        finally:
            if visual:
                env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, report)
    print(f"[Step1-ReproAudit] Saved -> {args.out}", flush=True)


def classify_episode_bucket(fifo: int, rev: int, y_div12: Optional[np.ndarray]) -> Tuple[str, List[str]]:
    """Classify one episode into the 5 mutually exclusive decision buckets from Step 1.4."""
    if fifo == 0 and rev == 1:
        return "reverse_only_win", ["prim_reverse_cmd"]
    if fifo == 1 and rev == 0:
        return "fifo_only_win", []
    if fifo == 1 and rev == 1:
        return "both_win", []
    # Both FIFO and Reverse failed: check if any OTHER candidate in div12 succeeded
    if y_div12 is not None:
        other_winners = [DIV_NAMES[i] for i, ok in enumerate(y_div12.tolist()) if ok == 1 and i != REVERSE_IDX]
        if other_winners:
            return "both_fail_other_saves", other_winners
    return "all_pool_fail", []


def queue_bucket(q: Optional[int]) -> str:
    if q is None:
        return "no_fork"
    if q == 0:
        return "queue_empty_0"
    if q >= 8:
        return "queue_full_8"
    return "queue_partial_1_7"


def override_bucket(ov: Optional[int], is_fork: bool) -> str:
    if not is_fork:
        return "no_fork"
    return "in_override" if (ov is not None and ov > 0) else "post_override"


def run_old_error_table(args) -> None:
    """Pure offline Step 1.4 decision error audit across all 6 frozen Stage 2/2B datasets."""
    device = torch.device(args.device)
    torch.set_num_threads(1)

    # Exact 4 frozen rules for 2-way (FIFO vs Reverse) error auditing
    rules = [
        ScoreConfig(name="B0_global_knn", locality="global", alpha=0.0, beta=0.0, scale_mode="raw"),
        ScoreConfig(name="B1_local_stage_0p1", locality="stage", progress_type="stage", stage_back=0, stage_fwd=1, alpha=0.0, beta=0.0, scale_mode="raw"),
        ScoreConfig(name="B1_history_segments_time", locality="segments", progress_type="time", alpha=0.0, beta=0.0, scale_mode="raw"),
        ScoreConfig(name="B2_history_segments_time_a0.5", locality="segments", progress_type="time", alpha=0.5, beta=0.0, scale_mode="zscore"),
    ]

    bank_cache: Dict[str, Dict[str, torch.Tensor]] = {}
    out_report = {
        "protocol": "a3_step1_old_fork_error_table_v1",
        "rules": [r.name for r in rules],
        "datasets": {},
        "pooled_summary": {},
    }

    md_lines = [
        "# Step 1.4 旧分叉逐回合决策错误表（6 组冻结开发集，N=128）",
        "",
        "规则：二选一仅在 `{FIFO, prim_reverse_cmd}` 之间比较（使用 OOD WM 预测）。L2 的 seed 32、49 按原协议保留事件时刻未知标记，主成功率照常计入。",
        "",
    ]

    all_episodes: List[dict] = []
    for label in args.datasets:
        run_dir = ROOT / "results" / DEFAULT_RUNS[label]
        cfg, rows = load_stage2_records(run_dir)
        task = cfg["task"]
        pert_mode = next((m for m in cfg["modes"] if m != "clean"), cfg["modes"][0])
        seed_range = (25, 40) if label == "L4_impulse" else None
        pert_rows = [
            r for r in rows
            if r["mode"] == pert_mode and (seed_range is None or seed_range[0] <= int(r["seed"]) <= seed_range[1])
        ]

        clean_wm, _ = load_world_model(str(resolve_wm_path(task, None)), device)
        ood_wm, _ = load_world_model(str(ROOT / f"checkpoints/world_model_{task}_ood_pilot/best.pt"), device)
        if task not in bank_cache:
            bank_cache[task] = build_progress_stage_expert_bank(task, clean_wm, device)
        scorer = ProgressAwareScorer(bank_cache[task], device)

        bucket_counts = {
            "reverse_only_win": 0,
            "fifo_only_win": 0,
            "both_win": 0,
            "both_fail_other_saves": 0,
            "all_pool_fail": 0,
        }
        ep_rows: List[dict] = []

        for r in pert_rows:
            apply_event_sidecar(run_dir, r)
            ev = observed_event(r)
            is_fork = "y_div12" in r and "data" in r
            fifo_ok = int(r["baseline"])
            rev_ok = int(r["y_div12"][REVERSE_IDX]) if is_fork else fifo_ok
            y_div = r["y_div12"] if is_fork else None
            bkt, other_winners = classify_episode_bucket(fifo_ok, rev_ok, y_div)
            bucket_counts[bkt] += 1

            q_val = int(r["queue"]) if is_fork else None
            ov_val = int(r.get("override_remaining", 0)) if is_fork else None

            two_way_choices = {}
            if is_fork:
                d = r["data"]
                fifo_proxy = build_causal_fifo_proxy(d["pending"], q_val, d["dp12_actions"][0])[None, :, :]
                # True 2-way pool matching phase2_eval_scoring: index 0 = prim_reverse_cmd, index 1 = FIFO proxy
                acts_2 = np.concatenate([d["div12_actions"][REVERSE_IDX : REVERSE_IDX + 1], fifo_proxy], axis=0)
                sb2 = predict_states_and_uncertainty(ood_wm, d["context"], acts_2, k=8, device=device, reference=clean_wm)
                for rcfg in rules:
                    res2 = scorer.score_states(sb2, rcfg, pool_size=2)
                    c2 = res2["d_local"] if res2["fell_back_global"] else res2["J"]
                    margin = 0.0 if res2["fell_back_global"] else rcfg.fifo_margin * max(float(np.std(c2)), 1e-6)
                    chose_rev = bool(c2[1] - c2[0] > margin)
                    outcome = rev_ok if chose_rev else fifo_ok
                    two_way_choices[rcfg.name] = {
                        "chose": "reverse" if chose_rev else "fifo",
                        "success": int(outcome),
                        "error_on_rev_only": bool(bkt == "reverse_only_win" and not chose_rev),
                        "harm_on_fifo_only": bool(bkt == "fifo_only_win" and chose_rev),
                    }
            else:
                for rcfg in rules:
                    two_way_choices[rcfg.name] = {
                        "chose": "no_fork_fifo",
                        "success": int(fifo_ok),
                        "error_on_rev_only": False,
                        "harm_on_fifo_only": False,
                    }

            ep_entry = {
                "dataset": label,
                "task": task,
                "seed": int(r["seed"]),
                "fork": is_fork,
                "event_time_known": ev is not None,
                "onset": int(r.get("onset", -1)),
                "intervention": r.get("intervention"),
                "queue": q_val,
                "queue_stratum": queue_bucket(q_val),
                "override_remaining": ov_val,
                "override_stratum": override_bucket(ov_val, is_fork),
                "fifo_success": fifo_ok,
                "reverse_success": rev_ok,
                "bucket": bkt,
                "other_winners": other_winners,
                "two_way": two_way_choices,
            }
            ep_rows.append(ep_entry)
            all_episodes.append(ep_entry)

        # Stratified error summary per rule for this dataset
        rule_error_audit = {}
        for rcfg in rules:
            rn = rcfg.name
            rev_only_eps = [e for e in ep_rows if e["bucket"] == "reverse_only_win"]
            fifo_only_eps = [e for e in ep_rows if e["bucket"] == "fifo_only_win"]
            rule_error_audit[rn] = {
                "total_success": sum(e["two_way"][rn]["success"] for e in ep_rows),
                "n": len(ep_rows),
                "missed_reverse_only": sum(int(e["two_way"][rn]["error_on_rev_only"]) for e in rev_only_eps),
                "n_reverse_only": len(rev_only_eps),
                "harm_on_fifo_only": sum(int(e["two_way"][rn]["harm_on_fifo_only"]) for e in fifo_only_eps),
                "n_fifo_only": len(fifo_only_eps),
                "by_queue_stratum": {
                    qs: {
                        "n": sum(e["queue_stratum"] == qs for e in ep_rows),
                        "missed_rev_only": sum(int(e["two_way"][rn]["error_on_rev_only"]) for e in ep_rows if e["queue_stratum"] == qs),
                        "harm_fifo_only": sum(int(e["two_way"][rn]["harm_on_fifo_only"]) for e in ep_rows if e["queue_stratum"] == qs),
                    }
                    for qs in ("queue_empty_0", "queue_partial_1_7", "queue_full_8")
                    if any(e["queue_stratum"] == qs for e in ep_rows)
                },
                "by_override_stratum": {
                    os_k: {
                        "n": sum(e["override_stratum"] == os_k for e in ep_rows),
                        "missed_rev_only": sum(int(e["two_way"][rn]["error_on_rev_only"]) for e in ep_rows if e["override_stratum"] == os_k),
                        "harm_fifo_only": sum(int(e["two_way"][rn]["harm_on_fifo_only"]) for e in ep_rows if e["override_stratum"] == os_k),
                    }
                    for os_k in ("in_override", "post_override")
                    if any(e["override_stratum"] == os_k for e in ep_rows)
                },
            }

        out_report["datasets"][label] = {
            "n": len(ep_rows),
            "bucket_counts": bucket_counts,
            "rule_error_audit": rule_error_audit,
            "episodes": ep_rows,
        }
        md_lines.append(
            f"## {label} (N={len(ep_rows)}) | Rev独赢={bucket_counts['reverse_only_win']}, "
            f"FIFO独赢={bucket_counts['fifo_only_win']}, 同胜={bucket_counts['both_win']}, "
            f"他选可救={bucket_counts['both_fail_other_saves']}, 全败={bucket_counts['all_pool_fail']}"
        )
        md_lines.append("| Seed | Bucket | q | ov | EventKnown | B0_2way | B1_stage_2way | B1_hist_2way | B2_hist_2way | OtherWinners |")
        md_lines.append("|---:|---|---:|---:|:---:|---|---|---|---|---|")
        for e in ep_rows:
            if e["bucket"] in ("reverse_only_win", "fifo_only_win", "both_fail_other_saves") or not e["event_time_known"]:
                tw = e["two_way"]
                fmt = lambda k: f"{tw[k]['chose']}({tw[k]['success']})"
                md_lines.append(
                    f"| {e['seed']} | {e['bucket']} | {e['queue']} | {e['override_remaining']} | "
                    f"{'Y' if e['event_time_known'] else 'UNK'} | "
                    f"{fmt('B0_global_knn')} | {fmt('B1_local_stage_0p1')} | "
                    f"{fmt('B1_history_segments_time')} | {fmt('B2_history_segments_time_a0.5')} | "
                    f"{','.join(e['other_winners'][:4])} |"
                )
        md_lines.append("")

    # Pooled summary across L2+L3 and all 6 datasets
    for pname, pset in [("L2_L3", {"L2", "L3"}), ("all_6", set(args.datasets))]:
        sub = [e for e in all_episodes if e["dataset"] in pset]
        if not sub:
            continue
        out_report["pooled_summary"][pname] = {
            "n": len(sub),
            "buckets": {
                bk: sum(e["bucket"] == bk for e in sub)
                for bk in ("reverse_only_win", "fifo_only_win", "both_win", "both_fail_other_saves", "all_pool_fail")
            },
            "rules": {
                rcfg.name: {
                    "success": sum(e["two_way"][rcfg.name]["success"] for e in sub),
                    "missed_reverse_only": sum(int(e["two_way"][rcfg.name]["error_on_rev_only"]) for e in sub),
                    "harm_on_fifo_only": sum(int(e["two_way"][rcfg.name]["harm_on_fifo_only"]) for e in sub),
                }
                for rcfg in rules
            },
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, out_report)
    md_path = args.out.with_suffix(".md")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[Step1-ErrorTable] Saved -> {args.out} and {md_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="A3 Follow-Up Step 1: Repro Audit & Old-Fork Decision Error Table")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("repro_audit")
    pr.add_argument("--targets", nargs="*", default=None, help="task:s1,s2,... (default libero2:25,26 libero3:25,27,29)")
    pr.add_argument("--repeats", type=int, default=2)
    pr.add_argument("--out", type=Path, default=ROOT / "results/a3_followup/step1_repro_audit.json")
    pr.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    pe = sub.add_parser("old_error_table")
    pe.add_argument("--datasets", nargs="+", default=list(DEFAULT_RUNS.keys()))
    pe.add_argument("--out", type=Path, default=ROOT / "results/a3_followup/step1_old_fork_error_table.json")
    pe.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    args = p.parse_args()
    if args.cmd == "repro_audit":
        run_repro_audit(args)
    else:
        run_old_error_table(args)


if __name__ == "__main__":
    main()
