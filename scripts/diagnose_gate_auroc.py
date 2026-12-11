#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 Stop-Loss Gate #1 Diagnostic: Risk-Gate Signal AUROC, Nominal False-Trigger Rate,
and Expected In-Window Duty Cycle (%) on Validation Episodes (Zero Retraining).

Evaluates candidate risk signals emitted by the existing High-Level monitor at every step:
  - cliff       : max(0, peak_progress_in_stage - ema_progress)
  - entropy     : -sum(p * log(p)) / log(5)
  - reg_mass    : sum(probs_floor[stage_floor : s]) if s > stage_floor else 0
  - low_prog_reg: reg_mass * (1 - ema_progress)
  - combined    : max(cliff, reg_mass, entropy)

Reports:
  1. Step-level AUROC (nominal/pre-slip steps vs. post-slip [t_slip, t_slip + 24] steps)
  2. Episode-level AUROC (max score on Standard eps vs. max post-slip score on Slip eps)
  3. Nominal Episode FPR & Simulated W=16 Window Duty Cycle (%) at 75%, 85%, 90% post-slip episode recall
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diffusion_policy"))

SIGNALS = ["cliff", "entropy", "reg_mass", "low_prog_reg", "combined"]


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U, handles ties cleanly)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = y_score[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return round(float(u / (n_pos * n_neg)), 4)


def simulate_duty_cycle(traces: List[np.ndarray], thresh: float, window_len: int = 16) -> Tuple[float, float]:
    """Return (fraction of episodes triggered >=1 time, fraction of all steps inside W-step window)."""
    ep_hits = 0
    tot_steps = 0
    win_steps = 0
    for arr in traces:
        rem = 0
        hit = False
        for v in arr:
            if v >= thresh:
                rem = window_len
                hit = True
            if rem > 0:
                win_steps += 1
                rem -= 1
            tot_steps += 1
        ep_hits += int(hit)
    return round(ep_hits / max(1, len(traces)), 4), round(win_steps / max(1, tot_steps), 4)


def analyze_signal_pair(std_eps: List[Dict], pert_eps: List[Dict], post_win: int = 24) -> Dict:
    out = {}
    for sig in SIGNALS:
        # Step-level arrays: nominal steps + pre-slip steps = 0; [t_slip, t_slip+post_win] = 1
        y_step, s_step = [], []
        std_traces = []
        pert_traces = []
        std_ep_max = []
        pert_ep_max_post = []

        for e in std_eps:
            arr = np.asarray(e["signals"][sig], dtype=np.float64)
            std_traces.append(arr)
            std_ep_max.append(float(np.max(arr)) if len(arr) > 0 else 0.0)
            y_step.append(np.zeros(len(arr), dtype=np.int64))
            s_step.append(arr)

        for e in pert_eps:
            if not e["perturbed"] or e["perturbation_step"] < 0:
                continue
            arr = np.asarray(e["signals"][sig], dtype=np.float64)
            pert_traces.append(arr)
            ps = int(e["perturbation_step"])
            pre = arr[:ps]
            post = arr[ps : min(len(arr), ps + post_win + 1)]
            if len(pre) > 0:
                y_step.append(np.zeros(len(pre), dtype=np.int64))
                s_step.append(pre)
            if len(post) > 0:
                y_step.append(np.ones(len(post), dtype=np.int64))
                s_step.append(post)
                pert_ep_max_post.append(float(np.max(post)))

        y_all = np.concatenate(y_step) if y_step else np.array([])
        s_all = np.concatenate(s_step) if s_step else np.array([])
        step_auc = compute_auroc(y_all, s_all)

        ep_y = np.array([0] * len(std_ep_max) + [1] * len(pert_ep_max_post), dtype=np.int64)
        ep_s = np.array(std_ep_max + pert_ep_max_post, dtype=np.float64)
        ep_auc = compute_auroc(ep_y, ep_s)

        op_points = {}
        if pert_ep_max_post:
            pos_arr = np.asarray(pert_ep_max_post, dtype=np.float64)
            for target_rec in [0.75, 0.85, 0.90]:
                # Threshold achieving >= target_rec post-slip episode recall
                q = max(0.0, 1.0 - target_rec)
                thr = float(np.quantile(pos_arr, q))
                actual_rec = float(np.mean(pos_arr >= thr))
                nom_ep_fpr, nom_duty = simulate_duty_cycle(std_traces, thr, window_len=16)
                _, pert_duty = simulate_duty_cycle(pert_traces, thr, window_len=16)
                op_points[f"rec_{int(target_rec*100)}"] = {
                    "threshold": round(thr, 4),
                    "actual_post_slip_ep_recall": round(actual_rec, 4),
                    "nominal_ep_fpr": nom_ep_fpr,
                    "nominal_w16_duty_cycle": nom_duty,
                    "slip_w16_duty_cycle": pert_duty,
                }
        out[sig] = {
            "step_auroc": step_auc,
            "episode_auroc": ep_auc,
            "n_std_eps": len(std_ep_max),
            "n_pert_eps": len(pert_ep_max_post),
            "operating_points": op_points,
        }
    return out


def collect_lowdim_signals(task: str, perturbation: str, n_episodes: int = 50, seed_offset: int = 200000) -> List[Dict]:
    import robomimic.utils.file_utils as FileUtils
    from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
    from hs_dp.eval_hsdp_closed_loop import load_low_level_policy, load_high_level_net, create_env
    from hs_dp.controller.hierarchical_controller import HierarchicalController
    from hs_dp.env.perturbation_wrapper import PerturbationEnvWrapper

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_path = str(ROOT / f"data/robomimic/datasets/{task}/ph/low_dim.hdf5")
    ll_ckpt = str(ROOT / f"checkpoints/stage_dp_{task}_ph/latest.pt")
    hl_ckpt = str(ROOT / f"checkpoints/high_level_{task}_ph/full_memory_dual_head_best.pt")

    ll_policy = load_low_level_policy(ll_ckpt, ds_path, device)
    hl_net = load_high_level_net(hl_ckpt, device)
    nom = 700 if task == "tool_hang" else 400
    # Run w/o hard rollback so we measure raw risk signals cleanly without FSM rollback interference
    ctrl = HierarchicalController(
        high_level_net=hl_net, low_level_policy=ll_policy, guidance_scale=1.0,
        t_stall=int(0.45 * nom), enable_rollback=False, enable_chunk_abort=False,
        enable_robomimic_drop_heuristic=False, two_subgoal_task=(task == "tool_hang"),
    )

    obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    env_meta = FileUtils.get_env_metadata_from_dataset(ds_path)
    base_env = create_env(env_meta=env_meta, obs_keys=obs_keys, enable_render=False)
    lowdim_env = RobomimicLowdimWrapper(env=base_env, obs_keys=obs_keys)
    obj_z_idx = 16 if task == "tool_hang" else 2
    env = PerturbationEnvWrapper(lowdim_env, mode=perturbation, obj_z_index=obj_z_idx)
    max_steps = nom + (150 if perturbation != "none" else 0)
    if hasattr(base_env, "horizon"):
        base_env.horizon = max(int(base_env.horizon), max_steps)

    eps_out = []
    for ep in range(n_episodes):
        env.seed(seed_offset + ep)
        obs = env.reset()
        ctrl.reset()
        sigs = {k: [] for k in SIGNALS}
        ep_ok = False
        for t in range(max_steps):
            act, _ = ctrl.step(obs, t)
            obs_seq = np.stack(list(ctrl.obs_history), axis=0)
            p_act, _, p_flr = ctrl._query_high_level(obs_seq)
            s = ctrl.current_stage
            cliff = max(0.0, float(ctrl.peak_progress_in_stage - ctrl.ema_progress))
            ent = float(-np.sum(p_act * np.log(np.clip(p_act, 1e-8, 1.0))) / math.log(5.0))
            reg = float(np.sum(p_flr[ctrl.stage_floor : s])) if s > ctrl.stage_floor else 0.0
            lpr = reg * max(0.0, 1.0 - float(ctrl.ema_progress))
            comb = max(cliff, reg, ent)
            sigs["cliff"].append(round(cliff, 4))
            sigs["entropy"].append(round(ent, 4))
            sigs["reg_mass"].append(round(reg, 4))
            sigs["low_prog_reg"].append(round(lpr, 4))
            sigs["combined"].append(round(comb, 4))

            obs, rew, done, _ = env.step(act)
            if rew >= 1.0 or done:
                ep_ok = bool(rew >= 1.0)
                break
        eps_out.append({
            "seed": seed_offset + ep,
            "success": ep_ok,
            "perturbed": bool(env.perturbed_this_ep),
            "perturbation_step": int(env.perturbation_step),
            "signals": sigs,
        })
    return eps_out


def collect_libero_signals(task_id: int, perturbation: str, n_episodes: int = 25, init_offset: int = 0) -> List[Dict]:
    from hs_dp.env.libero_adapter import LiberoHSDPWrapper
    from hs_dp.eval_libero_closed_loop import load_visual_models
    from hs_dp.controller.hierarchical_controller import VisualHierarchicalController

    wrapper = LiberoHSDPWrapper(
        suite_name="libero_10", task_id=task_id, camera_size=128,
        use_camera_obs=True, perturbation=perturbation, perturb_duration=8, seed=0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hl_ckpt = str(ROOT / f"checkpoints/visual_high_level_libero_10_task{task_id}/visual_full_memory_dual_head_best.pt")
    ll_ckpt = str(ROOT / f"checkpoints/visual_stage_dp_libero_10_task{task_id}/latest.pt")
    hl_net, policy = load_visual_models(hl_ckpt, ll_ckpt, "ablation3_no_rollback", device)

    ctrl = VisualHierarchicalController(
        high_level_net=hl_net, low_level_policy=policy, guidance_scale=1.0,
        t_stall=234, enable_rollback=False, enable_chunk_abort=False,
        two_subgoal_task=True, enable_grip_lost_heuristic=False,
    )
    max_steps = 520 + (150 if perturbation != "none" else 0)
    eps_out = []
    for ep in range(n_episodes):
        _, obs_dict = wrapper.reset(init_state_idx=init_offset + ep)
        ctrl.reset()
        sigs = {k: [] for k in SIGNALS}
        ep_ok = False
        p_step = -1
        for t in range(max_steps):
            vis_obs = wrapper.extract_visual_obs(obs_dict)
            act, _ = ctrl.step(vis_obs, t_step=t)
            ag_s = np.stack(list(ctrl.ag_history), axis=0)
            ey_s = np.stack(list(ctrl.ey_history), axis=0)
            pr_s = np.stack(list(ctrl.proprio_history), axis=0)
            p_act, _, p_flr = ctrl._query_high_level(ag_s, ey_s, pr_s)
            s = ctrl.current_stage
            cliff = max(0.0, float(ctrl.peak_progress_in_stage - ctrl.ema_progress))
            ent = float(-np.sum(p_act * np.log(np.clip(p_act, 1e-8, 1.0))) / math.log(5.0))
            reg = float(np.sum(p_flr[ctrl.stage_floor : s])) if s > ctrl.stage_floor else 0.0
            lpr = reg * max(0.0, 1.0 - float(ctrl.ema_progress))
            comb = max(cliff, reg, ent)
            sigs["cliff"].append(round(cliff, 4))
            sigs["entropy"].append(round(ent, 4))
            sigs["reg_mass"].append(round(reg, 4))
            sigs["low_prog_reg"].append(round(lpr, 4))
            sigs["combined"].append(round(comb, 4))

            if wrapper.perturb_triggered and p_step < 0:
                p_step = t
            _, _, done, einfo = wrapper.step(act)
            obs_dict = einfo["obs_dict"]
            if einfo["success"]:
                ep_ok = True
                break
            if done:
                break
        eps_out.append({
            "init_state_idx": init_offset + ep,
            "success": ep_ok,
            "perturbed": bool(wrapper.perturb_triggered),
            "perturbation_step": int(p_step),
            "signals": sigs,
        })
    wrapper.close()
    return eps_out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--sub_libero":
        tid = int(sys.argv[2])
        pert = sys.argv[3]
        neps = int(sys.argv[4])
        out_f = Path(sys.argv[5])
        eps = collect_libero_signals(tid, pert, n_episodes=neps, init_offset=0)
        out_f.write_text(json.dumps(eps), encoding="utf-8")
        return

    out_dir = ROOT / "results/reviewer_audit/gate_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    # 1. Low-dim Robomimic on strictly held-out validation seeds 200000..200049 (N=50)
    for task, perts in [("tool_hang", ["slip", "late_slip"]), ("square", ["slip"])]:
        print(f"[Gate AUROC] Collecting {task}_ph validation none (N=50, seeds 200000..200049)...", flush=True)
        std_eps = collect_lowdim_signals(task, "none", n_episodes=50, seed_offset=200000)
        for pert in perts:
            print(f"[Gate AUROC] Collecting {task}_ph validation {pert} (N=50, seeds 200000..200049)...", flush=True)
            pert_eps = collect_lowdim_signals(task, pert, n_episodes=50, seed_offset=200000)
            key = f"{task}_ph_{pert}"
            summary[key] = analyze_signal_pair(std_eps, pert_eps, post_win=24)
            print(f"  => {key} AUROCs:", {k: (v["step_auroc"], v["episode_auroc"]) for k, v in summary[key].items()}, flush=True)

    # 2. Visual LIBERO Tasks 2 & 8 (each in isolated EGL subprocess, N=25)
    for tid in [2, 8]:
        f_std = out_dir / f"_tmp_lib_t{tid}_none.json"
        f_slp = out_dir / f"_tmp_lib_t{tid}_slip.json"
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--sub_libero", str(tid), "none", "25", str(f_std)], check=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--sub_libero", str(tid), "slip", "25", str(f_slp)], check=True)
        std_eps = json.loads(f_std.read_text(encoding="utf-8"))
        slp_eps = json.loads(f_slp.read_text(encoding="utf-8"))
        key = f"libero_t{tid}_slip"
        summary[key] = analyze_signal_pair(std_eps, slp_eps, post_win=24)
        print(f"  => {key} AUROCs:", {k: (v["step_auroc"], v["episode_auroc"]) for k, v in summary[key].items()}, flush=True)
        f_std.unlink(missing_ok=True)
        f_slp.unlink(missing_ok=True)

    out_json = out_dir / "gate_auroc_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== Saved Step-1 Gate AUROC Diagnostic -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
