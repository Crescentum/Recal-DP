#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Option B Stop-Loss Gate #1 Diagnostic: Action-Conditioned Forward World Model
Validation AUROC, Nominal FPR, and Window Duty Cycle (Zero Test-Set Leakage).

Evaluates all 10 causal world-model surprise signals:
  - wm_exo_k1, wm_exo_k4, wm_exo_k8, wm_exo_k8_ma2 (strictly exteroceptive / ZERO proprio target!)
  - wm_wrist_k4, wm_wrist_k8, wm_wrist_k8_ma2       (LIBERO wrist-camera keypoints only!)
  - wm_full_k4, wm_full_k8, wm_full_k4_ma2          (joint exteroceptive + proprioceptive)

Dual-Window Honesty Audit:
  1. `win_full_post24`    : [t_slip, t_slip + 24]      (apple-to-apple vs gate_auroc_summary.json)
  2. `win_after_override` : [t_slip + 9, t_slip + 28]  (strictly AFTER 8-step wrapper override ends!)
Plus non-override `impulse` on Robomimic (`tool_hang_ph`, `square_ph`) and `eef_impulse` on LIBERO Task 8.
"""
from __future__ import annotations

import argparse
import json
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

from hs_dp.models.forward_world_model import (
    CausalWorldModelMonitor,
    WM_SIGNAL_NAMES,
    load_world_model,
)


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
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
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    u = float(np.sum(ranks[y_true == 1])) - n_pos * (n_pos + 1) / 2.0
    return round(float(u / (n_pos * n_neg)), 4)


def simulate_duty_cycle(traces: List[np.ndarray], thresh: float, window_len: int = 16) -> Tuple[float, float]:
    ep_hits, tot_steps, win_steps = 0, 0, 0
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


def analyze_window(
    std_eps: List[Dict],
    pert_eps: List[Dict],
    start_offset: int,
    end_offset: int,
) -> Dict:
    out = {}
    for sig in WM_SIGNAL_NAMES:
        y_step, s_step = [], []
        std_traces, pert_traces = [], []
        std_ep_max, pert_ep_max_post = [], []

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
            lo = min(len(arr), ps + start_offset)
            hi = min(len(arr), ps + end_offset + 1)
            post = arr[lo:hi]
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
            for target_rec in [0.75, 0.80, 0.85]:
                thr = float(np.quantile(pos_arr, max(0.0, 1.0 - target_rec)))
                actual_rec = float(np.mean(pos_arr >= thr))
                nom_fpr16, nom_duty16 = simulate_duty_cycle(std_traces, thr, window_len=16)
                _, slip_duty16 = simulate_duty_cycle(pert_traces, thr, window_len=16)
                _, nom_duty24 = simulate_duty_cycle(std_traces, thr, window_len=24)
                _, slip_duty24 = simulate_duty_cycle(pert_traces, thr, window_len=24)
                op_points[f"rec_{int(target_rec*100)}"] = {
                    "threshold": round(thr, 4),
                    "actual_post_slip_ep_recall": round(actual_rec, 4),
                    "nominal_ep_fpr": nom_fpr16,
                    "nominal_w16_duty_cycle": nom_duty16,
                    "slip_w16_duty_cycle": slip_duty16,
                    "nominal_w24_duty_cycle": nom_duty24,
                    "slip_w24_duty_cycle": slip_duty24,
                }

        out[sig] = {
            "step_auroc": step_auc,
            "episode_auroc": ep_auc,
            "n_std_eps": len(std_ep_max),
            "n_pert_eps": len(pert_ep_max_post),
            "operating_points": op_points,
        }
    return out


def analyze_dual_windows(std_eps: List[Dict], pert_eps: List[Dict]) -> Dict:
    return {
        "win_full_post24": analyze_window(std_eps, pert_eps, start_offset=0, end_offset=24),
        "win_after_override": analyze_window(std_eps, pert_eps, start_offset=9, end_offset=28),
    }


def collect_lowdim_wm(task: str, perturbation: str, n_episodes: int = 50, seed_offset: int = 200000) -> List[Dict]:
    import robomimic.utils.file_utils as FileUtils
    from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
    from hs_dp.eval_hsdp_closed_loop import load_low_level_policy, load_high_level_net, create_env
    from hs_dp.controller.hierarchical_controller import HierarchicalController
    from hs_dp.env.perturbation_wrapper import PerturbationEnvWrapper

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_path = str(ROOT / f"data/robomimic/datasets/{task}/ph/low_dim.hdf5")
    ll_ckpt = str(ROOT / f"checkpoints/stage_dp_{task}_ph/latest.pt")
    hl_ckpt = str(ROOT / f"checkpoints/high_level_{task}_ph/full_memory_dual_head_best.pt")
    wm_ckpt = str(ROOT / f"checkpoints/world_model_{task}_ph_seed42/best.pt")

    ll_policy = load_low_level_policy(ll_ckpt, ds_path, device)
    hl_net = load_high_level_net(hl_ckpt, device)
    wm_model, _ = load_world_model(wm_ckpt, device)
    wm_mon = CausalWorldModelMonitor(wm_model, device)

    nom = 700 if task == "tool_hang" else 400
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
        wm_mon.reset()
        sigs = {k: [] for k in WM_SIGNAL_NAMES}
        ep_ok = False
        for t in range(max_steps):
            sc = wm_mon.observe(obs[:-9], obs[-9:])
            for k in WM_SIGNAL_NAMES:
                sigs[k].append(round(sc[k], 4))
            act, _ = ctrl.step(obs, t)
            wm_mon.record_action(act)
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


def collect_libero_wm_worker(task_id: int, perturbation: str, n_episodes: int, init_offset: int, out_json: str) -> None:
    """Isolated worker process so LiberoHSDPWrapper EGL context initializes BEFORE CUDA."""
    from hs_dp.env.libero_adapter import LiberoHSDPWrapper
    from hs_dp.eval_libero_closed_loop import load_visual_models
    from hs_dp.controller.hierarchical_controller import VisualHierarchicalController
    from hs_dp.train_world_model import extract_visual_keypoints_batch

    wrapper = LiberoHSDPWrapper(
        suite_name="libero_10", task_id=task_id, camera_size=128,
        use_camera_obs=True, perturbation=perturbation, perturb_duration=8, seed=0,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hl_ckpt = str(ROOT / f"checkpoints/visual_high_level_libero_10_task{task_id}/visual_full_memory_dual_head_best.pt")
    ll_ckpt = str(ROOT / f"checkpoints/visual_stage_dp_libero_10_task{task_id}/latest.pt")
    wm_ckpt = str(ROOT / f"checkpoints/world_model_libero_10_task{task_id}_stage_dp_seed42/best.pt")

    hl_net, policy = load_visual_models(hl_ckpt, ll_ckpt, "ablation3_no_rollback", device)
    policy.obs_encoder.eval()
    wm_model, _ = load_world_model(wm_ckpt, device)
    wm_mon = CausalWorldModelMonitor(wm_model, device)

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
        wm_mon.reset()
        sigs = {k: [] for k in WM_SIGNAL_NAMES}
        ep_ok = False
        for t in range(max_steps):
            vis_obs = wrapper.extract_visual_obs(obs_dict)
            ag_t = torch.from_numpy(vis_obs["agentview_rgb"]).unsqueeze(0).to(device)
            ey_t = torch.from_numpy(vis_obs["eye_in_hand_rgb"]).unsqueeze(0).to(device)
            with torch.no_grad():
                v_kp = extract_visual_keypoints_batch(policy.obs_encoder, ag_t, ey_t).squeeze(0).cpu().numpy()
            sc = wm_mon.observe(v_kp, vis_obs["proprio"])
            for k in WM_SIGNAL_NAMES:
                sigs[k].append(round(sc[k], 4))
            act, _ = ctrl.step(vis_obs, t_step=t)
            wm_mon.record_action(act)
            _, _, done, einfo = wrapper.step(act)
            obs_dict = einfo["obs_dict"]
            if einfo["success"]:
                ep_ok = True
                break
            if done:
                break
        eps_out.append({
            "seed": init_offset + ep,
            "success": ep_ok,
            "perturbed": bool(wrapper.perturb_triggered),
            "perturbation_step": int(wrapper.perturbation_step),
            "signals": sigs,
        })
    wrapper.close()
    Path(out_json).write_text(json.dumps(eps_out), encoding="utf-8")


def run_libero_in_subprocess(task_id: int, perturbation: str, n_episodes: int, tmp_dir: Path) -> List[Dict]:
    out_json = tmp_dir / f"tmp_wm_libero_t{task_id}_{perturbation}.json"
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--worker_libero",
        "--task_id", str(task_id),
        "--perturbation", perturbation,
        "--n_episodes", str(n_episodes),
        "--out_json", str(out_json),
    ]
    subprocess.run(cmd, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker_libero", action="store_true")
    p.add_argument("--only", choices=["all", "robomimic", "libero"], default="all")
    p.add_argument("--task_id", type=int, default=2)
    p.add_argument("--perturbation", default="none")
    p.add_argument("--n_episodes", type=int, default=25)
    p.add_argument("--out_json", default="")
    args = p.parse_args()

    if args.worker_libero:
        collect_libero_wm_worker(args.task_id, args.perturbation, args.n_episodes, 0, args.out_json)
        return

    out_dir = ROOT / "results" / "reviewer_audit" / "wm_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = "wm_auroc_summary.json" if args.only == "all" else f"wm_auroc_{args.only}.json"
    out_path = out_dir / out_name
    summary: Dict[str, Dict] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    def save_and_print(reg: str, wins: Dict):
        summary[reg] = wins
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"--- {reg} (saved incrementally) ---", flush=True)
        for wname in ["win_full_post24", "win_after_override"]:
            best_exo = max(
                [(s, wins[wname][s]["episode_auroc"], wins[wname][s]["operating_points"].get("rec_75", {}).get("nominal_w16_duty_cycle", 1.0))
                 for s in ["wm_exo_k1", "wm_exo_k4", "wm_exo_k8", "wm_exo_k8_ma2", "wm_wrist_k4", "wm_wrist_k8", "wm_wrist_k8_ma2"]],
                key=lambda x: x[1],
            )
            best_full = max(
                [(s, wins[wname][s]["episode_auroc"], wins[wname][s]["operating_points"].get("rec_75", {}).get("nominal_w16_duty_cycle", 1.0))
                 for s in ["wm_full_k4", "wm_full_k8", "wm_full_k4_ma2"]],
                key=lambda x: x[1],
            )
            print(f"  [{wname:18s}] Best Exo: {best_exo[0]:16s} epAUC={best_exo[1]:.4f} nomDuty16@75={best_exo[2]:.4f} | Best Full: {best_full[0]:15s} epAUC={best_full[1]:.4f} nomDuty16@75={best_full[2]:.4f}", flush=True)

    # 1. Robomimic Validation (seeds 200000-200049, N=50)
    if args.only in ("all", "robomimic"):
        print("=== [1/2] Robomimic Low-Dim World Model Validation AUROC ===", flush=True)
        th_std = collect_lowdim_wm("tool_hang", "none", n_episodes=50, seed_offset=200000)
        for pert in ["slip", "late_slip", "impulse"]:
            th_p = collect_lowdim_wm("tool_hang", pert, n_episodes=50, seed_offset=200000)
            save_and_print(f"tool_hang_ph_{pert}", analyze_dual_windows(th_std, th_p))

        sq_std = collect_lowdim_wm("square", "none", n_episodes=50, seed_offset=200000)
        for pert in ["slip", "impulse"]:
            sq_p = collect_lowdim_wm("square", pert, n_episodes=50, seed_offset=200000)
            save_and_print(f"square_ph_{pert}", analyze_dual_windows(sq_std, sq_p))

    # 2. LIBERO-10 Visual Validation (N=25, isolated subprocess per run)
    if args.only in ("all", "libero"):
        print("=== [2/2] LIBERO-10 Visual World Model Validation AUROC ===", flush=True)
        for tid in [2, 3, 4, 8]:
            lib_std = run_libero_in_subprocess(tid, "none", 25, out_dir)
            lib_slip = run_libero_in_subprocess(tid, "slip", 25, out_dir)
            save_and_print(f"libero_t{tid}_slip", analyze_dual_windows(lib_std, lib_slip))
            if tid == 8:
                lib_imp = run_libero_in_subprocess(tid, "eef_impulse", 25, out_dir)
                save_and_print(f"libero_t{tid}_eef_impulse", analyze_dual_windows(lib_std, lib_imp))

        for tmpf in out_dir.glob("tmp_wm_libero_*.json"):
            tmpf.unlink(missing_ok=True)

    print(f"\nSaved World-Model Stop-Loss Gate #1 report -> {out_path}\n", flush=True)


if __name__ == "__main__":
    main()
