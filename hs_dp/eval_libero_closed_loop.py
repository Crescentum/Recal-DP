#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified Batch Closed-Loop Evaluator for LIBERO-Long (Low-Dim & Multi-View Visual HS-DP).

Supports:
  - Modalities : 'lowdim' | 'visual' (agentview + eye_in_hand RGB + proprio)
  - Variants   : 'full_hsdp' | 'ablation1_single_frame' | 'ablation2_no_cfsg' |
                 'ablation3_no_rollback' | 'vanilla_uncond'
  - Perturb    : 'none' | 'slip' | 'eef_impulse'
  - Metrics    : Overall Success Rate, Per-BDDL-Subgoal Completion Rate,
                 Per-Stage Cumulative Reach Rate, Perturbation Recovery Rate,
                 Average Completion Steps, Rollback / Retry Counts, and
                 Dual-Y-Axis Rollback Diagnosis Plots (+ optional MP4 videos).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from hs_dp.controller.hierarchical_controller import (
    HierarchicalController,
    VisualHierarchicalController,
)
from hs_dp.env.libero_adapter import (
    LiberoHSDPWrapper,
    LiberoMultimodalDataset,
    LiberoStageLowdimDataset,
    get_libero_task_info,
)
from hs_dp.models.high_level_stage_progress_net import HighLevelStageProgressNet
from hs_dp.models.high_level_visual_net import VisualHighLevelStageProgressNet
from hs_dp.models.stage_conditioned_unet1d import StageConditionedUnet1D
from hs_dp.models.visual_encoder import MultiViewVisualObsEncoder
from hs_dp.plot_rollback_diagnosis import plot_episode_trace
from hs_dp.policy.stage_dp_lowdim_policy import StageDiffusionUnetLowdimPolicy
from hs_dp.policy.stage_dp_visual_policy import StageDiffusionUnetVisualPolicy


class _NullHighLevelNet:
    """Dummy predictor used for 'vanilla_uncond' (always emits null stage without rollback)."""

    def __init__(self, num_stages: int = 5):
        self.num_stages = num_stages

    def predict(self, *args, **kwargs):
        probs = np.zeros(self.num_stages, dtype=np.float32)
        probs[0] = 1.0
        return probs, 0.0


def load_lowdim_models(
    hl_ckpt: Optional[str],
    ll_ckpt: str,
    hdf5_path: str,
    variant: str,
    device: torch.device,
):
    ll_data = torch.load(ll_ckpt, map_location=device, weights_only=False)
    ll_args = ll_data.get("args", {})
    obs_dim = int(ll_data.get("obs_dim", 0))
    if obs_dim <= 0:
        tmp_ds = LiberoStageLowdimDataset(hdf5_path, split="train")
        obs_dim = tmp_ds.obs_dim

    unet = StageConditionedUnet1D(
        input_dim=7,
        obs_cond_dim=obs_dim * 2,
        num_stages=5,
        stage_emb_dim=64,
        diffusion_step_embed_dim=256,
        down_dims=(256, 512, 1024),
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=True,
    )
    sched = DDIMScheduler(
        num_train_timesteps=100,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        set_alpha_to_one=True,
        steps_offset=0,
        prediction_type="epsilon",
    )
    policy = StageDiffusionUnetLowdimPolicy(
        model=unet,
        noise_scheduler=sched,
        horizon=16,
        obs_dim=obs_dim,
        action_dim=7,
        n_action_steps=8,
        n_obs_steps=2,
        num_inference_steps=16,
        stage_drop_prob=float(ll_args.get("stage_drop_prob", 0.1)),
        guidance_scale=float(ll_args.get("guidance_scale", 1.5)),
    )
    state_dict = ll_data.get("ema_policy_state_dict", ll_data["policy_state_dict"])
    policy.load_state_dict(state_dict, strict=True)
    policy.to(device).eval()

    if variant == "vanilla_uncond":
        hl_net = _NullHighLevelNet(num_stages=5)
    else:
        if not hl_ckpt:
            raise ValueError(f"Variant '{variant}' requires --high_level_ckpt.")
        hl_data = torch.load(hl_ckpt, map_location=device, weights_only=False)
        use_mem = bool(hl_data.get("use_memory", variant != "ablation1_single_frame"))
        hl_obs_dim = int(hl_data.get("obs_dim", obs_dim))
        hl_net = HighLevelStageProgressNet(
            obs_dim=hl_obs_dim, num_stages=5, hidden_dim=128, num_layers=2, use_memory=use_mem
        )
        hl_net.load_state_dict(hl_data["model_state_dict"], strict=True)
        hl_net.to(device).eval()

    return hl_net, policy


def load_visual_models(
    hl_ckpt: Optional[str],
    ll_ckpt: str,
    variant: str,
    device: torch.device,
):
    ll_data = torch.load(ll_ckpt, map_location=device, weights_only=False)
    ll_args = ll_data.get("args", {})
    obs_feat_dim = int(ll_args.get("obs_feat_dim", 256))
    num_kp = int(ll_args.get("num_kp", 32))
    share_rgb = bool(ll_args.get("share_rgb_backbone", False))

    obs_enc = MultiViewVisualObsEncoder(
        camera_names=("agentview_rgb", "eye_in_hand_rgb"),
        proprio_dim=8,
        num_kp=num_kp,
        out_dim=obs_feat_dim,
        share_rgb_backbone=share_rgb,
        pretrained=False,
        use_group_norm=True,
        crop_size=(116, 116),
    )
    unet = StageConditionedUnet1D(
        input_dim=7,
        obs_cond_dim=obs_feat_dim * 2,
        num_stages=5,
        stage_emb_dim=64,
        diffusion_step_embed_dim=256,
        down_dims=(256, 512, 1024),
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=True,
    )
    sched = DDIMScheduler(
        num_train_timesteps=100,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        set_alpha_to_one=True,
        steps_offset=0,
        prediction_type="epsilon",
    )
    policy = StageDiffusionUnetVisualPolicy(
        obs_encoder=obs_enc,
        model=unet,
        noise_scheduler=sched,
        horizon=16,
        action_dim=7,
        n_action_steps=8,
        n_obs_steps=2,
        num_inference_steps=16,
        stage_drop_prob=float(ll_args.get("stage_drop_prob", 0.1)),
        guidance_scale=float(ll_args.get("guidance_scale", 1.5)),
    )
    state_dict = ll_data.get("ema_policy_state_dict", ll_data["policy_state_dict"])
    policy.load_state_dict(state_dict, strict=True)
    policy.to(device).eval()

    if variant == "vanilla_uncond":
        hl_net = _NullHighLevelNet(num_stages=5)
    else:
        if not hl_ckpt:
            raise ValueError(f"Variant '{variant}' requires --high_level_ckpt.")
        hl_data = torch.load(hl_ckpt, map_location=device, weights_only=False)
        hl_args = hl_data.get("args", {})
        use_mem = bool(hl_data.get("use_memory", variant != "ablation1_single_frame"))
        crop_size = tuple(hl_data.get("crop_size", (116, 116)))
        hl_net = VisualHighLevelStageProgressNet(
            proprio_dim=int(hl_data.get("proprio_dim", 8)),
            num_stages=5,
            obs_feat_dim=int(hl_args.get("obs_feat_dim", 256)),
            num_kp=int(hl_args.get("num_kp", 32)),
            hidden_dim=128,
            num_layers=2,
            use_memory=use_mem,
            pretrained_vision=False,
            share_rgb_backbone=bool(hl_args.get("share_rgb_backbone", False)),
            crop_size=crop_size,
        )
        hl_net.load_state_dict(hl_data["model_state_dict"], strict=True)
        hl_net.to(device).eval()

    return hl_net, policy


def run_evaluation(args) -> Dict:
    device = torch.device(args.device)
    tinfo = get_libero_task_info(args.suite, args.task_id)

    if args.modality == "lowdim":
        hl_net, policy = load_lowdim_models(
            args.high_level_ckpt, args.low_level_ckpt, tinfo["hdf5_path"], args.variant, device
        )
    else:
        hl_net, policy = load_visual_models(
            args.high_level_ckpt, args.low_level_ckpt, args.variant, device
        )

    return evaluate_loaded_models(hl_net=hl_net, policy=policy, args=args, tinfo=tinfo)


def evaluate_loaded_models(hl_net, policy, args, tinfo: Optional[Dict] = None) -> Dict:
    """Core evaluation loop (also callable directly from unit/integration tests)."""
    if tinfo is None:
        tinfo = get_libero_task_info(args.suite, args.task_id)

    enable_rollback = args.variant not in ("ablation3_no_rollback", "vanilla_uncond")
    enable_chunk_abort = args.variant not in ("ablation3_no_rollback", "vanilla_uncond")
    guidance_scale = 1.0 if args.variant in ("ablation2_no_cfsg", "vanilla_uncond") else float(args.guidance_scale)
    need_camera = (args.modality == "visual") or (args.save_video_episodes > 0)

    wrapper = LiberoHSDPWrapper(
        suite_name=args.suite,
        task_id=args.task_id,
        camera_size=128,
        use_camera_obs=need_camera,
        perturbation=args.perturbation,
        perturb_step=args.perturb_step,
        perturb_duration=args.perturb_duration,
        seed=args.seed,
    )

    if args.modality == "lowdim":
        ctrl = HierarchicalController(
            high_level_net=hl_net,
            low_level_policy=policy,
            num_stages=5,
            history_len=10,
            obs_steps=2,
            action_horizon=8,
            guidance_scale=guidance_scale,
            tau_done=args.tau_done,
            delta_drop=args.delta_drop,
            t_stall=args.t_stall,
            enable_rollback=enable_rollback,
            enable_chunk_abort=enable_chunk_abort,
            enable_robomimic_drop_heuristic=False,
        )
    else:
        ctrl = VisualHierarchicalController(
            high_level_net=hl_net,
            low_level_policy=policy,
            num_stages=5,
            history_len=10,
            obs_steps=2,
            action_horizon=8,
            guidance_scale=guidance_scale,
            tau_done=args.tau_done,
            delta_drop=args.delta_drop,
            t_stall=args.t_stall,
            enable_rollback=enable_rollback,
            enable_chunk_abort=enable_chunk_abort,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ep_records: List[Dict] = []
    diag_trace_saved = False
    first_trace = None
    subgoal_hits_list = []

    for ep in range(args.num_episodes):
        low_obs, obs_dict = wrapper.reset(init_state_idx=ep)
        ctrl.reset()
        if args.variant == "vanilla_uncond":
            ctrl.current_stage = policy.null_stage_id

        frames_video = []
        ep_success = False
        max_subgoals = None
        steps_taken = 0

        for t in range(args.max_steps):
            if args.variant == "vanilla_uncond":
                ctrl.current_stage = policy.null_stage_id
            if args.modality == "lowdim":
                act, cinfo = ctrl.step(low_obs, t_step=t)
            else:
                vis_obs = wrapper.extract_visual_obs(obs_dict)
                act, cinfo = ctrl.step(vis_obs, t_step=t)

            low_obs, rew, done, einfo = wrapper.step(act)
            obs_dict = einfo["obs_dict"]
            steps_taken = t + 1

            sg = einfo["bddl_subgoals"].astype(np.int32)
            max_subgoals = sg if max_subgoals is None else np.maximum(max_subgoals, sg)

            if args.save_video_episodes > ep and "agentview_image" in obs_dict:
                frames_video.append(obs_dict["agentview_image"].copy())

            if einfo["success"]:
                ep_success = True
                break
            if done:
                break

        if max_subgoals is None:
            max_subgoals = np.zeros(1, dtype=np.int32)
        subgoal_hits_list.append(max_subgoals)

        rollbacks = sum(1 for r in ctrl.episode_log if str(r.get("event", "")).startswith("rollback"))
        ep_rec = {
            "episode": ep,
            "success": ep_success,
            "steps": steps_taken,
            "max_stage_reached": int(min(4, ctrl.max_stage_reached)),
            "retries": int(ctrl.retry_count),
            "rollbacks": int(rollbacks),
            "perturbed": bool(wrapper.perturb_triggered),
            "subgoals_reached": max_subgoals.tolist(),
        }
        ep_records.append(ep_rec)

        if first_trace is None:
            first_trace = list(ctrl.episode_log)
        if rollbacks > 0 and not diag_trace_saved:
            plot_episode_trace(
                ctrl.episode_log,
                str(out_dir / f"rollback_diagnosis_ep{ep:02d}.png"),
                title=f"LIBERO Task {args.task_id} ({args.modality}/{args.variant}) Ep {ep}",
            )
            diag_trace_saved = True

        if frames_video:
            import imageio
            vid_path = out_dir / f"rollout_ep{ep:02d}_{'ok' if ep_success else 'fail'}.mp4"
            imageio.mimsave(str(vid_path), frames_video, fps=20)

        print(
            f"  [Ep {ep+1:02d}/{args.num_episodes}] success={int(ep_success)} | steps={steps_taken:3d} | "
            f"max_stage={ep_rec['max_stage_reached']} | rollbacks={rollbacks} | subgoals={ep_rec['subgoals_reached']}",
            flush=True,
        )

    wrapper.close()

    if not diag_trace_saved and first_trace:
        plot_episode_trace(
            first_trace,
            str(out_dir / "rollback_diagnosis_ep00.png"),
            title=f"LIBERO Task {args.task_id} ({args.modality}/{args.variant}) Ep 0",
        )

    n = max(1, len(ep_records))
    success_rate = sum(r["success"] for r in ep_records) / n
    succ_steps = [r["steps"] for r in ep_records if r["success"]]
    pert_eps = [r for r in ep_records if r["perturbed"]]
    pert_rec_rate = (
        sum(r["success"] for r in pert_eps) / len(pert_eps) if pert_eps else None
    )
    stage_reach = {
        f"stage_{s}": round(sum(r["max_stage_reached"] >= s for r in ep_records) / n, 4)
        for s in range(5)
    }
    subgoal_rates = np.mean(np.stack(subgoal_hits_list, axis=0), axis=0).round(4).tolist()

    summary = {
        "suite": args.suite,
        "task_id": args.task_id,
        "task_name": tinfo["task_name"],
        "language": tinfo["language"],
        "modality": args.modality,
        "variant": args.variant,
        "perturbation": args.perturbation,
        "guidance_scale": guidance_scale,
        "num_episodes": len(ep_records),
        "success_rate": round(success_rate, 4),
        "perturbation_recovery_rate": round(pert_rec_rate, 4) if pert_rec_rate is not None else None,
        "bddl_subgoal_completion_rates": subgoal_rates,
        "stage_cumulative_reach_rates": stage_reach,
        "avg_steps_success": round(float(np.mean(succ_steps)), 2) if succ_steps else None,
        "avg_rollbacks_per_ep": round(float(np.mean([r["rollbacks"] for r in ep_records])), 3),
        "episodes": ep_records,
    }
    out_json = out_dir / f"eval_{args.suite}_task{args.task_id}_{args.modality}_{args.variant}_{args.perturbation}_w{guidance_scale}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if abs(guidance_scale - 1.25) < 1e-6 or args.variant == "ablation2_no_cfsg":
        canon = out_dir / f"eval_{args.suite}_task{args.task_id}_{args.modality}_{args.variant}_{args.perturbation}.json"
        canon.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[LIBERO Eval] Success Rate = {success_rate*100:.1f}% | Subgoals = {subgoal_rates} | Saved -> {out_json}")
    return summary


def build_argparser() -> argparse.ArgumentParser:
    root = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description="Batch closed-loop evaluator for LIBERO-Long HS-DP.")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task_id", type=int, default=2)
    parser.add_argument("--modality", choices=["lowdim", "visual"], default="visual")
    parser.add_argument(
        "--variant",
        choices=["full_hsdp", "ablation1_single_frame", "ablation2_no_cfsg", "ablation3_no_rollback", "vanilla_uncond"],
        default="full_hsdp",
    )
    parser.add_argument("--high_level_ckpt", default=None)
    parser.add_argument("--low_level_ckpt", required=True)
    parser.add_argument("--perturbation", choices=["none", "slip", "eef_impulse"], default="none")
    parser.add_argument("--perturb_step", type=int, default=90)
    parser.add_argument("--perturb_duration", type=int, default=6)
    parser.add_argument("--guidance_scale", type=float, default=1.5)
    parser.add_argument("--tau_done", type=float, default=0.80)
    parser.add_argument("--delta_drop", type=float, default=0.35)
    parser.add_argument("--t_stall", type=int, default=110)
    parser.add_argument("--num_episodes", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=520)
    parser.add_argument("--save_video_episodes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", default=f"{root}/results/eval_libero")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()
    run_evaluation(args)
