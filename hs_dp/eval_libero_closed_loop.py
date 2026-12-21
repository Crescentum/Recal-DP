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
from typing import Dict, List, Optional, Tuple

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


class LiberoOracleStagePredictor:
    """Ground-truth simulator-state Oracle for LIBERO-10 (strictly for Oracle upper bound & confusion diagnostics)."""

    def __init__(self, wrapper: LiberoHSDPWrapper, num_stages: int = 5):
        self.wrapper = wrapper
        self.num_stages = num_stages
        self.obs_dict: Optional[Dict] = None
        self.init_subgoals: Optional[np.ndarray] = None
        self.active_cols: List[int] = []

    def reset_episode(self, obs_dict: Dict):
        self.obs_dict = obs_dict
        sg = self.wrapper._eval_bddl_subgoals()
        self.init_subgoals = sg.copy()
        self.active_cols = [i for i, v in enumerate(sg) if v == 0]
        if not self.active_cols:
            self.active_cols = list(range(len(sg)))

    def update_obs(self, obs_dict: Dict):
        self.obs_dict = obs_dict

    def get_gt_stage(self) -> Tuple[int, float]:
        if self.obs_dict is None:
            return 0, 0.0
        sg = self.wrapper._eval_bddl_subgoals()
        done_cnt = sum(int(sg[c]) for c in self.active_cols)
        n_active = len(self.active_cols)
        eef_pos = np.asarray(self.obs_dict["robot0_eef_pos"], dtype=np.float64)
        gw = abs(float(self.obs_dict["robot0_gripper_qpos"][0] - self.obs_dict["robot0_gripper_qpos"][1]))
        holding_any = False
        for k in self.wrapper.target_pos_keys:
            obj_p = np.asarray(self.obs_dict[k], dtype=np.float64)
            lifted = (obj_p[2] - self.wrapper.init_obj_z.get(k, obj_p[2])) >= 0.020
            close_grip = (np.linalg.norm(eef_pos - obj_p) < 0.14) and (gw < 0.065)
            if lifted or close_grip:
                holding_any = True
                break
        if done_cnt >= n_active:
            return 4, 0.95
        if n_active >= 2:
            if done_cnt == 0:
                return (1, 0.65) if holding_any else (0, 0.35)
            else:
                return (3, 0.65) if holding_any else (2, 0.35)
        else:
            return (2, 0.65) if holding_any else (0, 0.35)

    def predict(self, *args, **kwargs):
        s, prog = self.get_gt_stage()
        probs = np.zeros(self.num_stages, dtype=np.float32)
        probs[s] = 1.0
        return probs, prog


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
    elif variant == "oracle_stage":
        hl_net = None  # Bound dynamically to LiberoOracleStagePredictor(wrapper) in evaluate_loaded_models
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
    elif variant == "oracle_stage":
        hl_net = None  # Bound dynamically to LiberoOracleStagePredictor(wrapper) in evaluate_loaded_models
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
    need_camera = (args.modality == "visual") or (args.save_video_episodes > 0)

    # Create OffScreenRenderEnv BEFORE CUDA model allocation to prevent OSMesa/EGL context clash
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
        hl_net, policy = load_lowdim_models(
            args.high_level_ckpt, args.low_level_ckpt, tinfo["hdf5_path"], args.variant, device
        )
    else:
        hl_net, policy = load_visual_models(
            args.high_level_ckpt, args.low_level_ckpt, args.variant, device
        )

    return evaluate_loaded_models(hl_net=hl_net, policy=policy, args=args, tinfo=tinfo, wrapper=wrapper)


def evaluate_loaded_models(hl_net, policy, args, tinfo: Optional[Dict] = None, wrapper: Optional[LiberoHSDPWrapper] = None) -> Dict:
    """Core evaluation loop (also callable directly from unit/integration tests)."""
    if tinfo is None:
        tinfo = get_libero_task_info(args.suite, args.task_id)

    enable_rollback = args.variant not in ("ablation3_no_rollback", "vanilla_uncond")
    enable_chunk_abort = args.variant not in ("ablation3_no_rollback", "vanilla_uncond")
    guidance_scale = 1.0 if args.variant in ("ablation2_no_cfsg", "vanilla_uncond") else float(args.guidance_scale)
    need_camera = (args.modality == "visual") or (args.save_video_episodes > 0)

    if wrapper is None:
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

    if args.variant == "oracle_stage":
        hl_net = LiberoOracleStagePredictor(wrapper, num_stages=5)
    oracle_diag = LiberoOracleStagePredictor(wrapper, num_stages=5)

    two_subgoal_task = len(wrapper.env.env.parsed_problem.get("goal_state", [])) >= 2
    max_steps = int(args.max_steps) + (150 if args.perturbation != "none" else 0)
    enable_rollback = args.variant not in ("ablation3_no_rollback", "vanilla_uncond", "oracle_stage")
    enable_chunk_abort = args.variant not in ("ablation3_no_rollback", "vanilla_uncond")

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
            two_subgoal_task=two_subgoal_task,
            online_lagged_mask=getattr(args, "online_lagged_mask", False),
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
            two_subgoal_task=two_subgoal_task,
            enable_grip_lost_heuristic=not getattr(args, "disable_grip_lost", False),
            online_lagged_mask=getattr(args, "online_lagged_mask", False),
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ep_records: List[Dict] = []
    diag_trace_saved = False
    first_trace = None
    subgoal_hits_list = []
    agg_triggers: Dict[str, int] = {}
    post_slip_conf = np.zeros((5, 5), dtype=np.int64)
    post_slip_zero_mask_conf = np.zeros((5, 5), dtype=np.int64)
    post_slip_oracle_mask_conf = np.zeros((5, 5), dtype=np.int64)
    ep_norm_fsm_list = []
    ep_norm_zero_list = []
    ep_norm_oracle_list = []
    pot_strat: Dict[str, Dict[str, int]] = {}
    post_slip_null_flag = bool(getattr(args, "post_slip_null_stage", False))

    for ep in range(args.num_episodes):
        init_idx = int(args.init_offset) + ep
        low_obs, obs_dict = wrapper.reset(init_state_idx=init_idx)
        ctrl.reset()
        ctrl.guidance_scale = guidance_scale
        switched_to_null = False
        ep_c_fsm = np.zeros((5, 5), dtype=np.float64)
        ep_c_zero = np.zeros((5, 5), dtype=np.float64)
        ep_c_orac = np.zeros((5, 5), dtype=np.float64)
        oracle_diag.reset_episode(obs_dict)
        if isinstance(hl_net, LiberoOracleStagePredictor):
            hl_net.reset_episode(obs_dict)
        if args.variant == "vanilla_uncond":
            ctrl.current_stage = policy.null_stage_id

        frames_video = []
        ep_success = False
        max_subgoals = None
        steps_taken = 0
        first_lifted_obj: Optional[str] = None

        for t in range(max_steps):
            oracle_diag.update_obs(obs_dict)
            if isinstance(hl_net, LiberoOracleStagePredictor):
                hl_net.update_obs(obs_dict)
                gt_s, _ = hl_net.get_gt_stage()
                ctrl.current_stage = gt_s
            if args.variant == "vanilla_uncond":
                ctrl.current_stage = policy.null_stage_id
            if post_slip_null_flag and wrapper.perturb_triggered and not wrapper.slip_steps_remaining:
                if not switched_to_null:
                    ctrl.guidance_scale = 0.0
                    ctrl.action_queue.clear()
                    switched_to_null = True
            if args.modality == "lowdim":
                act, cinfo = ctrl.step(low_obs, t_step=t)
            else:
                vis_obs = wrapper.extract_visual_obs(obs_dict)
                act, cinfo = ctrl.step(vis_obs, t_step=t)

            if wrapper.perturb_triggered and not wrapper.slip_steps_remaining:
                gt_s_diag, _ = oracle_diag.get_gt_stage()
                pred_s_diag = int(min(4, max(0, cinfo["stage"])))
                post_slip_conf[gt_s_diag, pred_s_diag] += 1
                ep_c_fsm[gt_s_diag, pred_s_diag] += 1.0
                if args.modality == "visual" and not isinstance(hl_net, LiberoOracleStagePredictor) and hasattr(hl_net, "predict_with_floor"):
                    ag_s = np.stack(list(ctrl.ag_history), axis=0)
                    ey_s = np.stack(list(ctrl.ey_history), axis=0)
                    pr_s = np.stack(list(ctrl.proprio_history), axis=0)
                    z_mask = np.zeros(5, dtype=np.float32)
                    o_mask = np.zeros(5, dtype=np.float32)
                    if gt_s_diag > 0:
                        o_mask[:gt_s_diag] = 1.0
                    p_zero, _, p_orac = hl_net.predict_with_floor(ag_s, ey_s, pr_s, z_mask, o_mask)
                    s_zero = int(np.argmax(p_zero))
                    s_orac = int(np.argmax(p_orac))
                    post_slip_zero_mask_conf[gt_s_diag, s_zero] += 1
                    post_slip_oracle_mask_conf[gt_s_diag, s_orac] += 1
                    ep_c_zero[gt_s_diag, s_zero] += 1.0
                    ep_c_orac[gt_s_diag, s_orac] += 1.0

            low_obs, rew, done, einfo = wrapper.step(act)
            obs_dict = einfo["obs_dict"]
            steps_taken = t + 1

            if first_lifted_obj is None:
                for k in wrapper.target_pos_keys:
                    if (float(obs_dict[k][2]) - wrapper.init_obj_z.get(k, 0.0)) >= 0.030:
                        first_lifted_obj = k
                        break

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

        for tk, tv in ctrl.trigger_counts.items():
            agg_triggers[tk] = agg_triggers.get(tk, 0) + int(tv)
        strat_key = first_lifted_obj or "none_lifted"
        if strat_key not in pot_strat:
            pot_strat[strat_key] = {"total": 0, "success": 0}
        pot_strat[strat_key]["total"] += 1
        pot_strat[strat_key]["success"] += int(ep_success)

        if ep_c_fsm.sum() > 0:
            ep_norm_fsm_list.append(ep_c_fsm)
        if ep_c_zero.sum() > 0:
            ep_norm_zero_list.append(ep_c_zero)
        if ep_c_orac.sum() > 0:
            ep_norm_oracle_list.append(ep_c_orac)

        rb_steps = [int(r["step"]) for r in ctrl.episode_log if str(r.get("event", "")).startswith("rollback")]
        rollbacks = len(rb_steps)
        p_st = int(wrapper.perturbation_step)
        if wrapper.perturb_triggered and p_st >= 0:
            false_rb = sum(1 for st in rb_steps if st < p_st)
            true_rb = sum(1 for st in rb_steps if st >= p_st)
        else:
            false_rb = rollbacks
            true_rb = 0
        ep_rec = {
            "episode": ep,
            "init_state_idx": init_idx,
            "success": ep_success,
            "steps": steps_taken,
            "max_stage_reached": int(min(4, ctrl.max_stage_reached)),
            "retries": int(ctrl.retry_count),
            "rollbacks": int(rollbacks),
            "pre_slip_false_rollbacks": int(false_rb),
            "post_slip_true_rollbacks": int(true_rb),
            "perturbed": bool(wrapper.perturb_triggered),
            "perturbation_step": p_st,
            "first_lifted_object": first_lifted_obj,
            "trigger_counts": dict(ctrl.trigger_counts),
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

    def _ep_equal_row_pct(mats):
        if not mats:
            return None
        # Average row-normalized percentages equally across episodes containing each GT stage
        row_acc = np.zeros((5, 5), dtype=np.float64)
        row_cnt = np.zeros((5, 1), dtype=np.float64)
        for m in mats:
            rs = m.sum(axis=1, keepdims=True)
            has_r = (rs[:, 0] > 0)
            row_acc[has_r] += m[has_r] / rs[has_r]
            row_cnt[has_r, 0] += 1.0
        out = np.divide(row_acc, np.where(row_cnt > 0, row_cnt, 1.0)) * 100.0
        return np.round(out, 2).tolist()

    summary = {
        "suite": args.suite,
        "task_id": args.task_id,
        "task_name": tinfo["task_name"],
        "language": tinfo["language"],
        "modality": args.modality,
        "variant": args.variant,
        "perturbation": args.perturbation,
        "guidance_scale": guidance_scale,
        "post_slip_null_stage": bool(getattr(args, "post_slip_null_stage", False)),
        "disable_grip_lost": bool(getattr(args, "disable_grip_lost", False)),
        "online_lagged_mask": bool(getattr(args, "online_lagged_mask", False)),
        "init_offset": int(args.init_offset),
        "num_episodes": len(ep_records),
        "successes": int(sum(r["success"] for r in ep_records)),
        "perturbed_episodes": int(len(pert_eps)),
        "recovered_episodes": int(sum(r["success"] for r in pert_eps)),
        "success_rate": round(success_rate, 4),
        "perturbation_recovery_rate": round(pert_rec_rate, 4) if pert_rec_rate is not None else None,
        "bddl_subgoal_completion_rates": subgoal_rates,
        "stage_cumulative_reach_rates": stage_reach,
        "avg_steps_success": round(float(np.mean(succ_steps)), 2) if succ_steps else None,
        "avg_rollbacks_per_ep": round(float(np.mean([r["rollbacks"] for r in ep_records])), 3),
        "pre_slip_false_rollbacks": int(sum(r["pre_slip_false_rollbacks"] for r in ep_records)),
        "post_slip_true_rollbacks": int(sum(r["post_slip_true_rollbacks"] for r in ep_records)),
        "episodes_with_false_rollback": int(sum(1 for r in ep_records if r["pre_slip_false_rollbacks"] > 0)),
        "trigger_counts": agg_triggers,
        "pot_stratified_success": pot_strat,
        "post_slip_confusion_matrix": post_slip_conf.tolist() if post_slip_conf.sum() > 0 else None,
        "post_slip_zero_mask_confusion_matrix": post_slip_zero_mask_conf.tolist() if post_slip_zero_mask_conf.sum() > 0 else None,
        "post_slip_oracle_mask_confusion_matrix": post_slip_oracle_mask_conf.tolist() if post_slip_oracle_mask_conf.sum() > 0 else None,
        "post_slip_episode_equal_pct_fsm": _ep_equal_row_pct(ep_norm_fsm_list),
        "post_slip_episode_equal_pct_zero_mask": _ep_equal_row_pct(ep_norm_zero_list),
        "post_slip_episode_equal_pct_oracle_mask": _ep_equal_row_pct(ep_norm_oracle_list),
        "episodes": ep_records,
    }
    out_json = out_dir / f"eval_{args.suite}_task{args.task_id}_{args.modality}_{args.variant}_{args.perturbation}_w{guidance_scale}{args.tag_suffix}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if (abs(guidance_scale - 1.25) < 1e-6 or args.variant == "ablation2_no_cfsg") and not args.tag_suffix:
        canon = out_dir / f"eval_{args.suite}_task{args.task_id}_{args.modality}_{args.variant}_{args.perturbation}.json"
        canon.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[LIBERO Eval] Success Rate = {success_rate*100:.1f}% ({summary['successes']}/{len(ep_records)}) | RB={summary['avg_rollbacks_per_ep']:.2f} | Triggers={agg_triggers} | Subgoals = {subgoal_rates} | Saved -> {out_json}")
    return summary


def build_argparser() -> argparse.ArgumentParser:
    root = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description="Batch closed-loop evaluator for LIBERO-Long HS-DP.")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task_id", type=int, default=2)
    parser.add_argument("--modality", choices=["lowdim", "visual"], default="visual")
    parser.add_argument(
        "--variant",
        choices=["full_hsdp", "ablation1_single_frame", "ablation2_no_cfsg", "ablation3_no_rollback", "vanilla_uncond", "oracle_stage"],
        default="full_hsdp",
    )
    parser.add_argument("--high_level_ckpt", default=None)
    parser.add_argument("--low_level_ckpt", required=True)
    parser.add_argument("--perturbation", choices=["none", "slip", "eef_impulse"], default="none")
    parser.add_argument("--perturb_step", type=int, default=90)
    parser.add_argument("--perturb_duration", type=int, default=8)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--post_slip_null_stage", action="store_true", help="Switch stage token to null (w=0.0) after slip triggers.")
    parser.add_argument("--disable_grip_lost", action="store_true", help="Disable proprioceptive grip_lost aperture heuristic.")
    parser.add_argument("--online_lagged_mask", action="store_true", help="Lag FSM completed_mask by H steps at inference.")
    parser.add_argument("--tau_done", type=float, default=0.80)
    parser.add_argument("--delta_drop", type=float, default=0.35)
    parser.add_argument("--t_stall", type=int, default=234)
    parser.add_argument("--num_episodes", type=int, default=50)
    parser.add_argument("--init_offset", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=520)
    parser.add_argument("--save_video_episodes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag_suffix", default="")
    parser.add_argument("--out_dir", default=f"{root}/results/eval_libero")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()
    run_evaluation(args)
