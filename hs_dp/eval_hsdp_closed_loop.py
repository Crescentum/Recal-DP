#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[Member D - Task D4 & D5]
Unified Closed-Loop Evaluator for HS-DP & All Ablation Variants under Standard and Perturbation Settings:
  - Evaluates Overall Task Success Rate, Per-Stage Cumulative Success Rate (Stages 0..4),
    Perturbation Recovery Success Rate, and Average Completion Steps.
  - Supports modes: 'full_hsdp', 'ablation1_single_frame', 'ablation2_no_cfsg',
                    'ablation3_no_rollback', 'oracle_stage'
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
import robomimic.utils.file_utils as FileUtils

from diffusion_policy.dataset.robomimic_replay_lowdim_dataset import RobomimicReplayLowdimDataset
from diffusion_policy.env_runner.robomimic_lowdim_runner import create_env
from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer

from hs_dp.models.stage_conditioned_unet1d import StageConditionedUnet1D
from hs_dp.policy.stage_dp_lowdim_policy import StageDiffusionUnetLowdimPolicy
from hs_dp.models.high_level_stage_progress_net import HighLevelStageProgressNet
from hs_dp.env.perturbation_wrapper import PerturbationEnvWrapper
from hs_dp.controller.hierarchical_controller import HierarchicalController
from hs_dp.plot_rollback_diagnosis import plot_episode_trace
from scripts.annotate_stages import segment_trajectory


class OracleStagePredictor:
    """Upper-Bound Oracle that computes true stage & progress from current simulator state."""
    def __init__(self, task: str):
        self.task = task

    def predict(self, raw_obs_seq: np.ndarray, completed_mask: np.ndarray):
        obj_dim = raw_obs_seq.shape[-1] - 9
        obj_state = raw_obs_seq[:, :obj_dim]
        eef_pos = raw_obs_seq[:, obj_dim : obj_dim + 3]
        grip_qpos = raw_obs_seq[:, obj_dim + 7 : obj_dim + 9]
        s_id, s_prog = segment_trajectory(eef_pos, grip_qpos, obj_state, self.task)
        curr_s = int(s_id[-1, 0])
        probs = np.zeros(5, dtype=np.float32)
        probs[curr_s] = 1.0
        return probs, float(s_prog[-1, 0])


def load_low_level_policy(ckpt_path: str, ds_path: str, device: torch.device) -> StageDiffusionUnetLowdimPolicy:
    model = StageConditionedUnet1D(
        input_dim=7, obs_cond_dim=46, num_stages=5, stage_emb_dim=64,
        diffusion_step_embed_dim=256, down_dims=(256, 512, 1024),
    )
    scheduler = DDIMScheduler(
        num_train_timesteps=100, beta_start=0.0001, beta_end=0.02,
        beta_schedule="squaredcos_cap_v2", clip_sample=True,
        set_alpha_to_one=True, steps_offset=0, prediction_type="epsilon",
    )
    policy = StageDiffusionUnetLowdimPolicy(
        model=model, noise_scheduler=scheduler, horizon=16, obs_dim=obs_dim,
        action_dim=7, n_action_steps=8, n_obs_steps=2, num_inference_steps=16,
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("ema_policy_state_dict", ckpt.get("policy_state_dict", ckpt))
    policy.load_state_dict(state_dict)
    policy.to(device)
    policy.eval()
    return policy


def load_high_level_net(ckpt_path: str, device: torch.device) -> HighLevelStageProgressNet:
    ckpt = torch.load(ckpt_path, map_location=device)
    use_memory = ckpt.get("use_memory", True)
    net = HighLevelStageProgressNet(obs_dim=obs_dim, num_stages=5, hidden_dim=128, num_layers=2, use_memory=use_memory)
    net.load_state_dict(ckpt["model_state_dict"])
    net.to(device)
    net.eval()
    return net


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["square", "can", "tool_hang"], default="square")
    parser.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    parser.add_argument("--variant", choices=[
        "full_hsdp", "ablation1_single_frame", "ablation2_no_cfsg", "ablation3_no_rollback", "oracle_stage"
    ], default="full_hsdp")
    parser.add_argument("--perturbation", choices=["none", "slip", "impulse"], default="none")
    parser.add_argument("--guidance_scale", type=float, default=1.5)
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--low_ckpt", default=None)
    parser.add_argument("--high_ckpt", default=None)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    root = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))
    ds_path = f"{root}/data/robomimic/datasets/{args.task}/{args.dtype}/low_dim.hdf5"
    low_ckpt = args.low_ckpt or f"{root}/checkpoints/stage_dp_{args.task}_{args.dtype}/latest.pt"
    hl_dir = f"{root}/checkpoints/high_level_{args.task}_{args.dtype}"
    if args.variant == "ablation1_single_frame":
        high_ckpt = args.high_ckpt or f"{hl_dir}/ablation1_single_frame_best.pt"
    else:
        high_ckpt = args.high_ckpt or f"{hl_dir}/full_memory_dual_head_best.pt"

    device = torch.device(args.device)
    low_policy = load_low_level_policy(low_ckpt, ds_path, device)
    if args.variant == "oracle_stage":
        high_net = OracleStagePredictor(args.task)
    else:
        high_net = load_high_level_net(high_ckpt, device)

    w = 1.0 if args.variant == "ablation2_no_cfsg" else args.guidance_scale
    enable_rb = args.variant not in ("ablation3_no_rollback", "ablation1_single_frame")

    controller = HierarchicalController(
        high_level_net=high_net,
        low_level_policy=low_policy,
        guidance_scale=w,
        enable_rollback=enable_rb,
        enable_chunk_abort=enable_rb,
    )

    obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    env_meta = FileUtils.get_env_metadata_from_dataset(ds_path)
    base_env = create_env(env_meta=env_meta, obs_keys=obs_keys, enable_render=False)
    lowdim_env = RobomimicLowdimWrapper(env=base_env, obs_keys=obs_keys)
    env = PerturbationEnvWrapper(lowdim_env, mode=args.perturbation)

    max_steps = 500 if args.dtype == "mh" else 400
    if args.perturbation != "none":
        max_steps += 100  # Extra recovery budget after forced object drop

    successes = 0
    stage_reached_counts = np.zeros(5, dtype=np.int64)
    completion_steps = []
    perturbed_eps = 0
    recovered_eps = 0
    saved_rollback_plot = False

    out_dir = f"{root}/checkpoints/eval_results"
    os.makedirs(out_dir, exist_ok=True)

    for ep in range(args.n_episodes):
        seed = 100000 + ep
        env.seed(seed)
        obs = env.reset()
        controller.reset()

        ep_success = False
        for t in range(max_steps):
            action, c_info = controller.step(obs, t)
            obs, reward, done, env_info = env.step(action)
            if reward >= 1.0 or done:
                if reward >= 1.0:
                    ep_success = True
                    controller.max_stage_reached = 4
                    completion_steps.append(t + 1)
                break

        for s in range(controller.max_stage_reached + 1):
            stage_reached_counts[s] += 1

        if ep_success:
            successes += 1
        if env.perturbed_this_ep:
            perturbed_eps += 1
            if ep_success:
                recovered_eps += 1
                if not saved_rollback_plot and any(d["event"].startswith("rollback") for d in controller.episode_log):
                    plot_png = f"{out_dir}/rollback_trace_{args.task}_{args.dtype}_{args.variant}_{args.perturbation}.png"
                    plot_episode_trace(controller.episode_log, plot_png)
                    saved_rollback_plot = True

        print(
            f"[{args.variant} | {args.perturbation}] Ep {ep+1:2d}/{args.n_episodes} | "
            f"Succ: {ep_success} | MaxStage: {controller.max_stage_reached} | Retries: {controller.retry_count}",
            flush=True,
        )

    result = {
        "task": args.task,
        "dtype": args.dtype,
        "variant": args.variant,
        "perturbation": args.perturbation,
        "guidance_scale": w,
        "n_episodes": args.n_episodes,
        "overall_success_rate": round(successes / max(1, args.n_episodes), 4),
        "per_stage_success_rate": [round(float(c) / max(1, args.n_episodes), 4) for c in stage_reached_counts],
        "perturbation_recovery_rate": round(recovered_eps / max(1, perturbed_eps), 4) if perturbed_eps > 0 else None,
        "avg_completion_steps": round(float(np.mean(completion_steps)), 1) if completion_steps else None,
    }
    res_path = f"{out_dir}/eval_{args.task}_{args.dtype}_{args.variant}_{args.perturbation}_w{w}.json"
    with open(res_path, "w") as f:
        json.dump(result, f, indent=2)
    print("=== FINAL EVALUATION SUMMARY ===")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
