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

from recal_dp.models.stage_conditioned_unet1d import StageConditionedUnet1D
from recal_dp.policy.stage_dp_lowdim_policy import StageDiffusionUnetLowdimPolicy
from recal_dp.models.high_level_stage_progress_net import HighLevelStageProgressNet
from recal_dp.env.perturbation_wrapper import PerturbationEnvWrapper
from recal_dp.controller.hierarchical_controller import HierarchicalController
from recal_dp.plot_rollback_diagnosis import plot_episode_trace
from scripts.annotate_stages import segment_trajectory


class OracleStagePredictor:
    """Exact Upper-Bound Simulator-State Oracle across full episode state."""
    def __init__(self, task: str, base_env=None):
        self.task = task
        self.base_env = base_env
        self.init_z = None
        self.init_tool_z = None

    def reset_episode(self):
        self.init_z = None
        self.init_tool_z = None

    def predict(self, raw_obs_seq: np.ndarray, completed_mask: np.ndarray):
        obs = raw_obs_seq[-1]
        obj_dim = obs.shape[-1] - 9
        obj = obs[:obj_dim]
        eef_pos = obs[obj_dim : obj_dim + 3]
        grip_qpos = obs[obj_dim + 7 : obj_dim + 9]
        grip_w = abs(float(grip_qpos[0] - grip_qpos[1]))

        if self.task == "tool_hang":
            frame_pos = obj[14:17]
            tool_pos = obj[28:31]
            frame_ok = obj[42] > 0.5
            tool_ok = obj[43] > 0.5
            if self.init_z is None:
                self.init_z = float(frame_pos[2])
                self.init_tool_z = float(tool_pos[2])
            if tool_ok:
                s, prog = 4, 0.9
            elif frame_ok:
                if (tool_pos[2] - self.init_tool_z) > 0.015 or grip_w < 0.045:
                    s, prog = 3, 0.6
                else:
                    s, prog = 2, 0.5
            else:
                if (frame_pos[2] - self.init_z) > 0.015 or (
                    np.linalg.norm(eef_pos - frame_pos) < 0.08 and grip_w < 0.045
                ):
                    s, prog = 1, 0.6
                else:
                    s, prog = 0, 0.5
        else:
            obj_pos = obj[:3]
            if self.init_z is None:
                self.init_z = float(obj_pos[2])
            dist_eef = float(np.linalg.norm(eef_pos - obj_pos))
            lifted = (float(obj_pos[2]) - self.init_z) > 0.02
            # Resolve peg/bin xy from robosuite env if available
            goal_xy = np.array([0.21, 0.11], dtype=np.float32)
            if self.base_env is not None and hasattr(self.base_env, "env"):
                rs = self.base_env.env
                if hasattr(rs, "peg1_body_id"):
                    goal_xy = rs.sim.data.body_xpos[rs.peg1_body_id][:2]
                elif hasattr(rs, "target_bin_placements") and hasattr(rs, "object_id"):
                    goal_xy = rs.target_bin_placements[rs.object_id][:2]
            dist_goal_xy = float(np.linalg.norm(obj_pos[:2] - goal_xy))
            d_reach = 0.065 if self.task == "square" else 0.075
            d_align = 0.040 if self.task == "square" else 0.055
            if not lifted:
                if dist_goal_xy <= d_align and grip_w > 0.05:
                    s, prog = 4, 0.9
                elif dist_eef <= d_reach:
                    s, prog = 1, 0.6
                else:
                    s, prog = 0, max(0.1, 1.0 - dist_eef / 0.35)
            else:
                if dist_goal_xy <= d_align:
                    s, prog = 3, 0.7
                else:
                    s, prog = 2, max(0.2, 1.0 - dist_goal_xy / 0.35)

        probs = np.zeros(5, dtype=np.float32)
        probs[s] = 1.0
        return probs, float(prog)


def load_low_level_policy(ckpt_path: str, ds_path: str, device: torch.device) -> StageDiffusionUnetLowdimPolicy:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("ema_policy_state_dict", ckpt.get("policy_state_dict", ckpt))
    obs_dim = int(ckpt.get("obs_dim", state_dict["normalizer.params_dict.obs.scale"].shape[0]))
    model = StageConditionedUnet1D(
        input_dim=7, obs_cond_dim=obs_dim * 2, num_stages=5, stage_emb_dim=64,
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
    policy.load_state_dict(state_dict)
    policy.to(device)
    policy.eval()
    return policy


def load_high_level_net(ckpt_path: str, device: torch.device) -> HighLevelStageProgressNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    use_memory = ckpt.get("use_memory", True)
    use_gru = ckpt.get("use_gru", use_memory)
    use_mask = ckpt.get("use_mask", use_memory)
    obs_dim = int(ckpt.get("obs_dim", ckpt["model_state_dict"]["obs_mean"].shape[0]))
    net = HighLevelStageProgressNet(
        obs_dim=obs_dim, num_stages=5, hidden_dim=128, num_layers=2,
        use_memory=use_memory, use_gru=use_gru, use_mask=use_mask,
    )
    net.load_state_dict(ckpt["model_state_dict"])
    net.to(device)
    net.eval()
    return net


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["square", "can", "tool_hang"], default="square")
    parser.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    parser.add_argument("--variant", choices=[
        "full_hsdp",
        "ablation1_single_frame",
        "ablation_gru_only",
        "ablation_mask_only",
        "ablation_leaky_unlagged",
        "ablation2_no_cfsg",
        "ablation3_no_rollback",
        "oracle_stage",
    ], default="full_hsdp")
    parser.add_argument("--perturbation", choices=["none", "slip", "late_slip", "multi_slip", "impulse"], default="none")
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--seed_offset", type=int, default=100000)
    parser.add_argument("--disable_phys_drop", action="store_true", help="Disable low-dim phys_drop heuristic (privileged-free triggers).")
    parser.add_argument("--online_lagged_mask", action="store_true", help="Lag FSM completed_mask by H steps at inference.")
    parser.add_argument("--stage_override", choices=["none", "null", "random"], default="none", help="Counterfactual stage-token override (null or random in 0..4).")
    parser.add_argument("--low_ckpt", default=None)
    parser.add_argument("--high_ckpt", default=None)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--tag_suffix", default="")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    root = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))
    ds_path = f"{root}/data/robomimic/datasets/{args.task}/{args.dtype}/low_dim.hdf5"
    low_ckpt = args.low_ckpt or f"{root}/checkpoints/stage_dp_{args.task}_{args.dtype}/latest.pt"
    hl_dir = f"{root}/checkpoints/high_level_{args.task}_{args.dtype}"
    ckpt_map = {
        "ablation1_single_frame": f"{hl_dir}/ablation1_single_frame_best.pt",
        "ablation_gru_only": f"{hl_dir}/ablation_gru_only_best.pt",
        "ablation_mask_only": f"{hl_dir}/ablation_mask_only_best.pt",
        "ablation_leaky_unlagged": f"{hl_dir}/ablation_leaky_unlagged_best.pt",
    }
    high_ckpt = args.high_ckpt or ckpt_map.get(args.variant, f"{hl_dir}/full_memory_dual_head_best.pt")

    device = torch.device(args.device)
    low_policy = load_low_level_policy(low_ckpt, ds_path, device)
    if args.variant == "oracle_stage":
        high_net = OracleStagePredictor(args.task)
    else:
        high_net = load_high_level_net(high_ckpt, device)

    w = 1.0 if args.variant == "ablation2_no_cfsg" else args.guidance_scale
    enable_rb = args.variant not in ("ablation3_no_rollback",)
    use_phys = (args.task in ("square", "can")) and (not args.disable_phys_drop)

    nominal_max_steps = 700 if args.task == "tool_hang" else (500 if args.dtype == "mh" else 400)
    adaptive_t_stall = int(0.45 * nominal_max_steps)

    controller = HierarchicalController(
        high_level_net=high_net,
        low_level_policy=low_policy,
        guidance_scale=w,
        t_stall=adaptive_t_stall,
        enable_rollback=enable_rb,
        enable_chunk_abort=enable_rb,
        enable_robomimic_drop_heuristic=use_phys,
        two_subgoal_task=(args.task == "tool_hang"),
        online_lagged_mask=args.online_lagged_mask,
        stage_override=args.stage_override,
    )

    obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    env_meta = FileUtils.get_env_metadata_from_dataset(ds_path)
    base_env = create_env(env_meta=env_meta, obs_keys=obs_keys, enable_render=False)
    if isinstance(high_net, OracleStagePredictor):
        high_net.base_env = base_env
    lowdim_env = RobomimicLowdimWrapper(env=base_env, obs_keys=obs_keys)
    obj_z_idx = 16 if args.task == "tool_hang" else 2
    env = PerturbationEnvWrapper(lowdim_env, mode=args.perturbation, obj_z_index=obj_z_idx)

    if args.task == "tool_hang":
        max_steps = 700
    else:
        max_steps = 500 if args.dtype == "mh" else 400
    if args.perturbation == "multi_slip":
        max_steps += 250
    elif args.perturbation != "none":
        max_steps += 150  # Extra recovery budget after forced object drop
    if hasattr(base_env, "horizon"):
        base_env.horizon = max(int(base_env.horizon), max_steps)

    successes = 0
    stage_reached_counts = np.zeros(5, dtype=np.int64)
    completion_steps = []
    perturbed_eps = 0
    recovered_eps = 0
    saved_rollback_plot = False

    out_dir = args.out_dir or f"{root}/checkpoints/eval_results"
    os.makedirs(out_dir, exist_ok=True)
    ep_records = []
    agg_triggers = {"rollback_cliff": 0, "rollback_early_reg": 0, "rollback_phys_drop": 0, "rollback_stall": 0}

    for ep in range(args.n_episodes):
        seed = int(args.seed_offset) + ep
        env.seed(seed)
        obs = env.reset()
        controller.reset(rng_seed=seed)
        if hasattr(high_net, 'reset_episode'):
            high_net.reset_episode()

        ep_success = False
        steps_taken = 0
        for t in range(max_steps):
            action, c_info = controller.step(obs, t)
            obs, reward, done, env_info = env.step(action)
            steps_taken = t + 1
            if reward >= 1.0 or done:
                if reward >= 1.0:
                    ep_success = True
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
                    plot_png = f"{out_dir}/rollback_trace_{args.task}_{args.dtype}_{args.variant}_{args.perturbation}{args.tag_suffix}.png"
                    plot_episode_trace(controller.episode_log, plot_png)
                    saved_rollback_plot = True

        for tk, tv in controller.trigger_counts.items():
            agg_triggers[tk] = agg_triggers.get(tk, 0) + int(tv)
        rb_steps = [int(d["step"]) for d in controller.episode_log if str(d.get("event", "")).startswith("rollback")]
        p_step = int(env.perturbation_step)
        if env.perturbed_this_ep and p_step >= 0:
            false_rb = sum(1 for st in rb_steps if st < p_step)
            true_rb = sum(1 for st in rb_steps if st >= p_step)
        else:
            false_rb = len(rb_steps)
            true_rb = 0
        ep_records.append({
            "episode": ep,
            "seed": seed,
            "success": bool(ep_success),
            "perturbed": bool(env.perturbed_this_ep),
            "perturbation_step": p_step,
            "perturbation_steps": list(getattr(env, "perturbation_steps", [])),
            "steps": int(steps_taken),
            "max_stage_reached": int(controller.max_stage_reached),
            "retries": int(controller.retry_count),
            "pre_slip_false_rollbacks": int(false_rb),
            "post_slip_true_rollbacks": int(true_rb),
            "trigger_counts": dict(controller.trigger_counts),
        })

        print(
            f"[{args.variant} | {args.perturbation}] Ep {ep+1:3d}/{args.n_episodes} | "
            f"Succ: {ep_success} | MaxStage: {controller.max_stage_reached} | Retries: {controller.retry_count}",
            flush=True,
        )

    total_rb = sum(agg_triggers.values())
    tot_false_rb = sum(r["pre_slip_false_rollbacks"] for r in ep_records)
    tot_true_rb = sum(r["post_slip_true_rollbacks"] for r in ep_records)
    eps_false_rb = sum(1 for r in ep_records if r["pre_slip_false_rollbacks"] > 0)
    result = {
        "task": args.task,
        "dtype": args.dtype,
        "variant": args.variant,
        "perturbation": args.perturbation,
        "guidance_scale": w,
        "seed_offset": int(args.seed_offset),
        "disable_phys_drop": bool(args.disable_phys_drop),
        "online_lagged_mask": bool(args.online_lagged_mask),
        "stage_override": args.stage_override,
        "n_episodes": args.n_episodes,
        "successes": int(successes),
        "perturbed_episodes": int(perturbed_eps),
        "recovered_episodes": int(recovered_eps),
        "overall_success_rate": round(successes / max(1, args.n_episodes), 4),
        "per_stage_success_rate": [round(float(c) / max(1, args.n_episodes), 4) for c in stage_reached_counts],
        "perturbation_recovery_rate": round(recovered_eps / max(1, perturbed_eps), 4) if perturbed_eps > 0 else None,
        "avg_completion_steps": round(float(np.mean(completion_steps)), 1) if completion_steps else None,
        "avg_rollbacks_per_ep": round(total_rb / max(1, args.n_episodes), 3),
        "pre_slip_false_rollbacks": int(tot_false_rb),
        "post_slip_true_rollbacks": int(tot_true_rb),
        "episodes_with_false_rollback": int(eps_false_rb),
        "trigger_counts": agg_triggers,
        "episodes": ep_records,
    }
    phys_tag = "_nophys" if args.disable_phys_drop else ""
    lag_tag = "_lagm" if args.online_lagged_mask else ""
    ovr_tag = f"_stg{args.stage_override}" if args.stage_override != "none" else ""
    res_path = f"{out_dir}/eval_{args.task}_{args.dtype}_{args.variant}{phys_tag}{lag_tag}{ovr_tag}_{args.perturbation}_w{w}{args.tag_suffix}.json"
    with open(res_path, "w") as f:
        json.dump(result, f, indent=2)
    print("=== FINAL EVALUATION SUMMARY ===")
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
