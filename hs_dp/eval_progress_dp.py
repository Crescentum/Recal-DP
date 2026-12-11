#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Closed-Loop Evaluator for Continuous Progress-DP (learned P_t) and Time-DP (normalized t / T_nom)."""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
import robomimic.utils.file_utils as FileUtils

from diffusion_policy.env_runner.robomimic_lowdim_runner import create_env
from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
from hs_dp.env.perturbation_wrapper import PerturbationEnvWrapper
from hs_dp.models.progress_conditioned_unet1d import (
    ProgressConditionedUnet1D,
    ProgressDiffusionUnetLowdimPolicy,
    GlobalProgressGRU,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["square", "can", "tool_hang"], default="tool_hang")
    parser.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    parser.add_argument("--mode", choices=["progress_gru", "wall_time", "null_cond"], default="progress_gru")
    parser.add_argument("--perturbation", choices=["none", "slip", "late_slip", "multi_slip"], default="none")
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--seed_offset", type=int, default=100000)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--tag_suffix", default="")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    root = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))
    ds_path = f"{root}/data/robomimic/datasets/{args.task}/{args.dtype}/low_dim.hdf5"
    device = torch.device(args.device)

    ckpt = torch.load(os.path.join(args.ckpt_dir, "latest.pt"), map_location=device, weights_only=False)
    obs_dim = int(ckpt["obs_dim"])
    model = ProgressConditionedUnet1D(
        input_dim=7, obs_cond_dim=obs_dim * 2, cond_emb_dim=64,
        diffusion_step_embed_dim=256, down_dims=(256, 512, 1024),
    )
    scheduler = DDIMScheduler(
        num_train_timesteps=100, beta_start=0.0001, beta_end=0.02,
        beta_schedule="squaredcos_cap_v2", clip_sample=True,
        set_alpha_to_one=True, steps_offset=0, prediction_type="epsilon",
    )
    policy = ProgressDiffusionUnetLowdimPolicy(
        model=model, noise_scheduler=scheduler, horizon=16,
        obs_dim=obs_dim, action_dim=7, n_action_steps=8, n_obs_steps=2, num_inference_steps=16,
    )
    policy.load_state_dict(ckpt["ema_policy_state_dict"], strict=True)
    policy.to(device).eval()

    prog_net = None
    if args.mode == "progress_gru":
        p_ckpt = torch.load(os.path.join(args.ckpt_dir, "global_progress_gru_best.pt"), map_location=device, weights_only=False)
        prog_net = GlobalProgressGRU(obs_dim=obs_dim, hidden_dim=128, num_layers=2).to(device)
        prog_net.load_state_dict(p_ckpt["model_state_dict"])
        prog_net.eval()

    obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    env_meta = FileUtils.get_env_metadata_from_dataset(ds_path)
    base_env = create_env(env_meta=env_meta, obs_keys=obs_keys, enable_render=False)
    lowdim_env = RobomimicLowdimWrapper(env=base_env, obs_keys=obs_keys)
    obj_z_idx = 16 if args.task == "tool_hang" else 2
    env = PerturbationEnvWrapper(lowdim_env, mode=args.perturbation, obj_z_index=obj_z_idx)

    nom_steps = 700 if args.task == "tool_hang" else (500 if args.dtype == "mh" else 400)
    max_steps = nom_steps + (250 if args.perturbation == "multi_slip" else (150 if args.perturbation != "none" else 0))
    if hasattr(base_env, "horizon"):
        base_env.horizon = max(int(base_env.horizon), max_steps)

    ep_records = []
    successes, perturbed_eps, recovered_eps = 0, 0, 0
    for ep in range(args.n_episodes):
        seed = int(args.seed_offset) + ep
        env.seed(seed)
        obs = env.reset()
        obs_hist = deque(maxlen=10)
        act_q = deque()
        ep_ok = False
        steps_taken = 0
        for t in range(max_steps):
            obs_hist.append(obs.copy())
            while len(obs_hist) < 10:
                obs_hist.appendleft(obs.copy())
            if len(act_q) == 0:
                recent = np.stack(list(obs_hist)[-2:], axis=0).astype(np.float32)
                obs_t = torch.from_numpy(recent).unsqueeze(0).to(device)
                if args.mode == "progress_gru":
                    pval = prog_net.predict(np.stack(list(obs_hist), axis=0))
                elif args.mode == "wall_time":
                    pval = min(1.0, float(t) / float(max(1, nom_steps - 1)))
                else:
                    pval = -1.0
                p_t = torch.tensor([pval], dtype=torch.float32, device=device)
                chunk = policy.predict_action({"obs": obs_t}, progress=p_t)["action"].squeeze(0).cpu().numpy()
                for a in chunk:
                    act_q.append(a)
            act = act_q.popleft()
            obs, rew, done, _ = env.step(act)
            steps_taken = t + 1
            if rew >= 1.0 or done:
                ep_ok = bool(rew >= 1.0)
                break
        successes += int(ep_ok)
        if env.perturbed_this_ep:
            perturbed_eps += 1
            recovered_eps += int(ep_ok)
        ep_records.append({
            "episode": ep, "seed": seed, "success": ep_ok,
            "perturbed": bool(env.perturbed_this_ep),
            "perturbation_step": int(env.perturbation_step),
            "steps": int(steps_taken),
        })
        print(f"[{args.mode} | {args.task}_{args.dtype} | {args.perturbation}] Ep {ep+1:3d}/{args.n_episodes} | Succ={int(ep_ok)}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    res = {
        "task": args.task, "dtype": args.dtype, "mode": args.mode,
        "perturbation": args.perturbation, "seed_offset": int(args.seed_offset),
        "n_episodes": args.n_episodes, "successes": successes,
        "perturbed_episodes": perturbed_eps, "recovered_episodes": recovered_eps,
        "overall_success_rate": round(successes / max(1, args.n_episodes), 4),
        "n_params": ckpt.get("n_params"),
        "episodes": ep_records,
    }
    out_p = os.path.join(args.out_dir, f"eval_{args.task}_{args.dtype}_{args.mode}_{args.perturbation}{args.tag_suffix}.json")
    Path(out_p).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p} | Succ={successes}/{args.n_episodes}")


if __name__ == "__main__":
    main()
