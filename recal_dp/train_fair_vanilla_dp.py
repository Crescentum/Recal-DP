#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fair Unconditional (No-Stage) Vanilla Diffusion Policy Trainer mirroring recal_dp/train_stage_dp.py
line-for-line (exact same 800 epochs, batch_size=256, lr=1e-4, EMA, cosine LR, DDIM 16 steps,
and SingleFieldLinearNormalizer.create_fit per-dimension observation normalization).
Eliminates the normalizer & training-loop confounder between official baseline1_dp and Stage-DP.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusion_policy.dataset.robomimic_replay_lowdim_dataset import RobomimicReplayLowdimDataset
from diffusion_policy.model.common.lr_scheduler import get_scheduler
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.ema_model import EMAModel
from torch.utils.data import DataLoader


class FairVanillaDiffusionLowdimPolicy(nn.Module):
    """Pure unconditional ConditionalUnet1D (zero stage_id / stage_emb) matching StageDiffusionUnetLowdimPolicy."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 7,
        horizon: int = 16,
        n_action_steps: int = 8,
        n_obs_steps: int = 2,
        num_inference_steps: int = 16,
        oa_step_convention: bool = True,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.n_action_steps = int(n_action_steps)
        self.n_obs_steps = int(n_obs_steps)
        self.num_inference_steps = int(num_inference_steps)
        self.oa_step_convention = bool(oa_step_convention)
        self.normalizer = LinearNormalizer()
        self.model = ConditionalUnet1D(
            input_dim=action_dim,
            local_cond_dim=None,
            global_cond_dim=obs_dim * n_obs_steps,
            diffusion_step_embed_dim=256,
            down_dims=(256, 512, 1024),
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True,
        )
        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type="epsilon",
        )

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    @torch.no_grad()
    def predict_action(self, obs_dict):
        nobs = self.normalizer["obs"].normalize(obs_dict["obs"][..., : self.obs_dim])
        B, _, Do = nobs.shape
        To = self.n_obs_steps
        obs_cond = nobs[:, :To, :].reshape(B, To * Do)
        traj = torch.randn((B, self.horizon, self.action_dim), dtype=obs_cond.dtype, device=obs_cond.device)
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=obs_cond.device)
        for t in self.noise_scheduler.timesteps:
            eps = self.model(traj, t, local_cond=None, global_cond=obs_cond)
            traj = self.noise_scheduler.step(eps, t, traj).prev_sample
        action_pred = self.normalizer["action"].unnormalize(traj)
        start = To - 1 if self.oa_step_convention else To
        return {"action": action_pred[:, start : start + self.n_action_steps], "action_pred": action_pred}

    def compute_loss(self, batch):
        nobs = self.normalizer["obs"].normalize(batch["obs"][..., : self.obs_dim])
        nactions = self.normalizer["action"].normalize(batch["action"])
        B = nactions.shape[0]
        obs_cond = nobs[:, : self.n_obs_steps, :].reshape(B, -1)
        noise = torch.randn_like(nactions)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (B,), device=nactions.device
        ).long()
        noisy = self.noise_scheduler.add_noise(nactions, noise, timesteps)
        pred = self.model(noisy, timesteps, local_cond=None, global_cond=obs_cond)
        return F.mse_loss(pred, noise)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["square", "can", "tool_hang"], default="tool_hang")
    parser.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    parser.add_argument("--obs_norm", choices=["per_dim", "global_scalar"], default="per_dim")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--num_epochs", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = os.environ.get("RECAL_DP_ROOT", str(Path(__file__).resolve().parents[1]))
    ds_path = f"{root}/data/robomimic/datasets/{args.task}/{args.dtype}/low_dim.hdf5"
    out_dir = (
        args.output_dir
        or f"{root}/checkpoints/fair_vanilla_dp_{args.obs_norm}_{args.task}_{args.dtype}_seed{args.seed}"
    )
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(args.device)

    obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    dataset = RobomimicReplayLowdimDataset(
        dataset_path=ds_path,
        horizon=16,
        pad_before=1,
        pad_after=7,
        obs_keys=obs_keys,
        abs_action=False,
        seed=args.seed,
        val_ratio=0.02,
    )
    val_dataset = dataset.get_validation_dataset()
    obs_dim = int(dataset.replay_buffer["obs"].shape[-1])
    full_normalizer = dataset.get_normalizer()
    if args.obs_norm == "per_dim":
        full_normalizer["obs"] = SingleFieldLinearNormalizer.create_fit(
            dataset.replay_buffer["obs"][:, :obs_dim]
        )

    policy = FairVanillaDiffusionLowdimPolicy(
        obs_dim=obs_dim, action_dim=7, horizon=16, n_action_steps=8, n_obs_steps=2, num_inference_steps=16
    )
    policy.set_normalizer(full_normalizer)
    policy.to(device)
    n_params = sum(p.numel() for p in policy.model.parameters())
    print(
        f"[FairVanillaDP | {args.obs_norm}] {args.task}_{args.dtype} seed={args.seed} | params={n_params:,} | epochs={args.num_epochs}",
        flush=True,
    )

    ema_policy = copy.deepcopy(policy)
    ema = EMAModel(
        model=ema_policy, update_after_step=0, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999
    )
    train_loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=1, pin_memory=True
    )
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-6)
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=len(train_loader) * args.num_epochs,
    )

    log_path = os.path.join(out_dir, "train_fair_dp_log.jsonl")
    for epoch in range(1, args.num_epochs + 1):
        t0 = time.time()
        policy.train()
        tot = 0.0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            loss = policy.compute_loss(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            ema.step(policy)
            tot += loss.item()
        avg_tr = tot / max(1, len(train_loader))

        if epoch % 20 == 0 or epoch == 1 or epoch == args.num_epochs:
            ema_policy.eval()
            vl = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    vl += ema_policy.compute_loss(batch).item()
            avg_va = vl / max(1, len(val_loader))
            with open(log_path, "a") as lf:
                lf.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "train_loss": round(avg_tr, 6),
                            "val_loss": round(avg_va, 6),
                            "time_sec": round(time.time() - t0, 2),
                        }
                    )
                    + "\n"
                )
            print(
                f"[FairVanillaDP | {args.obs_norm}] Ep {epoch:4d}/{args.num_epochs} | tr={avg_tr:.5f} | va={avg_va:.5f}",
                flush=True,
            )

        if epoch % args.save_every == 0 or epoch == args.num_epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "obs_dim": obs_dim,
                    "obs_norm": args.obs_norm,
                    "n_params": n_params,
                    "args": vars(args),
                    "policy_state_dict": policy.state_dict(),
                    "ema_policy_state_dict": ema_policy.state_dict(),
                },
                os.path.join(out_dir, "latest.pt"),
            )


if __name__ == "__main__":
    main()
