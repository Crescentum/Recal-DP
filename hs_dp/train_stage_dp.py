#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[Member B - Task B2/B4/B5]
Standalone Training Script for Low-Level Stage-Conditioned Diffusion Policy (with 10% Null-Stage Dropout).
Trains on annotated Robomimic HDF5 (Square / Can, PH / MH) and saves EMA weights + normalizer.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from diffusion_policy.dataset.robomimic_replay_lowdim_dataset import RobomimicReplayLowdimDataset
from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler
from hs_dp.models.stage_conditioned_unet1d import StageConditionedUnet1D
from hs_dp.policy.stage_dp_lowdim_policy import StageDiffusionUnetLowdimPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["robomimic", "libero"], default="robomimic")
    parser.add_argument("--task", choices=["square", "can", "tool_hang"], default="square")
    parser.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    parser.add_argument("--libero_suite", default="libero_10")
    parser.add_argument("--libero_task_id", type=int, default=0)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--num_epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--stage_drop_prob", type=float, default=0.1)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    root = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))

    if args.benchmark == "libero":
        from hs_dp.env.libero_adapter import LiberoStageLowdimDataset, get_libero_task_info
        tinfo = get_libero_task_info(suite_name=args.libero_suite, task_id=args.libero_task_id)
        ds_path = args.dataset_path or tinfo["hdf5_path"]
        out_dir = args.output_dir or f"{root}/checkpoints/stage_dp_{args.libero_suite}_task{args.libero_task_id}"
        os.makedirs(out_dir, exist_ok=True)
        dataset = LiberoStageLowdimDataset(
            hdf5_path=ds_path, horizon=16, pad_before=1, pad_after=7, split="train", val_ratio=0.1, seed=args.seed
        )
        val_dataset = LiberoStageLowdimDataset(
            hdf5_path=ds_path, horizon=16, pad_before=1, pad_after=7, split="val", val_ratio=0.1, seed=args.seed
        )
        obs_dim = dataset.obs_dim
        full_normalizer = dataset.get_normalizer()
    else:
        ds_path = args.dataset_path or f"{root}/data/robomimic/datasets/{args.task}/{args.dtype}/low_dim.hdf5"
        out_dir = args.output_dir or f"{root}/checkpoints/stage_dp_{args.task}_{args.dtype}"
        os.makedirs(out_dir, exist_ok=True)
        obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "stage_id"]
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
        obs_dim = int(dataset.replay_buffer["obs"].shape[-1]) - 1
        full_normalizer = dataset.get_normalizer()
        raw_obs_all = dataset.replay_buffer["obs"][:, :obs_dim]
        obs_norm = SingleFieldLinearNormalizer.create_fit(raw_obs_all)
        full_normalizer["obs"] = obs_norm

    model = StageConditionedUnet1D(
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
    scheduler = DDIMScheduler(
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
        model=model,
        noise_scheduler=scheduler,
        horizon=16,
        obs_dim=obs_dim,
        action_dim=7,
        n_action_steps=8,
        n_obs_steps=2,
        num_inference_steps=16,
        stage_drop_prob=args.stage_drop_prob,
        guidance_scale=args.guidance_scale,
    )
    policy.set_normalizer(full_normalizer)
    device = torch.device(args.device)
    policy.to(device)

    ema_policy = copy.deepcopy(policy)
    ema = EMAModel(model=ema_policy, update_after_step=0, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999)

    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=1, pin_memory=True)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-6)
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=len(train_loader) * args.num_epochs,
    )

    log_path = os.path.join(out_dir, "train_stage_dp_log.jsonl")
    print(f"[Stage-DP] Training on {ds_path} | Epochs: {args.num_epochs} | Device: {device}", flush=True)

    for epoch in range(1, args.num_epochs + 1):
        t0 = time.time()
        policy.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            loss = policy.compute_loss(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            ema.step(policy)
            total_loss += loss.item()

        avg_train_loss = total_loss / max(1, len(train_loader))

        if epoch % 10 == 0 or epoch == 1 or epoch == args.num_epochs:
            ema_policy.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    val_loss += ema_policy.compute_loss(batch).item()
            avg_val_loss = val_loss / max(1, len(val_loader))
            rec = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 6),
                "val_loss": round(avg_val_loss, 6),
                "lr": optimizer.param_groups[0]["lr"],
                "time_sec": round(time.time() - t0, 2),
            }
            with open(log_path, "a") as lf:
                lf.write(json.dumps(rec) + "\n")
            print(f"Epoch {epoch:4d}/{args.num_epochs} | train_loss={avg_train_loss:.5f} | val_loss={avg_val_loss:.5f}", flush=True)

        if epoch % args.save_every == 0 or epoch == args.num_epochs:
            ckpt = {
                "epoch": epoch,
                "obs_dim": obs_dim,
                "args": vars(args),
                "policy_state_dict": policy.state_dict(),
                "ema_policy_state_dict": ema_policy.state_dict(),
            }
            torch.save(ckpt, os.path.join(out_dir, "latest.pt"))
            if epoch % (args.save_every * 2) == 0 or epoch == args.num_epochs:
                torch.save(ckpt, os.path.join(out_dir, f"epoch_{epoch:04d}.pt"))


if __name__ == "__main__":
    main()
