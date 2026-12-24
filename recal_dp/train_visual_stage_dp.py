#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trainer for Visual Low-Level Stage-Conditioned Diffusion Policy (ResNet-18 + Spatial Softmax + CFSG)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusion_policy.model.common.lr_scheduler import get_scheduler
from diffusion_policy.model.diffusion.ema_model import EMAModel
from torch.utils.data import DataLoader

from recal_dp.env.libero_adapter import LiberoMultimodalDataset, get_libero_task_info
from recal_dp.models.stage_conditioned_unet1d import StageConditionedUnet1D
from recal_dp.models.visual_encoder import MultiViewVisualObsEncoder
from recal_dp.policy.stage_dp_visual_policy import StageDiffusionUnetVisualPolicy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["libero"], default="libero")
    parser.add_argument("--libero_suite", default="libero_10")
    parser.add_argument("--libero_task_id", type=int, default=2)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--num_epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--obs_feat_dim", type=int, default=256)
    parser.add_argument("--num_kp", type=int, default=32)
    parser.add_argument("--stage_drop_prob", type=float, default=0.1)
    parser.add_argument("--guidance_scale", type=float, default=1.5)
    parser.add_argument("--pretrained_vision", action="store_true")
    parser.add_argument("--share_rgb_backbone", action="store_true")
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    root = os.environ.get("RECAL_DP_ROOT", str(Path(__file__).resolve().parents[1]))
    tinfo = get_libero_task_info(args.libero_suite, args.libero_task_id)
    ds_path = args.dataset_path or tinfo["hdf5_path"]
    out_dir = (
        args.output_dir or f"{root}/checkpoints/visual_stage_dp_{args.libero_suite}_task{args.libero_task_id}"
    )
    os.makedirs(out_dir, exist_ok=True)

    train_ds = LiberoMultimodalDataset(
        ds_path,
        horizon=16,
        n_obs_steps=2,
        pad_before=1,
        pad_after=7,
        split="train",
        val_ratio=0.1,
        seed=args.seed,
    )
    val_ds = LiberoMultimodalDataset(
        ds_path,
        horizon=16,
        n_obs_steps=2,
        pad_before=1,
        pad_after=7,
        split="val",
        val_ratio=0.1,
        seed=args.seed,
    )
    normalizer = train_ds.get_normalizer()

    obs_encoder = MultiViewVisualObsEncoder(
        camera_names=("agentview_rgb", "eye_in_hand_rgb"),
        proprio_dim=8,
        num_kp=args.num_kp,
        out_dim=args.obs_feat_dim,
        share_rgb_backbone=args.share_rgb_backbone,
        pretrained=args.pretrained_vision,
        use_group_norm=True,
        crop_size=(116, 116),
    )
    unet = StageConditionedUnet1D(
        input_dim=7,
        obs_cond_dim=args.obs_feat_dim * 2,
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
    policy = StageDiffusionUnetVisualPolicy(
        obs_encoder=obs_encoder,
        model=unet,
        noise_scheduler=scheduler,
        horizon=16,
        action_dim=7,
        n_action_steps=8,
        n_obs_steps=2,
        num_inference_steps=16,
        stage_drop_prob=args.stage_drop_prob,
        guidance_scale=args.guidance_scale,
    )
    policy.set_normalizer(normalizer)

    device = torch.device(args.device)
    policy.to(device)
    ema_policy = copy.deepcopy(policy)
    ema = EMAModel(
        model=ema_policy, update_after_step=0, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-6)
    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=min(500, len(train_loader) * 2),
        num_training_steps=len(train_loader) * args.num_epochs,
    )

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    log_path = os.path.join(out_dir, "train_visual_stage_dp_log.jsonl")
    print(
        f"[Visual Stage-DP] Training on {tinfo['task_name']} | Epochs={args.num_epochs} | Device={device} | AMP={amp_dtype}",
        flush=True,
    )

    for epoch in range(1, args.num_epochs + 1):
        t0 = time.time()
        policy.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                loss = policy.compute_loss(batch)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()
            ema.step(policy)
            total_loss += float(loss.item())

        avg_train_loss = total_loss / max(1, len(train_loader))
        if epoch % 5 == 0 or epoch == 1 or epoch == args.num_epochs:
            ema_policy.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        val_loss += float(ema_policy.compute_loss(batch).item())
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
            print(
                f"Epoch {epoch:4d}/{args.num_epochs} | train_loss={avg_train_loss:.5f} | val_loss={avg_val_loss:.5f}",
                flush=True,
            )

        if epoch % args.save_every == 0 or epoch == args.num_epochs:
            ckpt = {
                "epoch": epoch,
                "args": vars(args),
                "policy_state_dict": policy.state_dict(),
                "ema_policy_state_dict": ema_policy.state_dict(),
            }
            torch.save(ckpt, os.path.join(out_dir, "latest.pt"))


if __name__ == "__main__":
    main()
