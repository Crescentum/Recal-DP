#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trainer for Visual High-Level Memory-Augmented Stage & Progress Dual-Head Network.

Supports LIBERO-Long (`--benchmark libero --libero_task_id <0..9>`) and Robomimic-Image
(`--benchmark robomimic --task square --dtype ph`). Trains both Ablation 1 (Single-Frame)
and Full Memory-Augmented Dual-Head (H=10 + Stage Mask + 15% Slip Augmentation).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from hs_dp.models.high_level_visual_net import (
    VisualHighLevelStageProgressNet,
    VisualStageProgressDataset,
)


@torch.no_grad()
def evaluate_visual_model(model: VisualHighLevelStageProgressNet, val_loader: DataLoader, device: torch.device):
    model.eval()
    correct, total = 0, 0
    mse_sum = 0.0
    conf_mat = np.zeros((model.num_stages, model.num_stages), dtype=np.int64)
    for batch in val_loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        logits, pred_prog = model(
            batch["agentview_rgb"],
            batch["eye_in_hand_rgb"],
            batch["proprio"],
            batch["completed_mask"],
        )
        preds = logits.argmax(dim=-1)
        gt = batch["stage_id"]
        correct += int((preds == gt).sum().item())
        total += int(gt.numel())
        mse_sum += float(((pred_prog - batch["stage_progress"]) ** 2).sum().item())
        for g, p in zip(gt.cpu().numpy(), preds.cpu().numpy()):
            conf_mat[int(g), int(p)] += 1
    return correct / max(1, total), mse_sum / max(1, total), conf_mat


def train_variant(
    ds_path: str,
    out_dir: str,
    variant_name: str,
    use_memory: bool,
    args,
    device: torch.device,
):
    train_ds = VisualStageProgressDataset(
        ds_path,
        history_len=args.history_len,
        split="train",
        neg_aug_prob=0.15 if use_memory else 0.0,
        seed=args.seed,
    )
    val_ds = VisualStageProgressDataset(
        ds_path,
        history_len=args.history_len,
        split="val",
        neg_aug_prob=0.0,
        seed=args.seed,
        proprio_mean=train_ds.proprio_mean,
        proprio_std=train_ds.proprio_std,
    )

    img_h, img_w = train_ds.image_hw
    crop_size = (int(round(img_h * 0.9)), int(round(img_w * 0.9)))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = VisualHighLevelStageProgressNet(
        proprio_dim=train_ds.proprio_dim,
        num_stages=5,
        obs_feat_dim=args.obs_feat_dim,
        num_kp=args.num_kp,
        hidden_dim=128,
        num_layers=2,
        use_memory=use_memory,
        pretrained_vision=args.pretrained_vision,
        share_rgb_backbone=args.share_rgb_backbone,
        crop_size=crop_size,
    )
    model.set_norm_stats(train_ds.proprio_mean, train_ds.proprio_std)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_acc = -1.0
    best_metrics = {}
    ckpt_path = os.path.join(out_dir, f"{variant_name}_best.pt")

    for ep in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                # Fairly train BOTH stage and progress heads (lambda_prog=2.0) for all variants
                loss, _ = model.compute_loss(batch, lambda_prog=2.0)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        if ep % 2 == 0 or ep == 1 or ep == args.epochs:
            val_acc, val_prog_mse, conf_mat = evaluate_visual_model(model, val_loader, device)
            if val_acc > best_acc:
                best_acc = val_acc
                best_metrics = {
                    "variant": variant_name,
                    "use_memory": use_memory,
                    "best_epoch": ep,
                    "val_stage_accuracy": round(val_acc, 4),
                    "val_progress_mse": round(val_prog_mse, 5),
                    "confusion_matrix": conf_mat.tolist(),
                }
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "use_memory": use_memory,
                        "proprio_dim": train_ds.proprio_dim,
                        "crop_size": crop_size,
                        "args": vars(args),
                        "metrics": best_metrics,
                    },
                    ckpt_path,
                )
            print(
                f"[{variant_name}] Epoch {ep:3d}/{args.epochs} | val_acc={val_acc*100:.2f}% | val_prog_mse={val_prog_mse:.4f}",
                flush=True,
            )
    return best_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["libero", "robomimic"], default="libero")
    parser.add_argument("--libero_suite", default="libero_10")
    parser.add_argument("--libero_task_id", type=int, default=2)
    parser.add_argument("--task", choices=["square", "can"], default="square")
    parser.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--history_len", type=int, default=10)
    parser.add_argument("--obs_feat_dim", type=int, default=256)
    parser.add_argument("--num_kp", type=int, default=32)
    parser.add_argument("--pretrained_vision", action="store_true")
    parser.add_argument("--share_rgb_backbone", action="store_true")
    parser.add_argument("--skip_ablation1", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    root = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))
    if args.benchmark == "libero":
        from hs_dp.env.libero_adapter import get_libero_task_info
        tinfo = get_libero_task_info(args.libero_suite, args.libero_task_id)
        ds_path = args.dataset_path or tinfo["hdf5_path"]
        out_dir = args.output_dir or f"{root}/checkpoints/visual_high_level_{args.libero_suite}_task{args.libero_task_id}"
        tag = f"{args.libero_suite}_task{args.libero_task_id}"
    else:
        ds_path = args.dataset_path or f"{root}/data/robomimic/datasets/{args.task}/{args.dtype}/image.hdf5"
        out_dir = args.output_dir or f"{root}/checkpoints/visual_high_level_{args.task}_{args.dtype}"
        tag = f"{args.task}_{args.dtype}"

    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(args.device)
    print(f"=== Visual High-Level Training on {tag} ({ds_path}) | Device: {device} ===", flush=True)

    summary = {"benchmark": args.benchmark, "tag": tag}
    if not args.skip_ablation1:
        summary["single_frame"] = train_variant(ds_path, out_dir, "visual_ablation1_single_frame", False, args, device)
    summary["full_memory_dual_head"] = train_variant(ds_path, out_dir, "visual_full_memory_dual_head", True, args, device)
    with open(os.path.join(out_dir, "visual_high_level_report.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("=== Visual High-Level Training Complete ===", flush=True)


if __name__ == "__main__":
    main()
