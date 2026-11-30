#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
[Member C - Task C2, C3, C4]
Trains High-Level Memory-Augmented Stage & Progress Dual-Head Network (and Ablation 1 Single-Frame baseline).
Outputs validation Stage Classification Accuracy, 5x5 Confusion Matrix, and Progress MSE.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from hs_dp.models.high_level_stage_progress_net import StageProgressDataset, HighLevelStageProgressNet


def evaluate_model(model: HighLevelStageProgressNet, val_loader: DataLoader, device: torch.device):
    model.eval()
    conf_mat = np.zeros((5, 5), dtype=np.int64)
    prog_se_sum = 0.0
    total = 0

    with torch.no_grad():
        for batch in val_loader:
            obs_seq = batch["obs_seq"].to(device)
            mask = batch["completed_mask"].to(device)
            y_stage = batch["stage_id"].to(device)
            y_prog = batch["stage_progress"].to(device)

            logits, pred_prog = model(obs_seq, mask)
            preds = logits.argmax(dim=-1)
            prog_se_sum += torch.sum((pred_prog - y_prog) ** 2).item()
            total += len(y_stage)

            for t_s, p_s in zip(y_stage.cpu().numpy(), preds.cpu().numpy()):
                conf_mat[int(t_s), int(p_s)] += 1

    acc = float(np.trace(conf_mat)) / max(1, total)
    prog_mse = prog_se_sum / max(1, total)
    return acc, prog_mse, conf_mat


def train_one_variant(
    ds_path: str,
    out_dir: str,
    variant_name: str,
    use_memory: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
):
    train_ds = StageProgressDataset(
        ds_path, history_len=10, split="train", neg_aug_prob=0.15 if use_memory else 0.0
    )
    val_ds = StageProgressDataset(
        ds_path,
        history_len=10,
        split="val",
        neg_aug_prob=0.0,
        obs_mean=train_ds.obs_mean,
        obs_std=train_ds.obs_std,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=1)

    obs_dim = int(train_ds.obs_mean.shape[0])
    model = HighLevelStageProgressNet(obs_dim=obs_dim, num_stages=5, hidden_dim=128, num_layers=2, use_memory=use_memory)
    model.set_norm_stats(train_ds.obs_mean, train_ds.obs_std)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = -1.0
    best_metrics = {}
    ckpt_path = os.path.join(out_dir, f"{variant_name}_best.pt")

    for ep in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss, _ = model.compute_loss(batch, lambda_prog=2.0 if use_memory else 0.0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            val_acc, val_prog_mse, conf_mat = evaluate_model(model, val_loader, device)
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
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "use_memory": use_memory,
                    "obs_dim": obs_dim,
                    "metrics": best_metrics,
                }, ckpt_path)
            print(
                f"[{variant_name}] Epoch {ep:3d}/{epochs} | val_acc={val_acc*100:.2f}% | val_prog_mse={val_prog_mse:.4f}",
                flush=True,
            )

    return best_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["robomimic", "libero"], default="robomimic")
    parser.add_argument("--task", choices=["square", "can", "tool_hang"], default="square")
    parser.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    parser.add_argument("--libero_suite", default="libero_10")
    parser.add_argument("--libero_task_id", type=int, default=0)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    root = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))
    if args.benchmark == "libero":
        from hs_dp.env.libero_adapter import get_libero_task_info
        tinfo = get_libero_task_info(suite_name=args.libero_suite, task_id=args.libero_task_id)
        ds_path = args.dataset_path or tinfo["hdf5_path"]
        out_dir = args.output_dir or f"{root}/checkpoints/high_level_{args.libero_suite}_task{args.libero_task_id}"
        run_tag = f"{args.libero_suite}_task{args.libero_task_id} ({tinfo['task_name']})"
    else:
        ds_path = args.dataset_path or f"{root}/data/robomimic/datasets/{args.task}/{args.dtype}/low_dim.hdf5"
        out_dir = args.output_dir or f"{root}/checkpoints/high_level_{args.task}_{args.dtype}"
        run_tag = f"{args.task}_{args.dtype}"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(args.device)

    print(f"=== Training High-Level Models on {run_tag} (Device: {device}) ===")
    m_single = train_one_variant(
        ds_path, out_dir, "ablation1_single_frame", use_memory=False,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device
    )
    m_full = train_one_variant(
        ds_path, out_dir, "full_memory_dual_head", use_memory=True,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device
    )

    summary = {"task": args.task, "dtype": args.dtype, "single_frame": m_single, "full_memory_dual_head": m_full}
    with open(os.path.join(out_dir, "ablation1_high_level_report.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("=== High-Level Ablation 1 Summary ===")
    print(f"  Single-Frame Stage Acc : {m_single['val_stage_accuracy']*100:.2f}%")
    print(f"  History+Memory Acc     : {m_full['val_stage_accuracy']*100:.2f}% (Progress MSE: {m_full['val_progress_mse']:.4f})")


if __name__ == "__main__":
    main()
