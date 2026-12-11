#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trains High-Level Stage & Progress Dual-Head Networks with full 5-way decomposition:
  1. ablation1_single_frame : H=1, no mask (M=0) — fairly trained with lambda_prog=2.0
  2. ablation_gru_only      : H=10 GRU, no mask (M=0)
  3. ablation_mask_only     : H=1 Single-Frame + 1-step lagged mask M_{t-1} + dropout
  4. ablation_leaky_unlagged: H=10 GRU + unlagged M_t (no lag, no mask dropout)
  5. full_memory_dual_head  : H=10 GRU + Causal Lagged Mask M_{t-H} + dropout + 15% slip negs (Ours)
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
    use_gru: bool,
    use_mask: bool,
    mask_mode: str,
    neg_aug_prob: float,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = StageProgressDataset(
        ds_path,
        history_len=10,
        split="train",
        neg_aug_prob=neg_aug_prob,
        mask_mode=mask_mode,
        seed=seed,
    )
    val_ds = StageProgressDataset(
        ds_path,
        history_len=10,
        split="val",
        neg_aug_prob=0.0,
        mask_mode=mask_mode,
        obs_mean=train_ds.obs_mean,
        obs_std=train_ds.obs_std,
        seed=seed,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=1)

    obs_dim = int(train_ds.obs_mean.shape[0])
    use_memory = bool(use_gru and use_mask)
    model = HighLevelStageProgressNet(
        obs_dim=obs_dim,
        num_stages=5,
        hidden_dim=128,
        num_layers=2,
        use_memory=use_memory,
        use_gru=use_gru,
        use_mask=use_mask,
    )
    model.set_norm_stats(train_ds.obs_mean, train_ds.obs_std)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1e9
    best_metrics = {}
    ckpt_path = os.path.join(out_dir, f"{variant_name}_best.pt")

    for ep in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            # Fairly train BOTH stage and progress heads (lambda_prog=2.0) across EVERY variant!
            loss, _ = model.compute_loss(batch, lambda_prog=2.0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            val_acc, val_prog_mse, conf_mat = evaluate_model(model, val_loader, device)
            score = val_acc - 0.25 * val_prog_mse
            if score > best_score:
                best_score = score
                best_metrics = {
                    "variant": variant_name,
                    "use_memory": use_memory,
                    "use_gru": use_gru,
                    "use_mask": use_mask,
                    "mask_mode": mask_mode,
                    "seed": seed,
                    "best_epoch": ep,
                    "val_stage_accuracy": round(val_acc, 4),
                    "val_progress_mse": round(val_prog_mse, 5),
                    "confusion_matrix": conf_mat.tolist(),
                }
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "use_memory": use_memory,
                    "use_gru": use_gru,
                    "use_mask": use_mask,
                    "mask_mode": mask_mode,
                    "obs_dim": obs_dim,
                    "seed": seed,
                    "metrics": best_metrics,
                }, ckpt_path)
            print(
                f"[{variant_name}] Epoch {ep:3d}/{epochs} | val_acc={val_acc*100:.2f}% | val_prog_mse={val_prog_mse:.5f}",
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_full_5way", action="store_true", help="Train all 5 decomposition variants.")
    parser.add_argument("--only_full", action="store_true", help="Train only full_memory_dual_head (for multi-seed).")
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

    print(f"=== Training High-Level Models on {run_tag} (seed={args.seed}, Device={device}) ===")
    if args.only_full:
        variants = [("full_memory_dual_head", True, True, "causal_lagged", 0.15)]
    elif args.run_full_5way:
        variants = [
            ("ablation1_single_frame", False, False, "none", 0.0),
            ("ablation_gru_only", True, False, "none", 0.15),
            ("ablation_mask_only", False, True, "lagged_1", 0.15),
            ("ablation_leaky_unlagged", True, True, "leaky_unlagged", 0.0),
            ("full_memory_dual_head", True, True, "causal_lagged", 0.15),
        ]
    else:
        variants = [
            ("ablation1_single_frame", False, False, "none", 0.0),
            ("full_memory_dual_head", True, True, "causal_lagged", 0.15),
        ]

    summary = {"task": args.task, "dtype": args.dtype, "seed": args.seed}
    for vname, use_gru, use_mask, mmode, neg_p in variants:
        m = train_one_variant(
            ds_path, out_dir, vname,
            use_gru=use_gru, use_mask=use_mask, mask_mode=mmode, neg_aug_prob=neg_p,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed, device=device,
        )
        key = "single_frame" if vname == "ablation1_single_frame" else vname
        summary[key] = m

    report_name = "ablation_5way_high_level_report.json" if args.run_full_5way else "ablation1_high_level_report.json"
    with open(os.path.join(out_dir, report_name), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"=== Saved High-Level Report -> {os.path.join(out_dir, report_name)} ===")


if __name__ == "__main__":
    main()
