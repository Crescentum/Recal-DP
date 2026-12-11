#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parameter- & Compute-Matched Continuous Progress / Time-Conditioned Diffusion Policy Trainer.
Mirrors hs_dp/train_stage_dp.py 1-to-1 (same 800 epochs, batch_size=256, lr=1e-4, EMA, cosine LR,
cond_drop_prob=0.10, DDIM 16 steps) using ONLY normalized demo time t / (T - 1) in [0, 1]
with ZERO discrete stage labels. Also trains a matched H=10 GlobalProgressGRU predictor.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import time
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from diffusion_policy.dataset.robomimic_replay_lowdim_dataset import RobomimicReplayLowdimDataset
from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler
from hs_dp.models.progress_conditioned_unet1d import (
    ProgressConditionedUnet1D,
    ProgressDiffusionUnetLowdimPolicy,
    GlobalProgressGRU,
)


class GlobalProgressWrapperDataset(Dataset):
    """Wraps RobomimicReplayLowdimDataset to attach pure normalized demo time t / (T - 1) per frame."""

    def __init__(self, base_ds: RobomimicReplayLowdimDataset):
        self.base_ds = base_ds
        rb = base_ds.replay_buffer
        ends = np.asarray(rb.episode_ends, dtype=np.int64)
        total = int(ends[-1])
        prog_arr = np.zeros((total,), dtype=np.float32)
        start = 0
        for end in ends:
            L = int(end - start)
            if L > 1:
                prog_arr[start:end] = np.linspace(0.0, 1.0, L, dtype=np.float32)
            else:
                prog_arr[start:end] = 1.0
            start = int(end)
        self.prog_arr = prog_arr
        self.indices = base_ds.sampler.indices

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx: int):
        item = self.base_ds[idx]
        buf_start, buf_end, sample_start, sample_end = self.indices[idx]
        H = item["obs"].shape[0]
        p_seq = np.zeros((H,), dtype=np.float32)
        seg = self.prog_arr[buf_start:buf_end]
        p_seq[sample_start:sample_end] = seg
        if sample_start > 0:
            p_seq[:sample_start] = seg[0]
        if sample_end < H:
            p_seq[sample_end:] = seg[-1]
        item["global_progress"] = torch.from_numpy(p_seq)
        return item


class GlobalProgressSeqDataset(Dataset):
    """H=10 causal sequence dataset predicting normalized demo time t / (T - 1) in [0, 1]."""

    def __init__(self, hdf5_path: str, history_len: int = 10, split: str = "train", seed: int = 42, obs_mean=None, obs_std=None):
        self.history_len = int(history_len)
        obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
        trajs = []
        with h5py.File(hdf5_path, "r") as f:
            demos = sorted(list(f["data"].keys()), key=lambda s: int(s.split("_")[-1]))
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(demos))
            n_val = max(1, int(0.1 * len(demos)))
            sel = perm[:n_val] if split == "val" else perm[n_val:]
            for idx in sel:
                grp = f["data"][demos[int(idx)]]["obs"]
                arr = np.concatenate([np.asarray(grp[k], dtype=np.float32) for k in obs_keys], axis=-1)
                T = arr.shape[0]
                p = np.linspace(0.0, 1.0, T, dtype=np.float32) if T > 1 else np.ones((1,), dtype=np.float32)
                trajs.append((arr, p))
        self.trajs = trajs
        self.index_map = []
        for ti, (arr, _) in enumerate(trajs):
            for t in range(arr.shape[0]):
                self.index_map.append((ti, t))
        if obs_mean is None or obs_std is None:
            all_obs = np.concatenate([a for a, _ in trajs], axis=0)
            self.obs_mean = all_obs.mean(axis=0).astype(np.float32)
            self.obs_std = np.maximum(all_obs.std(axis=0), 1e-5).astype(np.float32)
        else:
            self.obs_mean = obs_mean
            self.obs_std = obs_std

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int):
        ti, t = self.index_map[idx]
        arr, p = self.trajs[ti]
        s = max(0, t - self.history_len + 1)
        seq = arr[s : t + 1]
        if seq.shape[0] < self.history_len:
            pad = np.repeat(seq[:1], self.history_len - seq.shape[0], axis=0)
            seq = np.concatenate([pad, seq], axis=0)
        return {"obs_seq": torch.from_numpy(seq), "target": torch.tensor(float(p[t]), dtype=torch.float32)}


def train_progress_predictor(ds_path: str, out_dir: str, seed: int, device: torch.device, epochs: int = 40):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_ds = GlobalProgressSeqDataset(ds_path, history_len=10, split="train", seed=seed)
    va_ds = GlobalProgressSeqDataset(ds_path, history_len=10, split="val", seed=seed, obs_mean=tr_ds.obs_mean, obs_std=tr_ds.obs_std)
    tr_loader = DataLoader(tr_ds, batch_size=256, shuffle=True, num_workers=2)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=1)

    obs_dim = int(tr_ds.obs_mean.shape[0])
    net = GlobalProgressGRU(obs_dim=obs_dim, hidden_dim=128, num_layers=2).to(device)
    net.set_norm_stats(tr_ds.obs_mean, tr_ds.obs_std)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_mse = 1e9
    ckpt_path = os.path.join(out_dir, "global_progress_gru_best.pt")
    for ep in range(1, epochs + 1):
        net.train()
        for b in tr_loader:
            pred = net(b["obs_seq"].to(device))
            loss = F.mse_loss(pred, b["target"].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch.step()
        if ep % 5 == 0 or ep == epochs:
            net.eval()
            se, cnt = 0.0, 0
            with torch.no_grad():
                for b in va_loader:
                    pred = net(b["obs_seq"].to(device))
                    se += float(torch.sum((pred - b["target"].to(device)) ** 2).item())
                    cnt += len(pred)
            mse = se / max(1, cnt)
            if mse < best_mse:
                best_mse = mse
                torch.save({"model_state_dict": net.state_dict(), "obs_dim": obs_dim, "val_mse": round(mse, 6), "seed": seed}, ckpt_path)
            print(f"[GlobalProgressGRU] Ep {ep:2d}/{epochs} | val_mse={mse:.5f} (best={best_mse:.5f})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["square", "can", "tool_hang"], default="tool_hang")
    parser.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--num_epochs", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cond_drop_prob", type=float, default=0.1)
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))
    ds_path = args.dataset_path or f"{root}/data/robomimic/datasets/{args.task}/{args.dtype}/low_dim.hdf5"
    out_dir = args.output_dir or f"{root}/checkpoints/progress_dp_{args.task}_{args.dtype}_seed{args.seed}"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(args.device)

    # 1. Train matched GlobalProgressGRU (takes ~1 min)
    if not os.path.exists(os.path.join(out_dir, "global_progress_gru_best.pt")):
        train_progress_predictor(ds_path, out_dir, args.seed, device, epochs=40)

    # 2. Train parameter-matched ProgressConditionedUnet1D (exact 800 epochs matching Stage-DP)
    obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    base_ds = RobomimicReplayLowdimDataset(
        dataset_path=ds_path, horizon=16, pad_before=1, pad_after=7,
        obs_keys=obs_keys, abs_action=False, seed=args.seed, val_ratio=0.02,
    )
    base_val = base_ds.get_validation_dataset()
    obs_dim = int(base_ds.replay_buffer["obs"].shape[-1])
    full_normalizer = base_ds.get_normalizer()
    full_normalizer["obs"] = SingleFieldLinearNormalizer.create_fit(base_ds.replay_buffer["obs"][:, :obs_dim])

    train_ds = GlobalProgressWrapperDataset(base_ds)
    val_ds = GlobalProgressWrapperDataset(base_val)

    model = ProgressConditionedUnet1D(
        input_dim=7, obs_cond_dim=obs_dim * 2, cond_emb_dim=64,
        diffusion_step_embed_dim=256, down_dims=(256, 512, 1024),
        kernel_size=5, n_groups=8, cond_predict_scale=True,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Progress-DP] Task={args.task}_{args.dtype} seed={args.seed} | params={n_params:,} | epochs={args.num_epochs}", flush=True)

    scheduler = DDIMScheduler(
        num_train_timesteps=100, beta_start=0.0001, beta_end=0.02,
        beta_schedule="squaredcos_cap_v2", clip_sample=True,
        set_alpha_to_one=True, steps_offset=0, prediction_type="epsilon",
    )
    policy = ProgressDiffusionUnetLowdimPolicy(
        model=model, noise_scheduler=scheduler, horizon=16,
        obs_dim=obs_dim, action_dim=7, n_action_steps=8, n_obs_steps=2,
        num_inference_steps=16, cond_drop_prob=args.cond_drop_prob,
    )
    policy.set_normalizer(full_normalizer)
    policy.to(device)

    ema_policy = copy.deepcopy(policy)
    ema = EMAModel(model=ema_policy, update_after_step=0, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=1, pin_memory=True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-6)
    lr_scheduler = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=500, num_training_steps=len(train_loader) * args.num_epochs)

    log_path = os.path.join(out_dir, "train_progress_dp_log.jsonl")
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
        avg_train = total_loss / max(1, len(train_loader))

        if epoch % 20 == 0 or epoch == 1 or epoch == args.num_epochs:
            ema_policy.eval()
            vl = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    vl += ema_policy.compute_loss(batch).item()
            avg_val = vl / max(1, len(val_loader))
            rec = {"epoch": epoch, "train_loss": round(avg_train, 6), "val_loss": round(avg_val, 6), "time_sec": round(time.time() - t0, 2)}
            with open(log_path, "a") as lf:
                lf.write(json.dumps(rec) + "\n")
            print(f"[Progress-DP] Ep {epoch:4d}/{args.num_epochs} | train={avg_train:.5f} | val={avg_val:.5f}", flush=True)

        if epoch % args.save_every == 0 or epoch == args.num_epochs:
            ckpt = {
                "epoch": epoch,
                "obs_dim": obs_dim,
                "n_params": n_params,
                "args": vars(args),
                "policy_state_dict": policy.state_dict(),
                "ema_policy_state_dict": ema_policy.state_dict(),
            }
            torch.save(ckpt, os.path.join(out_dir, "latest.pt"))


if __name__ == "__main__":
    main()
