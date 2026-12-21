#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vanilla Diffusion Policy (Baseline 1, To=2, Tp=16, Ta=8) for LIBERO-Long (libero_10).

Pure unconditional Diffusion Policy (NO stage embedding, NO CFSG, NO rollback) using:
  - diffusion_policy.model.diffusion.conditional_unet1d.ConditionalUnet1D
  - MultiViewVisualObsEncoder (ResNet-18 + GroupNorm + Spatial Softmax + CropRandomizer)
    for `--modality visual` (standard LIBERO protocol), or raw low-dim vector for `--modality lowdim`.
  - Periodic closed-loop rollout evaluation in live headless LIBERO OffScreenRenderEnv.
  - Saves ONLY the single best checkpoint (`best.pt`) by closed-loop success rate (+ `latest.pt`).
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import os
from pathlib import Path
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from diffusion_policy.model.common.lr_scheduler import get_scheduler
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.ema_model import EMAModel

from hs_dp.env.libero_adapter import (
    LiberoHSDPWrapper,
    LiberoMultimodalDataset,
    LiberoStageLowdimDataset,
    get_libero_task_info,
)
from hs_dp.models.visual_encoder import MultiViewVisualObsEncoder


class VanillaDiffusionPolicyLibero(nn.Module):
    """Standard Diffusion Policy (Chi et al., RSS 2023) without stage conditioning."""

    def __init__(
        self,
        modality: str,
        obs_dim: int,
        action_dim: int = 7,
        horizon: int = 16,
        n_obs_steps: int = 2,
        n_action_steps: int = 8,
        num_inference_steps: int = 16,
        obs_encoder: Optional[MultiViewVisualObsEncoder] = None,
        down_dims=(256, 512, 1024),
    ):
        super().__init__()
        self.modality = modality
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.n_obs_steps = int(n_obs_steps)
        self.n_action_steps = int(n_action_steps)
        self.num_inference_steps = int(num_inference_steps)

        self.obs_encoder = obs_encoder
        cond_dim = (obs_encoder.out_dim if modality == "visual" else self.obs_dim) * self.n_obs_steps

        self.model = ConditionalUnet1D(
            input_dim=self.action_dim,
            local_cond_dim=None,
            global_cond_dim=cond_dim,
            diffusion_step_embed_dim=256,
            down_dims=list(down_dims),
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
        self.normalizer = LinearNormalizer()

    def set_normalizer(self, normalizer: LinearNormalizer) -> None:
        self.normalizer.load_state_dict(normalizer.state_dict())

    def _encode_global_cond(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        To = self.n_obs_steps
        if self.modality == "visual":
            proprio_norm = self.normalizer["proprio"].normalize(batch["proprio"][:, :To])
            z = self.obs_encoder(
                {
                    "agentview_rgb": batch["agentview_rgb"][:, :To],
                    "eye_in_hand_rgb": batch["eye_in_hand_rgb"][:, :To],
                    "proprio": proprio_norm,
                }
            )  # (B, To, out_dim)
            return z.reshape(z.shape[0], -1)
        else:
            raw_obs = batch["obs"][:, :To, : self.obs_dim]
            nobs = self.normalizer["obs"].normalize(raw_obs)
            return nobs.reshape(nobs.shape[0], -1)

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        global_cond = self._encode_global_cond(batch)
        nactions = self.normalizer["action"].normalize(batch["action"])
        B = nactions.shape[0]
        device = nactions.device

        noise = torch.randn_like(nactions)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device
        ).long()
        noisy_actions = self.noise_scheduler.add_noise(nactions, noise, timesteps)
        pred = self.model(noisy_actions, timesteps, global_cond=global_cond)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        global_cond = self._encode_global_cond(obs_dict)
        B = global_cond.shape[0]
        device = global_cond.device
        dtype = global_cond.dtype

        traj = torch.randn((B, self.horizon, self.action_dim), device=device, dtype=dtype)
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=device)
        for t in self.noise_scheduler.timesteps:
            eps = self.model(traj, t.expand(B), global_cond=global_cond)
            traj = self.noise_scheduler.step(eps, t, traj).prev_sample

        action_pred = self.normalizer["action"].unnormalize(traj)
        start = self.n_obs_steps - 1
        end = start + self.n_action_steps
        return action_pred[:, start:end]


@torch.no_grad()
def eval_closed_loop(
    policy: VanillaDiffusionPolicyLibero,
    suite_name: str,
    task_id: int,
    modality: str,
    num_episodes: int,
    max_steps: int,
    device: torch.device,
    seed: int = 0,
) -> Dict:
    policy.eval()
    wrapper = LiberoHSDPWrapper(
        suite_name=suite_name,
        task_id=task_id,
        camera_size=128,
        use_camera_obs=(modality == "visual"),
        perturbation="none",
        seed=seed,
    )
    To = policy.n_obs_steps
    successes = 0
    subgoal_hits = []
    succ_steps = []

    for ep in range(num_episodes):
        low_obs, obs_dict = wrapper.reset(init_state_idx=ep)
        action_queue = deque()
        if modality == "visual":
            vis0 = wrapper.extract_visual_obs(obs_dict)
            ag_buf = deque([vis0["agentview_rgb"]] * To, maxlen=To)
            ey_buf = deque([vis0["eye_in_hand_rgb"]] * To, maxlen=To)
            pr_buf = deque([vis0["proprio"]] * To, maxlen=To)
        else:
            obs_buf = deque([low_obs] * To, maxlen=To)

        ep_ok = False
        max_sg = None
        for t in range(max_steps):
            if len(action_queue) == 0:
                if modality == "visual":
                    inp = {
                        "agentview_rgb": torch.from_numpy(np.stack(list(ag_buf), axis=0)).unsqueeze(0).to(device),
                        "eye_in_hand_rgb": torch.from_numpy(np.stack(list(ey_buf), axis=0)).unsqueeze(0).to(device),
                        "proprio": torch.from_numpy(np.stack(list(pr_buf), axis=0)).unsqueeze(0).to(device),
                    }
                else:
                    inp = {
                        "obs": torch.from_numpy(np.stack(list(obs_buf), axis=0)).unsqueeze(0).to(device)
                    }
                chunk = policy.predict_action(inp).squeeze(0).cpu().numpy()
                for a in chunk:
                    action_queue.append(a)

            act = action_queue.popleft()
            low_obs, _, done, info = wrapper.step(act)
            sg = info["bddl_subgoals"].astype(np.int32)
            max_sg = sg if max_sg is None else np.maximum(max_sg, sg)

            if modality == "visual":
                vis = wrapper.extract_visual_obs(info["obs_dict"])
                ag_buf.append(vis["agentview_rgb"])
                ey_buf.append(vis["eye_in_hand_rgb"])
                pr_buf.append(vis["proprio"])
            else:
                obs_buf.append(low_obs)

            if info["success"]:
                ep_ok = True
                succ_steps.append(t + 1)
                break
            if done:
                break

        successes += int(ep_ok)
        subgoal_hits.append(max_sg if max_sg is not None else np.zeros(1, dtype=np.int32))

    wrapper.close()
    return {
        "eval_episodes": num_episodes,
        "success_rate": round(successes / max(1, num_episodes), 4),
        "subgoal_rates": np.mean(np.stack(subgoal_hits, axis=0), axis=0).round(4).tolist(),
        "avg_steps_success": round(float(np.mean(succ_steps)), 1) if succ_steps else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Vanilla Diffusion Policy Baseline on LIBERO-Long.")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task_id", type=int, default=2)
    parser.add_argument("--modality", choices=["visual", "lowdim"], default="visual")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--num_epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--n_obs_steps", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--n_action_steps", type=int, default=8)
    parser.add_argument("--obs_feat_dim", type=int, default=256)
    parser.add_argument("--num_kp", type=int, default=32)
    parser.add_argument("--eval_every", type=int, default=50)
    parser.add_argument("--eval_episodes", type=int, default=20)
    parser.add_argument("--final_eval_episodes", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=520)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))
    tinfo = get_libero_task_info(args.suite, args.task_id)
    out_dir = Path(
        args.output_dir
        or f"{root}/checkpoints/baseline1_dp_{args.suite}_task{args.task_id}_{args.modality}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.modality == "visual":
        train_ds = LiberoMultimodalDataset(
            tinfo["hdf5_path"],
            horizon=args.horizon,
            n_obs_steps=args.n_obs_steps,
            pad_before=args.n_obs_steps - 1,
            pad_after=args.n_action_steps - 1,
            split="train",
            val_ratio=0.1,
            seed=args.seed,
        )
        val_ds = LiberoMultimodalDataset(
            tinfo["hdf5_path"],
            horizon=args.horizon,
            n_obs_steps=args.n_obs_steps,
            pad_before=args.n_obs_steps - 1,
            pad_after=args.n_action_steps - 1,
            split="val",
            val_ratio=0.1,
            seed=args.seed,
        )
        obs_enc = MultiViewVisualObsEncoder(
            camera_names=("agentview_rgb", "eye_in_hand_rgb"),
            proprio_dim=8,
            num_kp=args.num_kp,
            out_dim=args.obs_feat_dim,
            share_rgb_backbone=False,
            pretrained=False,
            use_group_norm=True,
            crop_size=(116, 116),
        )
        obs_dim = 8
    else:
        train_ds = LiberoStageLowdimDataset(
            tinfo["hdf5_path"],
            horizon=args.horizon,
            pad_before=args.n_obs_steps - 1,
            pad_after=args.n_action_steps - 1,
            split="train",
            val_ratio=0.1,
            seed=args.seed,
        )
        val_ds = LiberoStageLowdimDataset(
            tinfo["hdf5_path"],
            horizon=args.horizon,
            pad_before=args.n_obs_steps - 1,
            pad_after=args.n_action_steps - 1,
            split="val",
            val_ratio=0.1,
            seed=args.seed,
        )
        obs_enc = None
        obs_dim = train_ds.obs_dim

    policy = VanillaDiffusionPolicyLibero(
        modality=args.modality,
        obs_dim=obs_dim,
        action_dim=7,
        horizon=args.horizon,
        n_obs_steps=args.n_obs_steps,
        n_action_steps=args.n_action_steps,
        num_inference_steps=16,
        obs_encoder=obs_enc,
    )
    policy.set_normalizer(train_ds.get_normalizer())

    device = torch.device(args.device)
    policy.to(device)
    ema_policy = copy.deepcopy(policy)
    ema = EMAModel(model=ema_policy, update_after_step=0, inv_gamma=1.0, power=0.75, min_value=0.0, max_value=0.9999)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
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
    log_path = out_dir / "logs.jsonl"
    best_score = -1.0

    print(
        f"[LIBERO Baseline DP] Task {args.task_id}: {tinfo['task_name']} | "
        f"Modality={args.modality} | Epochs={args.num_epochs} | Device={device} | AMP={amp_dtype}",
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
        do_eval = (epoch % args.eval_every == 0) or (epoch == args.num_epochs)
        do_log = do_eval or (epoch % 10 == 0) or (epoch == 1)

        if do_log:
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
                "epoch_sec": round(time.time() - t0, 2),
            }

            if do_eval:
                n_ep = args.final_eval_episodes if epoch == args.num_epochs else args.eval_episodes
                ev = eval_closed_loop(
                    ema_policy,
                    suite_name=args.suite,
                    task_id=args.task_id,
                    modality=args.modality,
                    num_episodes=n_ep,
                    max_steps=args.max_steps,
                    device=device,
                    seed=args.seed,
                )
                rec.update(ev)
                ckpt_payload = {
                    "epoch": epoch,
                    "obs_dim": obs_dim,
                    "args": vars(args),
                    "task_info": {k: v for k, v in tinfo.items() if k != "init_states"},
                    "eval": ev,
                    "ema_policy_state_dict": ema_policy.state_dict(),
                }
                torch.save(ckpt_payload, out_dir / "latest.pt")
                if ev["success_rate"] >= best_score:
                    best_score = ev["success_rate"]
                    torch.save(ckpt_payload, out_dir / "best.pt")
                rec["best_success_rate"] = best_score
                print(
                    f"Epoch {epoch:4d}/{args.num_epochs} | train={avg_train_loss:.5f} | val={avg_val_loss:.5f} | "
                    f"test_sr={ev['success_rate']*100:.1f}% ({n_ep}ep, best={best_score*100:.1f}%) | "
                    f"subgoals={ev['subgoal_rates']}",
                    flush=True,
                )
            else:
                print(
                    f"Epoch {epoch:4d}/{args.num_epochs} | train={avg_train_loss:.5f} | val={avg_val_loss:.5f}",
                    flush=True,
                )

            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec) + "\n")

    print(f"[LIBERO Baseline DP] Done! Best closed-loop success rate = {best_score*100:.1f}% -> {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
