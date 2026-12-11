# -*- coding: utf-8 -*-
"""
Parameter- & Compute-Matched Continuous Progress / Time-Conditioned 1D Temporal U-Net.
Replaces discrete semantic stage_id in {0..K-1} with continuous scalar global progress p_t in [0, 1]
(normalized demonstration time t / (T - 1), zero stage boundaries), using a 6-feature Fourier basis
projected via Linear(6, 64, bias=False) (exact 384 weights matching nn.Embedding(6, 64)) plus an
identical 2-layer 64-D MLP and identical ConditionalUnet1D backbone.
"""
from __future__ import annotations

import math
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.policy.base_lowdim_policy import BaseLowdimPolicy


class ProgressConditionedUnet1D(nn.Module):
    """Parameter-matched twin of StageConditionedUnet1D conditioned on continuous scalar progress in [0, 1]."""

    def __init__(
        self,
        input_dim: int,
        obs_cond_dim: int,
        cond_emb_dim: int = 64,
        diffusion_step_embed_dim: int = 256,
        down_dims=(256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
        cond_predict_scale: bool = True,
    ):
        super().__init__()
        self.cond_emb_dim = int(cond_emb_dim)
        # 6 Fourier features -> 64 matches nn.Embedding(6, 64) weight count (384 params)
        self.prog_emb = nn.Linear(6, self.cond_emb_dim, bias=False)
        self.null_emb = nn.Parameter(torch.zeros(1, self.cond_emb_dim))
        self.prog_proj = nn.Sequential(
            nn.Linear(self.cond_emb_dim, self.cond_emb_dim),
            nn.Mish(),
            nn.Linear(self.cond_emb_dim, self.cond_emb_dim),
        )
        self.unet = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=obs_cond_dim + self.cond_emb_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale,
        )

    def _encode_progress(self, progress: torch.Tensor) -> torch.Tensor:
        """Encode scalar progress in [0, 1]; negative values (< 0) select the learned null token."""
        p = progress.float().view(-1, 1)
        is_null = p < 0.0
        p_clamped = torch.clamp(p, 0.0, 1.0)
        fourier = torch.cat(
            [
                p_clamped,
                torch.sin(math.pi * p_clamped),
                torch.cos(math.pi * p_clamped),
                torch.sin(2.0 * math.pi * p_clamped),
                torch.cos(2.0 * math.pi * p_clamped),
                torch.sin(4.0 * math.pi * p_clamped),
            ],
            dim=-1,
        )  # (B, 6)
        raw_feat = self.prog_emb(fourier)
        null_feat = self.null_emb.expand(p.shape[0], -1)
        feat = torch.where(is_null, null_feat, raw_feat)
        return self.prog_proj(feat)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        obs_cond: torch.Tensor,
        progress: torch.Tensor,
    ) -> torch.Tensor:
        p_feat = self._encode_progress(progress)
        global_cond = torch.cat([obs_cond, p_feat], dim=-1)
        return self.unet(sample, timestep, local_cond=None, global_cond=global_cond)


class ProgressDiffusionUnetLowdimPolicy(BaseLowdimPolicy):
    """Exact mirror of StageDiffusionUnetLowdimPolicy using continuous global progress p_t in [0, 1]."""

    def __init__(
        self,
        model: ProgressConditionedUnet1D,
        noise_scheduler: DDIMScheduler,
        horizon: int = 16,
        obs_dim: int = 23,
        action_dim: int = 7,
        n_action_steps: int = 8,
        n_obs_steps: int = 2,
        num_inference_steps: int = 16,
        cond_drop_prob: float = 0.1,
        oa_step_convention: bool = True,
    ):
        super().__init__()
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.horizon = int(horizon)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.n_action_steps = int(n_action_steps)
        self.n_obs_steps = int(n_obs_steps)
        self.num_inference_steps = int(num_inference_steps)
        self.cond_drop_prob = float(cond_drop_prob)
        self.oa_step_convention = bool(oa_step_convention)

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        progress: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        nobs = self.normalizer["obs"].normalize(obs_dict["obs"][..., : self.obs_dim])
        B, _, Do = nobs.shape
        To = self.n_obs_steps
        obs_cond = nobs[:, :To, :].reshape(B, To * Do)
        if progress is None:
            progress = torch.full((B,), -1.0, dtype=nobs.dtype, device=nobs.device)
        else:
            progress = progress.float().view(B).to(nobs.device)

        traj = torch.randn((B, self.horizon, self.action_dim), dtype=obs_cond.dtype, device=obs_cond.device)
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=obs_cond.device)
        for t in self.noise_scheduler.timesteps:
            eps = self.model(traj, t, obs_cond, progress)
            traj = self.noise_scheduler.step(eps, t, traj).prev_sample

        action_pred = self.normalizer["action"].unnormalize(traj)
        start = To - 1 if self.oa_step_convention else To
        end = start + self.n_action_steps
        return {"action": action_pred[:, start:end], "action_pred": action_pred}

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        raw_obs = batch["obs"][..., : self.obs_dim]
        nobs = self.normalizer["obs"].normalize(raw_obs)
        nactions = self.normalizer["action"].normalize(batch["action"])
        B = nactions.shape[0]
        To = self.n_obs_steps
        obs_cond = nobs[:, :To, :].reshape(B, -1)

        p_raw = batch["global_progress"]
        if p_raw.dim() >= 2:
            progress = p_raw[:, To - 1].reshape(B).float()
        else:
            progress = p_raw.reshape(B).float()
        progress = torch.clamp(progress, 0.0, 1.0)

        if self.training and self.cond_drop_prob > 0.0:
            drop_mask = torch.rand(B, device=progress.device) < self.cond_drop_prob
            progress = torch.where(drop_mask, torch.full_like(progress, -1.0), progress)

        noise = torch.randn_like(nactions)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B,), device=nactions.device).long()
        noisy_actions = self.noise_scheduler.add_noise(nactions, noise, timesteps)
        pred_noise = self.model(noisy_actions, timesteps, obs_cond, progress)
        return F.mse_loss(pred_noise, noise)


class GlobalProgressGRU(nn.Module):
    """Causal H=10 GRU predictor of scalar continuous normalized progress P_t in [0, 1] (zero stage labels)."""

    def __init__(self, obs_dim: int, hidden_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=0.1 if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def set_norm_stats(self, mean, std):
        self.obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.obs_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp(min=1e-5))

    def forward(self, obs_seq: torch.Tensor) -> torch.Tensor:
        x = (obs_seq - self.obs_mean) / self.obs_std
        z = self.obs_enc(x)
        h, _ = self.gru(z)
        return torch.sigmoid(self.head(h[:, -1, :])).squeeze(-1)

    @torch.no_grad()
    def predict(self, obs_seq_np) -> float:
        device = self.obs_mean.device
        x = torch.as_tensor(obs_seq_np, dtype=torch.float32, device=device).unsqueeze(0)
        return float(self.forward(x).item())
