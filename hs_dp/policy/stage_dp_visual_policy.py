# -*- coding: utf-8 -*-
"""Low-Level Visual Stage-Conditioned Diffusion Policy with Classifier-Free Stage Guidance (CFSG).

Combines:
  - MultiViewVisualObsEncoder (ResNet-18 + GroupNorm + Spatial Softmax + Proprio MLP)
  - StageConditionedUnet1D    (Stage Embedding incl. null token + FiLM 1D Temporal U-Net)
  - DDIMScheduler             (16-step single-pass 2B-batched CFSG extrapolation)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from hs_dp.models.stage_conditioned_unet1d import StageConditionedUnet1D
from hs_dp.models.visual_encoder import MultiViewVisualObsEncoder


class StageDiffusionUnetVisualPolicy(nn.Module):
    """End-to-end Multi-View RGB + Proprio Stage-Conditioned Diffusion Policy with CFSG."""

    def __init__(
        self,
        obs_encoder: MultiViewVisualObsEncoder,
        model: StageConditionedUnet1D,
        noise_scheduler: DDIMScheduler,
        horizon: int = 16,
        action_dim: int = 7,
        n_action_steps: int = 8,
        n_obs_steps: int = 2,
        num_inference_steps: int = 16,
        stage_drop_prob: float = 0.1,
        guidance_scale: float = 1.0,
        oa_step_convention: bool = True,
    ):
        super().__init__()
        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()

        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self.n_action_steps = int(n_action_steps)
        self.n_obs_steps = int(n_obs_steps)
        self.num_inference_steps = int(num_inference_steps)
        self.stage_drop_prob = float(stage_drop_prob)
        self.guidance_scale = float(guidance_scale)
        self.oa_step_convention = bool(oa_step_convention)
        self.null_stage_id = self.model.null_stage_id

    def set_normalizer(self, normalizer: LinearNormalizer) -> None:
        self.normalizer.load_state_dict(normalizer.state_dict())

    def _encode_obs(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode first `To` visual + proprio frames -> global obs_cond (B, To * out_dim)."""
        To = self.n_obs_steps
        proprio_raw = obs_dict["proprio"][:, :To]
        proprio_norm = self.normalizer["proprio"].normalize(proprio_raw)

        enc_in = {"proprio": proprio_norm}
        for cam in self.obs_encoder.camera_names:
            enc_in[cam] = obs_dict[cam][:, :To]

        z = self.obs_encoder(enc_in)  # (B, To, out_dim)
        return z.reshape(z.shape[0], -1)

    def conditional_sample_cfsg(
        self,
        obs_cond: torch.Tensor,
        stage_id: torch.Tensor,
        guidance_scale: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Single-pass 2B-batched DDIM sampling with Classifier-Free Stage Guidance."""
        B = obs_cond.shape[0]
        device = obs_cond.device
        dtype = obs_cond.dtype
        w = self.guidance_scale if guidance_scale is None else float(guidance_scale)

        trajectory = torch.randn(
            size=(B, self.horizon, self.action_dim),
            dtype=dtype,
            device=device,
            generator=generator,
        )

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)

        use_cfsg = abs(w - 1.0) > 1e-6
        if use_cfsg:
            null_stage = torch.full_like(stage_id, self.null_stage_id)
            obs_cond_2b = torch.cat([obs_cond, obs_cond], dim=0)
            stage_2b = torch.cat([stage_id, null_stage], dim=0)

        for t in scheduler.timesteps:
            if use_cfsg:
                traj_2b = torch.cat([trajectory, trajectory], dim=0)
                t_2b = t.expand(2 * B)
                eps_2b = self.model(traj_2b, t_2b, obs_cond=obs_cond_2b, stage_id=stage_2b)
                eps_cond, eps_uncond = eps_2b.chunk(2, dim=0)
                model_out = eps_uncond + w * (eps_cond - eps_uncond)
            else:
                model_out = self.model(trajectory, t.expand(B), obs_cond=obs_cond, stage_id=stage_id)

            trajectory = scheduler.step(model_out, t, trajectory, generator=generator).prev_sample

        return trajectory

    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        stage_id: torch.Tensor,
        guidance_scale: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        obs_cond = self._encode_obs(obs_dict)
        nsample = self.conditional_sample_cfsg(
            obs_cond=obs_cond,
            stage_id=stage_id.to(device=obs_cond.device, dtype=torch.long),
            guidance_scale=guidance_scale,
        )
        action_pred = self.normalizer["action"].unnormalize(nsample)
        start = self.n_obs_steps - 1 if self.oa_step_convention else self.n_obs_steps
        end = start + self.n_action_steps
        return {
            "action": action_pred[:, start:end],
            "action_pred": action_pred,
        }

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """End-to-end diffusion MSE loss with Classifier-Free Stage Dropout (p_drop=0.1)."""
        obs_cond = self._encode_obs(batch)
        nactions = self.normalizer["action"].normalize(batch["action"])
        B = nactions.shape[0]
        device = nactions.device

        # Active stage at current observation index (To - 1)
        stage_seq = batch["stage_id"]
        stage_idx = self.n_obs_steps - 1 if self.oa_step_convention else 0
        stage_id = (
            stage_seq[:, stage_idx].long()
            if stage_seq.ndim == 2
            else stage_seq.long()
        )

        # Classifier-Free Stage Dropout during training
        if self.training and self.stage_drop_prob > 0.0:
            drop_mask = torch.rand(B, device=device) < self.stage_drop_prob
            stage_id = torch.where(
                drop_mask,
                torch.full_like(stage_id, self.null_stage_id),
                stage_id,
            )

        noise = torch.randn_like(nactions)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device
        ).long()
        noisy_actions = self.noise_scheduler.add_noise(nactions, noise, timesteps)

        pred = self.model(noisy_actions, timesteps, obs_cond=obs_cond, stage_id=stage_id)
        pred_type = self.noise_scheduler.config.prediction_type
        target = noise if pred_type == "epsilon" else nactions
        return F.mse_loss(pred, target)
