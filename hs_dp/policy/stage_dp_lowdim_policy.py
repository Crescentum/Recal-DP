# -*- coding: utf-8 -*-
"""
[Member B - Task B2 & B3]
Low-Level Stage-Conditioned Diffusion Policy with:
  1. Stage Condition Dropout (p_drop = 0.1) during training
  2. Batched Classifier-Free Stage Guidance (CFSG) + DDIM fast sampling during inference
"""
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_lowdim_policy import BaseLowdimPolicy
from hs_dp.models.stage_conditioned_unet1d import StageConditionedUnet1D


class StageDiffusionUnetLowdimPolicy(BaseLowdimPolicy):
    def __init__(
        self,
        model: StageConditionedUnet1D,
        noise_scheduler: DDIMScheduler,
        horizon: int = 16,
        obs_dim: int = 23,
        action_dim: int = 7,
        n_action_steps: int = 8,
        n_obs_steps: int = 2,
        num_inference_steps: int = 16,
        stage_drop_prob: float = 0.1,
        guidance_scale: float = 1.0,
        oa_step_convention: bool = True,
    ):
        super().__init__()
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.num_inference_steps = num_inference_steps
        self.stage_drop_prob = stage_drop_prob
        self.guidance_scale = guidance_scale
        self.oa_step_convention = oa_step_convention

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    @torch.no_grad()
    def conditional_sample(
        self,
        obs_cond: torch.Tensor,
        stage_id: torch.Tensor,
        guidance_scale: Optional[float] = None,
        generator=None,
    ) -> torch.Tensor:
        """
        Batched DDIM / DDPM reverse denoising with Classifier-Free Stage Guidance (CFSG):
          \tilde{\epsilon}_\theta = \epsilon_\theta(A_t^k, k, O_t, \varnothing)
                                  + w * (\epsilon_\theta(A_t^k, k, O_t, s_t) - \epsilon_\theta(A_t^k, k, O_t, \varnothing))
        """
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

        null_stage = torch.full_like(stage_id, self.model.null_stage_id)

        for t in scheduler.timesteps:
            if abs(w - 1.0) < 1e-6:
                # Standard conditional diffusion (Ablation 2: w = 1.0)
                noise_pred = self.model(trajectory, t, obs_cond, stage_id)
            elif abs(w) < 1e-6:
                # Purely unconditional diffusion (w = 0.0)
                noise_pred = self.model(trajectory, t, obs_cond, null_stage)
            else:
                # Single-pass batched Classifier-Free Stage Guidance (2B forward pass)
                traj_2x = torch.cat([trajectory, trajectory], dim=0)
                obs_2x = torch.cat([obs_cond, obs_cond], dim=0)
                stage_2x = torch.cat([stage_id, null_stage], dim=0)
                eps_2x = self.model(traj_2x, t, obs_2x, stage_2x)
                eps_cond, eps_uncond = eps_2x.chunk(2, dim=0)
                noise_pred = eps_uncond + w * (eps_cond - eps_uncond)

            trajectory = scheduler.step(
                noise_pred, t, trajectory, generator=generator
            ).prev_sample

        return trajectory

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        stage_id: Optional[torch.Tensor] = None,
        guidance_scale: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Contract-2 Low-Level Inference API:
          obs_dict['obs']: (B, To, obs_dim)
          stage_id: (B,) int64 tensor in {0..K-1} (or inside obs_dict['stage_id'])
        """
        nobs = self.normalizer["obs"].normalize(obs_dict["obs"][..., :self.obs_dim])
        B, _, Do = nobs.shape
        To = self.n_obs_steps
        obs_cond = nobs[:, :To, :].reshape(B, To * Do)

        if stage_id is None:
            if "stage_id" in obs_dict:
                s_tensor = obs_dict["stage_id"]
                if s_tensor.dim() >= 2:
                    s_tensor = s_tensor[:, To - 1].view(B)
                stage_id = s_tensor.long().to(nobs.device)
            else:
                stage_id = torch.zeros(B, dtype=torch.long, device=nobs.device)
        else:
            stage_id = stage_id.long().view(B).to(nobs.device)

        nsample = self.conditional_sample(
            obs_cond=obs_cond,
            stage_id=stage_id,
            guidance_scale=guidance_scale,
        )
        action_pred = self.normalizer["action"].unnormalize(nsample)

        start = To - 1 if self.oa_step_convention else To
        end = start + self.n_action_steps
        action = action_pred[:, start:end]
        return {
            "action": action,
            "action_pred": action_pred,
        }

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Training loss with random Stage Condition Dropout (p_drop = 0.1 -> \varnothing).
        Expects batch['obs'] of shape (B, T, obs_dim) and batch['stage_id'] of shape (B, T, 1) or (B,).
        """
        raw_obs = batch["obs"][..., :self.obs_dim]
        nobs = self.normalizer["obs"].normalize(raw_obs)
        nactions = self.normalizer["action"].normalize(batch["action"])

        B = nactions.shape[0]
        To = self.n_obs_steps
        obs_cond = nobs[:, :To, :].reshape(B, -1)

        if "stage_id" in batch:
            s_raw = batch["stage_id"]
        else:
            # Extract stage_id appended at index self.obs_dim of batch['obs']
            s_raw = batch["obs"][..., self.obs_dim]

        if s_raw.dim() >= 2:
            stage_id = s_raw[:, To - 1].reshape(B).long()
        else:
            stage_id = s_raw.reshape(B).long()
        stage_id = torch.clamp(stage_id, 0, self.model.num_stages - 1)

        # Classifier-Free Stage Dropout: replace stage_id with null_stage_id with prob p_drop
        if self.training and self.stage_drop_prob > 0.0:
            drop_mask = torch.rand(B, device=stage_id.device) < self.stage_drop_prob
            stage_id = torch.where(
                drop_mask,
                torch.full_like(stage_id, self.model.null_stage_id),
                stage_id,
            )

        noise = torch.randn(nactions.shape, device=nactions.device, dtype=nactions.dtype)
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (B,),
            device=nactions.device,
        ).long()
        noisy_trajectory = self.noise_scheduler.add_noise(nactions, noise, timesteps)

        pred = self.model(noisy_trajectory, timesteps, obs_cond, stage_id)
        loss = F.mse_loss(pred, noise, reduction="none")
        loss = reduce(loss, "b ... -> b (...)", "mean")
        return loss.mean()
