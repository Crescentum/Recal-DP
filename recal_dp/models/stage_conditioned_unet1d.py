# -*- coding: utf-8 -*-
"""
[Member B - Task B1]
Stage-Conditioned 1D Temporal U-Net with FiLM Stage Modulation & Null-Stage Token for CFSG.
"""

import torch
import torch.nn as nn
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D


class StageConditionedUnet1D(nn.Module):
    """
    Wraps ConditionalUnet1D by embedding discrete stage_id in {0, ..., K-1}
    (plus index K as the null token \varnothing for Classifier-Free Stage Guidance)
    and concatenating the projected stage embedding into global_cond for FiLM modulation.
    """

    def __init__(
        self,
        input_dim: int,
        obs_cond_dim: int,
        num_stages: int = 5,
        stage_emb_dim: int = 64,
        diffusion_step_embed_dim: int = 256,
        down_dims=(256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
        cond_predict_scale: bool = True,
    ):
        super().__init__()
        self.num_stages = num_stages
        self.null_stage_id = num_stages  # Index K represents \varnothing
        self.stage_emb_dim = stage_emb_dim

        self.stage_emb = nn.Embedding(num_stages + 1, stage_emb_dim)
        self.stage_proj = nn.Sequential(
            nn.Linear(stage_emb_dim, stage_emb_dim),
            nn.Mish(),
            nn.Linear(stage_emb_dim, stage_emb_dim),
        )

        self.unet = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=obs_cond_dim + stage_emb_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale,
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        obs_cond: torch.Tensor,
        stage_id: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            sample: (B, T, input_dim) noisy action trajectory A_t^k
            timestep: (B,) or scalar int diffusion step k
            obs_cond: (B, obs_cond_dim) flattened observation window O_t
            stage_id: (B,) int64 tensor in {0, ..., num_stages}, where num_stages == \varnothing
        Returns:
            pred_noise: (B, T, input_dim)
        """
        stage_id = stage_id.long().view(-1)
        s_feat = self.stage_proj(self.stage_emb(stage_id))
        global_cond = torch.cat([obs_cond, s_feat], dim=-1)
        return self.unet(sample, timestep, local_cond=None, global_cond=global_cond)
