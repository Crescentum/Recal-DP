# -*- coding: utf-8 -*-
"""Multi-View Visual & Proprioceptive Observation Encoder for Recal-DP.

Implements:
  - CropRandomizer          : Random spatial crop during training, deterministic center crop at eval.
  - replace_bn_with_gn      : Replaces BatchNorm2d with GroupNorm (essential for Diffusion Policy + EMA stability).
  - SpatialSoftmax          : Differentiable 2D spatial expected-coordinate pooling preserving object/EEF geometry.
  - ResNet18SpatialEncoder  : ResNet-18 (with GroupNorm) + 1x1 keypoint proj + SpatialSoftmax.
  - MultiViewVisualObsEncoder: Encodes multiple RGB camera views (e.g. agentview + eye_in_hand)
                               fused with proprioception via MLP -> unified observation feature z_t.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


def replace_bn_with_gn(module: nn.Module, features_per_group: int = 16) -> nn.Module:
    """Recursively replace all BatchNorm2d layers with GroupNorm (Diffusion Policy standard)."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            num_channels = child.num_features
            num_groups = max(1, num_channels // features_per_group)
            while num_channels % num_groups != 0 and num_groups > 1:
                num_groups -= 1
            setattr(module, name, nn.GroupNorm(num_groups=num_groups, num_channels=num_channels))
        else:
            replace_bn_with_gn(child, features_per_group=features_per_group)
    return module


class CropRandomizer(nn.Module):
    """Randomly crops (C, H, W) images to (C, crop_h, crop_w) during train; center-crops at eval."""

    def __init__(self, crop_height: int = 116, crop_width: int = 116):
        super().__init__()
        self.crop_height = int(crop_height)
        self.crop_width = int(crop_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, H, W)
        N, C, H, W = x.shape
        ch = min(self.crop_height, H)
        cw = min(self.crop_width, W)
        if ch == H and cw == W:
            return x
        if self.training:
            max_h = H - ch
            max_w = W - cw
            # Vectorized per-sample random crop via affine grid or simple per-batch/per-sample indexing
            top = torch.randint(0, max_h + 1, (N,), device=x.device)
            left = torch.randint(0, max_w + 1, (N,), device=x.device)
            h_grid = top[:, None] + torch.arange(ch, device=x.device)[None, :]  # (N, ch)
            w_grid = left[:, None] + torch.arange(cw, device=x.device)[None, :]  # (N, cw)
            b_idx = torch.arange(N, device=x.device)[:, None, None]
            # Gather (N, C, ch, cw)
            x_nhwc = x.permute(0, 2, 3, 1)  # (N, H, W, C)
            cropped = x_nhwc[b_idx, h_grid[:, :, None], w_grid[:, None, :]]  # (N, ch, cw, C)
            return cropped.permute(0, 3, 1, 2).contiguous()
        else:
            top = (H - ch) // 2
            left = (W - cw) // 2
            return x[:, :, top : top + ch, left : left + cw]


class SpatialSoftmax(nn.Module):
    """Differentiable 2D Spatial Softmax extracting (x, y) expected keypoints in [-1, 1]^2."""

    def __init__(
        self,
        in_channels: int = 512,
        num_kp: int = 64,
        temperature: float = 1.0,
        learnable_temperature: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_kp = num_kp
        self.conv_kp = (
            nn.Conv2d(in_channels, num_kp, kernel_size=1) if num_kp != in_channels else nn.Identity()
        )
        if learnable_temperature:
            self.log_temp = nn.Parameter(torch.log(torch.tensor(float(temperature))))
        else:
            self.register_buffer("log_temp", torch.log(torch.tensor(float(temperature))))

    @property
    def output_dim(self) -> int:
        return 2 * self.num_kp

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (N, C, H, W)
        x = self.conv_kp(feat)  # (N, K, H, W)
        N, K, H, W = x.shape
        temp = torch.exp(self.log_temp).clamp(min=1e-3, max=100.0)
        attn = F.softmax(x.reshape(N, K, H * W) / temp, dim=-1)  # (N, K, H*W)

        pos_y = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype)
        pos_x = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype)
        grid_y, grid_x = torch.meshgrid(pos_y, pos_x, indexing="ij")
        grid_x = grid_x.reshape(1, 1, H * W)
        grid_y = grid_y.reshape(1, 1, H * W)

        expected_x = torch.sum(attn * grid_x, dim=-1)  # (N, K)
        expected_y = torch.sum(attn * grid_y, dim=-1)  # (N, K)
        return torch.cat([expected_x, expected_y], dim=-1)  # (N, 2*K)


class ResNet18SpatialEncoder(nn.Module):
    """ResNet-18 backbone (with GroupNorm) + SpatialSoftmax -> 2*num_kp geometric features."""

    def __init__(
        self,
        num_kp: int = 64,
        pretrained: bool = False,
        use_group_norm: bool = True,
        crop_size: Optional[Tuple[int, int]] = None,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        # Drop avgpool & fc -> keep conv1..layer4 outputting (N, 512, H/32, W/32)
        # For 84x84 or 128x128 inputs, stride-2 in layer4 leaves 3x3 or 4x4 spatial grid
        self.stem_and_layers = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        if use_group_norm:
            replace_bn_with_gn(self.stem_and_layers, features_per_group=16)

        if freeze_backbone:
            for p in self.stem_and_layers.parameters():
                p.requires_grad = False

        self.cropper = CropRandomizer(crop_size[0], crop_size[1]) if crop_size is not None else nn.Identity()
        self.spatial_softmax = SpatialSoftmax(in_channels=512, num_kp=num_kp)

        # Standard ImageNet mean/std buffers (for float [0, 1] RGB input)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @property
    def output_dim(self) -> int:
        return self.spatial_softmax.output_dim

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: (N, 3, H, W) float in [0, 1]
        x = self.cropper(img)
        x = (x - self.img_mean) / self.img_std
        feat = self.stem_and_layers(x)
        return self.spatial_softmax(feat)


class MultiViewVisualObsEncoder(nn.Module):
    """Fuses multi-view RGB cameras + robot proprioception into a unified feature vector z_t.

    Supports both single-step inputs (B, C, H, W) / (B, D_p) and temporal windows
    (B, T, C, H, W) / (B, T, D_p), outputting (B, out_dim) or (B, T, out_dim).
    """

    def __init__(
        self,
        camera_names: Tuple[str, ...] = ("agentview_rgb", "eye_in_hand_rgb"),
        proprio_dim: int = 8,
        num_kp: int = 64,
        out_dim: int = 256,
        share_rgb_backbone: bool = False,
        pretrained: bool = False,
        use_group_norm: bool = True,
        crop_size: Optional[Tuple[int, int]] = (116, 116),
    ):
        super().__init__()
        self.camera_names = tuple(camera_names)
        self.proprio_dim = int(proprio_dim)
        self.out_dim = int(out_dim)
        self.share_rgb_backbone = share_rgb_backbone

        if share_rgb_backbone:
            shared = ResNet18SpatialEncoder(
                num_kp=num_kp,
                pretrained=pretrained,
                use_group_norm=use_group_norm,
                crop_size=crop_size,
            )
            self.rgb_encoders = nn.ModuleDict({cam: shared for cam in self.camera_names})
        else:
            self.rgb_encoders = nn.ModuleDict(
                {
                    cam: ResNet18SpatialEncoder(
                        num_kp=num_kp,
                        pretrained=pretrained,
                        use_group_norm=use_group_norm,
                        crop_size=crop_size,
                    )
                    for cam in self.camera_names
                }
            )

        self.proprio_mlp = nn.Sequential(
            nn.Linear(self.proprio_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        fused_in = len(self.camera_names) * (2 * num_kp) + 64
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fused_in, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        obs_dict must contain each key in `self.camera_names` with shape (B, 3, H, W)
        or (B, T, 3, H, W), plus `"proprio"` with shape (B, D_p) or (B, T, D_p).
        """
        proprio = obs_dict["proprio"]
        is_seq = proprio.ndim == 3
        if is_seq:
            B, T, Dp = proprio.shape
            proprio_flat = proprio.reshape(B * T, Dp)
        else:
            B, Dp = proprio.shape
            T = 1
            proprio_flat = proprio

        feats: List[torch.Tensor] = []
        for cam in self.camera_names:
            img = obs_dict[cam]
            if img.ndim == 5:
                img_flat = img.reshape(B * T, img.shape[2], img.shape[3], img.shape[4])
            else:
                img_flat = img
            feats.append(self.rgb_encoders[cam](img_flat))

        feats.append(self.proprio_mlp(proprio_flat))
        fused = self.fusion_mlp(torch.cat(feats, dim=-1))

        if is_seq:
            return fused.reshape(B, T, self.out_dim)
        return fused
