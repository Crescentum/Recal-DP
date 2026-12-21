# -*- coding: utf-8 -*-
"""Visual High-Level Memory-Augmented Stage & Self-Supervised Progress Dual-Head Network.

Implements Architecture Diagram Boxes 1 + 2 for multi-view RGB + proprioception:
  - MultiViewVisualObsEncoder (ResNet-18 + GroupNorm + Spatial Softmax + Proprio MLP)
  - H-step Temporal Buffer (H=10) + Semantic Stage Mask M_t in {0, 1}^K
  - 2-Layer Causal GRU (or Single-Frame MLP when use_memory=False for Ablation 1)
  - Stage Classification Head + Self-Supervised Intra-Stage Progress Head
  - VisualStageProgressDataset with 15% synthetic slip/regression negative augmentation
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from hs_dp.models.visual_encoder import MultiViewVisualObsEncoder


def _detect_visual_keys(obs_grp: h5py.Group) -> Tuple[str, str, List[str]]:
    """Auto-detect LIBERO vs Robomimic-Image camera & proprioception keys."""
    if "agentview_rgb" in obs_grp and "eye_in_hand_rgb" in obs_grp:
        return "agentview_rgb", "eye_in_hand_rgb", ["ee_pos", "ee_ori", "gripper_states"]
    elif "agentview_image" in obs_grp and "robot0_eye_in_hand_image" in obs_grp:
        return (
            "agentview_image",
            "robot0_eye_in_hand_image",
            ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"],
        )
    raise KeyError(f"Unsupported visual HDF5 obs keys: {sorted(obs_grp.keys())}")


class VisualStageProgressDataset(Dataset):
    """Lazily loads H-step dual-view RGB + proprio windows with 15% synthetic slip negatives."""

    def __init__(
        self,
        hdf5_path: str,
        history_len: int = 10,
        num_stages: int = 5,
        split: str = "train",
        val_ratio: float = 0.1,
        neg_aug_prob: float = 0.15,
        seed: int = 42,
        proprio_mean: Optional[np.ndarray] = None,
        proprio_std: Optional[np.ndarray] = None,
    ):
        self.hdf5_path = str(hdf5_path)
        self.history_len = int(history_len)
        self.num_stages = int(num_stages)
        self.neg_aug_prob = float(neg_aug_prob) if split == "train" else 0.0
        self._h5: Optional[h5py.File] = None

        self.trajectories: List[Dict] = []
        self.index_map: List[Tuple[int, int]] = []
        all_proprio = []

        with h5py.File(self.hdf5_path, "r") as f:
            all_keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(all_keys))
            n_val = max(1, int(round(len(all_keys) * val_ratio)))
            val_set = set(perm[:n_val].tolist())
            use_keys = [
                k for i, k in enumerate(all_keys)
                if (i in val_set if split == "val" else i not in val_set)
            ]

            first_obs = f["data"][use_keys[0]]["obs"]
            self.ag_key, self.ey_key, self.proprio_keys = _detect_visual_keys(first_obs)
            self.image_hw = tuple(first_obs[self.ag_key].shape[1:3])

            for dk in use_keys:
                obs_grp = f["data"][dk]["obs"]
                proprio = np.concatenate(
                    [obs_grp[k][:].astype(np.float32) for k in self.proprio_keys], axis=-1
                )
                stage_id = obs_grp["stage_id"][:].reshape(-1).astype(np.int64)
                stage_prog = obs_grp["stage_progress"][:].reshape(-1).astype(np.float32)
                t_idx = len(self.trajectories)
                self.trajectories.append(
                    {
                        "demo_key": dk,
                        "length": len(stage_id),
                        "proprio": proprio,
                        "stage_id": stage_id,
                        "stage_prog": stage_prog,
                    }
                )
                all_proprio.append(proprio)
                for t in range(len(stage_id)):
                    self.index_map.append((t_idx, t))

        all_p = np.concatenate(all_proprio, axis=0)
        self.proprio_dim = int(all_p.shape[-1])
        self.proprio_mean = proprio_mean if proprio_mean is not None else all_p.mean(axis=0)
        self.proprio_std = proprio_std if proprio_std is not None else (all_p.std(axis=0) + 1e-6)

    def _get_h5(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.hdf5_path, "r", swmr=True)
        return self._h5

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        traj_idx, t = self.index_map[idx]
        traj = self.trajectories[traj_idx]
        H = self.history_len
        T = traj["length"]
        s_all = traj["stage_id"]
        p_all = traj["stage_prog"]

        frame_idxs = np.clip(np.arange(t - H + 1, t + 1), 0, T - 1)
        cur_stage = int(s_all[t])
        cur_prog = float(p_all[t])

        # Causal lagged stage mask M_{t-H} + stochastic mask dropout (prevents exposure bias)
        prior_stage = int(s_all[max(0, t - H)])
        completed_mask = np.zeros(self.num_stages, dtype=np.float32)
        if prior_stage > 0:
            completed_mask[:prior_stage] = 1.0
        if self.neg_aug_prob > 0.0:
            u = np.random.rand()
            if u < 0.35:
                completed_mask[:] = 0.0
            elif u < 0.55 and prior_stage >= 1:
                completed_mask[prior_stage - 1 :] = 0.0

        is_neg = 0.0
        # 15% synthetic slip/regression negative augmentation:
        # splice later tail with earlier stage frames (visual slip/drop) and set target progress = 0.0
        if self.neg_aug_prob > 0.0 and cur_stage >= 1 and np.random.rand() < self.neg_aug_prob:
            completed_mask[:] = 0.0
            completed_mask[:cur_stage] = 1.0
            earlier = np.where(s_all[: max(1, t)] < cur_stage)[0]
            if len(earlier) > 0:
                slip_idx = int(np.random.choice(earlier))
                n_corrupt = min(H // 2, np.random.randint(2, max(3, H // 2 + 1)))
                frame_idxs = frame_idxs.copy()
                frame_idxs[-n_corrupt:] = slip_idx
                cur_prog = 0.0
                is_neg = 1.0

        h5f = self._get_h5()
        obs_grp = h5f["data"][traj["demo_key"]]["obs"]
        uniq_f, inv_f = np.unique(frame_idxs, return_inverse=True)
        ag = np.transpose(obs_grp[self.ag_key][uniq_f][inv_f], (0, 3, 1, 2)).astype(np.float32) / 255.0
        ey = np.transpose(obs_grp[self.ey_key][uniq_f][inv_f], (0, 3, 1, 2)).astype(np.float32) / 255.0
        proprio_win = traj["proprio"][frame_idxs]

        return {
            "agentview_rgb": torch.from_numpy(ag),
            "eye_in_hand_rgb": torch.from_numpy(ey),
            "proprio": torch.from_numpy(proprio_win),
            "completed_mask": torch.from_numpy(completed_mask),
            "stage_id": torch.tensor(cur_stage, dtype=torch.long),
            "stage_progress": torch.tensor(cur_prog, dtype=torch.float32),
            "is_neg": torch.tensor(is_neg, dtype=torch.float32),
        }


class VisualHighLevelStageProgressNet(nn.Module):
    """Multi-View Visual High-Level Stage + Self-Supervised Progress Dual-Head Network."""

    def __init__(
        self,
        proprio_dim: int = 8,
        num_stages: int = 5,
        obs_feat_dim: int = 256,
        num_kp: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 2,
        use_memory: bool = True,
        pretrained_vision: bool = False,
        share_rgb_backbone: bool = False,
        crop_size: Optional[Tuple[int, int]] = (116, 116),
    ):
        super().__init__()
        self.proprio_dim = int(proprio_dim)
        self.num_stages = int(num_stages)
        self.use_memory = bool(use_memory)

        self.register_buffer("proprio_mean", torch.zeros(self.proprio_dim))
        self.register_buffer("proprio_std", torch.ones(self.proprio_dim))

        self.obs_encoder = MultiViewVisualObsEncoder(
            camera_names=("agentview_rgb", "eye_in_hand_rgb"),
            proprio_dim=self.proprio_dim,
            num_kp=num_kp,
            out_dim=obs_feat_dim,
            share_rgb_backbone=share_rgb_backbone,
            pretrained=pretrained_vision,
            use_group_norm=True,
            crop_size=crop_size,
        )

        if self.use_memory:
            self.temporal_backbone = nn.GRU(
                input_size=obs_feat_dim + self.num_stages,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.1 if num_layers > 1 else 0.0,
            )
        else:
            # Ablation 1 (Visual Single-Frame Classifier): ignores temporal history & stage mask
            self.single_frame_mlp = nn.Sequential(
                nn.Linear(obs_feat_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )

        self.stage_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, self.num_stages),
        )
        self.progress_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def set_norm_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.proprio_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.proprio_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def forward(
        self,
        agentview_rgb: torch.Tensor,
        eye_in_hand_rgb: torch.Tensor,
        proprio: torch.Tensor,
        completed_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Normalize proprioception
        p_norm = (proprio - self.proprio_mean) / self.proprio_std

        if self.use_memory:
            z_seq = self.obs_encoder(
                {
                    "agentview_rgb": agentview_rgb,
                    "eye_in_hand_rgb": eye_in_hand_rgb,
                    "proprio": p_norm,
                }
            )  # (B, H, obs_feat_dim)
            B, H, _ = z_seq.shape
            mask_seq = completed_mask.unsqueeze(1).expand(B, H, self.num_stages)
            gru_in = torch.cat([z_seq, mask_seq], dim=-1)
            out, _ = self.temporal_backbone(gru_in)
            h_t = out[:, -1, :]
        else:
            # Only encode the latest frame (saves 10x compute for single-frame ablation)
            z_last = self.obs_encoder(
                {
                    "agentview_rgb": agentview_rgb[:, -1],
                    "eye_in_hand_rgb": eye_in_hand_rgb[:, -1],
                    "proprio": p_norm[:, -1],
                }
            )
            h_t = self.single_frame_mlp(z_last)

        stage_logits = self.stage_head(h_t)
        pred_progress = self.progress_head(h_t).squeeze(-1)
        return stage_logits, pred_progress

    def compute_loss(
        self, batch: Dict[str, torch.Tensor], lambda_prog: float = 2.0
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        stage_logits, pred_prog = self.forward(
            batch["agentview_rgb"],
            batch["eye_in_hand_rgb"],
            batch["proprio"],
            batch["completed_mask"],
        )
        # Only compute CE loss on non-negative samples; MSE progress loss on ALL samples (incl. synthetic slip=0)
        is_pos = (1.0 - batch["is_neg"]).clamp(min=0.0)
        ce_per = F.cross_entropy(stage_logits, batch["stage_id"], reduction="none")
        ce_loss = (ce_per * is_pos).sum() / is_pos.sum().clamp(min=1.0)
        prog_loss = F.mse_loss(pred_prog, batch["stage_progress"])
        total_loss = ce_loss + lambda_prog * prog_loss

        with torch.no_grad():
            acc = (stage_logits.argmax(dim=-1) == batch["stage_id"]).float().mean().item()
        return total_loss, {
            "loss": float(total_loss.item()),
            "ce_loss": float(ce_loss.item()),
            "prog_mse": float(prog_loss.item()),
            "stage_acc": float(acc),
        }

    @torch.no_grad()
    def predict(
        self,
        agentview_seq: np.ndarray,
        eye_seq: np.ndarray,
        proprio_seq: np.ndarray,
        completed_mask: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Online single-step inference for VisualHierarchicalController.

        Inputs:
          agentview_seq : (H, 3, H_img, W_img) float32 in [0, 1]
          eye_seq       : (H, 3, H_img, W_img) float32 in [0, 1]
          proprio_seq   : (H, D_p) float32
          completed_mask: (K,) float32
        """
        self.eval()
        device = next(self.parameters()).device
        ag_t = torch.from_numpy(agentview_seq).unsqueeze(0).to(device=device, dtype=torch.float32)
        ey_t = torch.from_numpy(eye_seq).unsqueeze(0).to(device=device, dtype=torch.float32)
        pr_t = torch.from_numpy(proprio_seq).unsqueeze(0).to(device=device, dtype=torch.float32)
        mk_t = torch.from_numpy(completed_mask).unsqueeze(0).to(device=device, dtype=torch.float32)
        logits, prog = self.forward(ag_t, ey_t, pr_t, mk_t)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return probs, float(prog.item())

    @torch.no_grad()
    def predict_with_floor(
        self,
        agentview_seq: np.ndarray,
        eye_seq: np.ndarray,
        proprio_seq: np.ndarray,
        completed_mask: np.ndarray,
        floor_mask: np.ndarray,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """Single-ResNet-pass dual-mask query returning (probs_active, raw_prog, probs_floor)."""
        self.eval()
        device = next(self.parameters()).device
        ag_t = torch.from_numpy(agentview_seq).unsqueeze(0).to(device=device, dtype=torch.float32)
        ey_t = torch.from_numpy(eye_seq).unsqueeze(0).to(device=device, dtype=torch.float32)
        pr_t = torch.from_numpy(proprio_seq).unsqueeze(0).to(device=device, dtype=torch.float32)
        p_norm = (pr_t - self.proprio_mean) / self.proprio_std

        if self.use_memory:
            z_seq = self.obs_encoder(
                {"agentview_rgb": ag_t, "eye_in_hand_rgb": ey_t, "proprio": p_norm}
            )  # (1, H, D) — ResNet-18 runs only ONCE!
            _, H, D = z_seq.shape
            masks = torch.from_numpy(
                np.stack([completed_mask, floor_mask], axis=0).astype(np.float32)
            ).to(device)
            mask_seq = masks.unsqueeze(1).expand(2, H, self.num_stages)
            gru_in = torch.cat([z_seq.expand(2, H, D), mask_seq], dim=-1)
            out, _ = self.temporal_backbone(gru_in)
            h_t = out[:, -1, :]
        else:
            z_last = self.obs_encoder(
                {"agentview_rgb": ag_t[:, -1], "eye_in_hand_rgb": ey_t[:, -1], "proprio": p_norm[:, -1]}
            )
            h_t = self.single_frame_mlp(z_last).expand(2, -1)

        logits = self.stage_head(h_t)
        prog = self.progress_head(h_t[:1]).squeeze(-1)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        return probs[0], float(prog.item()), probs[1]
