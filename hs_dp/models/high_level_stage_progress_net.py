# -*- coding: utf-8 -*-
"""
[Member C - Task C1, C2, C3, C5]
High-Level Memory-Augmented Stage & Self-Supervised Intra-Stage Progress Dual-Head Network.
Also includes Single-Frame Stage Classifier baseline for Ablation 1.
"""
from typing import Tuple, Optional
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class StageProgressDataset(Dataset):
    """
    Samples length-H temporal observation sequences Z_{t-H+1:t},
    completed stage binary memory mask M_t in {0, 1}^K,
    ground-truth stage_id s_t^* in {0..K-1}, and normalized intra-stage progress g_t^* in [0, 1].
    Includes 15% synthetic slip/failure negative samples (target progress g_neg^* = 0.0).
    """
    def __init__(
        self,
        hdf5_path: str,
        history_len: int = 10,
        num_stages: int = 5,
        split: str = "train",
        val_ratio: float = 0.1,
        neg_aug_prob: float = 0.15,
        mask_mode: str = "causal_lagged",  # "causal_lagged" | "none" | "lagged_1" | "leaky_unlagged"
        obs_mean: Optional[np.ndarray] = None,
        obs_std: Optional[np.ndarray] = None,
        seed: int = 42,
    ):
        super().__init__()
        self.history_len = history_len
        self.num_stages = num_stages
        self.split = split
        self.neg_aug_prob = neg_aug_prob if split == "train" else 0.0
        self.mask_mode = mask_mode

        self.trajectories = []
        self.index_map = []  # (traj_idx, t)

        with h5py.File(hdf5_path, "r") as f:
            demos = sorted(list(f["data"].keys()), key=lambda x: int(x.split("_")[1]))
            rng = np.random.RandomState(seed)
            perm = rng.permutation(len(demos))
            n_val = max(1, int(len(demos) * val_ratio))
            selected = perm[:n_val] if split == "val" else perm[n_val:]

            all_obs_list = []
            for d_idx in selected:
                ep = demos[d_idx]
                obs_grp = f["data"][ep]["obs"]
                if "lowdim_obs" in obs_grp:
                    obs_vec = obs_grp["lowdim_obs"][:].astype(np.float32)
                else:
                    obs_vec = np.concatenate([
                        obs_grp["object"][:],
                        obs_grp["robot0_eef_pos"][:],
                        obs_grp["robot0_eef_quat"][:],
                        obs_grp["robot0_gripper_qpos"][:],
                    ], axis=-1).astype(np.float32)  # (T, 23)
                stage_id = obs_grp["stage_id"][:].reshape(-1).astype(np.int64)
                stage_prog = obs_grp["stage_progress"][:].reshape(-1).astype(np.float32)

                t_idx = len(self.trajectories)
                self.trajectories.append({
                    "obs": obs_vec,
                    "stage_id": stage_id,
                    "stage_prog": stage_prog,
                })
                all_obs_list.append(obs_vec)
                for t in range(len(stage_id)):
                    self.index_map.append((t_idx, t))

        all_obs = np.concatenate(all_obs_list, axis=0)
        self.obs_mean = obs_mean if obs_mean is not None else all_obs.mean(axis=0)
        self.obs_std = obs_std if obs_std is not None else (all_obs.std(axis=0) + 1e-6)

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int):
        traj_idx, t = self.index_map[idx]
        traj = self.trajectories[traj_idx]
        obs_all = traj["obs"]
        s_all = traj["stage_id"]
        p_all = traj["stage_prog"]

        H = self.history_len
        start = max(0, t - H + 1)
        window = obs_all[start : t + 1]
        if len(window) < H:
            pad = np.repeat(window[:1], H - len(window), axis=0)
            window = np.concatenate([pad, window], axis=0)
        else:
            window = window.copy()

        target_stage = int(s_all[t])
        target_prog = float(p_all[t])

        completed_mask = np.zeros(self.num_stages, dtype=np.float32)
        if self.mask_mode == "none":
            pass
        elif self.mask_mode == "leaky_unlagged":
            # Naive unlagged M_t: leaks target_stage = sum(M_t) during training!
            if target_stage > 0:
                completed_mask[:target_stage] = 1.0
        elif self.mask_mode == "lagged_1":
            prior_stage = int(s_all[max(0, t - 1)])
            if prior_stage > 0:
                completed_mask[:prior_stage] = 1.0
            if self.split == "train":
                u = np.random.rand()
                if u < 0.35:
                    completed_mask[:] = 0.0
                elif u < 0.55 and prior_stage >= 1:
                    completed_mask[prior_stage - 1 :] = 0.0
        else:
            # Causal lagged stage mask M_{t-H} + Stochastic Mask Dropout (Ours)
            prior_stage = int(s_all[max(0, t - H)])
            if prior_stage > 0:
                completed_mask[:prior_stage] = 1.0
            if self.split == "train":
                u = np.random.rand()
                if u < 0.35:
                    completed_mask[:] = 0.0
                elif u < 0.55 and prior_stage >= 1:
                    completed_mask[prior_stage - 1 :] = 0.0

        is_neg = 0.0
        # Synthetic Slip / Failure Negative Sample Augmentation (15% during training on stages 1, 2, 3)
        if self.neg_aug_prob > 0.0 and target_stage in (1, 2, 3) and np.random.rand() < self.neg_aug_prob:
            completed_mask[:] = 0.0
            completed_mask[:target_stage] = 1.0
            earlier = np.where(s_all[: max(1, t)] == 0)[0]
            slip_idx = int(np.random.choice(earlier)) if len(earlier) > 0 else 0
            n_corrupt = min(H // 2, 3)
            window[-n_corrupt:] = obs_all[slip_idx] + np.random.normal(
                0, 0.003, size=(n_corrupt, obs_all.shape[-1])
            ).astype(np.float32)
            target_prog = 0.0  # Progress drops sharply to 0 upon slip!
            is_neg = 1.0

        norm_window = (window - self.obs_mean[None, :]) / self.obs_std[None, :]
        return {
            "obs_seq": torch.from_numpy(norm_window.astype(np.float32)),
            "completed_mask": torch.from_numpy(completed_mask),
            "stage_id": torch.tensor(target_stage, dtype=torch.long),
            "stage_progress": torch.tensor(target_prog, dtype=torch.float32),
            "is_neg": torch.tensor(is_neg, dtype=torch.float32),
        }


class HighLevelStageProgressNet(nn.Module):
    r"""
    Dual-Head Memory-Augmented High-Level Network:
      - Stage Classification Head: \hat{p}(s_t | Z_{t-H+1:t}, M_{t-H}) in \Delta^K
      - Self-Supervised Progress Head: \hat{g}_t in [0, 1]
    Supports full 2x2 decomposition via (use_gru, use_mask) while keeping legacy `use_memory` compatible.
    """
    def __init__(
        self,
        obs_dim: int = 23,
        num_stages: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 2,
        use_memory: bool = True,
        use_gru: Optional[bool] = None,
        use_mask: Optional[bool] = None,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_stages = num_stages
        self.hidden_dim = hidden_dim
        self.use_memory = bool(use_memory)
        self.use_gru = self.use_memory if use_gru is None else bool(use_gru)
        self.use_mask = self.use_memory if use_mask is None else bool(use_mask)

        self.frame_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.mask_encoder = nn.Sequential(
            nn.Linear(num_stages, hidden_dim // 2),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )

        fusion_dim = hidden_dim + (hidden_dim // 2)
        self.stage_head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_stages),
        )
        self.progress_head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        # Store normalization buffers inside model for self-contained online inference
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def set_norm_stats(self, mean: np.ndarray, std: np.ndarray):
        self.obs_mean.copy_(torch.from_numpy(mean.astype(np.float32)))
        self.obs_std.copy_(torch.from_numpy(std.astype(np.float32)))

    def forward(
        self,
        obs_seq: torch.Tensor,
        completed_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            obs_seq: (B, H, obs_dim) normalized observation sequence
            completed_mask: (B, K) binary mask of completed stages
        Returns:
            stage_logits: (B, K)
            pred_progress: (B,) in [0, 1]
        """
        if not self.use_gru:
            obs_seq = obs_seq[:, -1:, :]
        if not self.use_mask:
            completed_mask = torch.zeros_like(completed_mask)

        x = self.frame_encoder(obs_seq)  # (B, H, hidden_dim)
        gru_out, _ = self.gru(x)
        h_t = gru_out[:, -1, :]          # (B, hidden_dim)

        m_feat = self.mask_encoder(completed_mask)  # (B, hidden_dim // 2)
        fused = torch.cat([h_t, m_feat], dim=-1)

        stage_logits = self.stage_head(fused)
        pred_progress = self.progress_head(fused).squeeze(-1)
        return stage_logits, pred_progress

    def compute_loss(
        self,
        batch: dict,
        lambda_prog: float = 2.0,
    ) -> Tuple[torch.Tensor, dict]:
        stage_logits, pred_prog = self.forward(batch["obs_seq"], batch["completed_mask"])
        if "is_neg" in batch:
            is_pos = (1.0 - batch["is_neg"]).clamp(min=0.0)
            ce_per = F.cross_entropy(stage_logits, batch["stage_id"], reduction="none")
            loss_ce = (ce_per * is_pos).sum() / is_pos.sum().clamp(min=1.0)
        else:
            loss_ce = F.cross_entropy(stage_logits, batch["stage_id"])
        loss_prog = F.mse_loss(pred_prog, batch["stage_progress"])
        total_loss = loss_ce + lambda_prog * loss_prog
        acc = (stage_logits.argmax(dim=-1) == batch["stage_id"]).float().mean()
        return total_loss, {
            "loss": total_loss.item(),
            "loss_ce": loss_ce.item(),
            "loss_prog": loss_prog.item(),
            "stage_acc": acc.item(),
        }

    @torch.no_grad()
    def predict(
        self,
        raw_obs_seq: np.ndarray,
        completed_mask: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """
        Contract-2 High-Level Online Inference API:
          raw_obs_seq: (H, obs_dim) unnormalized numpy array
          completed_mask: (K,) binary numpy array
        Returns:
          stage_probs: (K,) numpy float32 array
          pred_progress: float in [0.0, 1.0]
        """
        self.eval()
        device = self.obs_mean.device
        obs_t = torch.from_numpy(raw_obs_seq.astype(np.float32)).to(device)
        if obs_t.dim() == 2:
            obs_t = obs_t.unsqueeze(0)
        norm_obs = (obs_t - self.obs_mean.view(1, 1, -1)) / self.obs_std.view(1, 1, -1)

        mask_t = torch.from_numpy(completed_mask.astype(np.float32)).to(device)
        if mask_t.dim() == 1:
            mask_t = mask_t.unsqueeze(0)

        logits, prog = self.forward(norm_obs, mask_t)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return probs, float(prog.item())

    @torch.no_grad()
    def predict_with_floor(
        self,
        raw_obs_seq: np.ndarray,
        completed_mask: np.ndarray,
        floor_mask: np.ndarray,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """Single-GRU dual-mask query returning (probs_active, raw_prog, probs_floor)."""
        self.eval()
        device = self.obs_mean.device
        obs_t = torch.from_numpy(raw_obs_seq.astype(np.float32)).to(device)
        if obs_t.dim() == 2:
            obs_t = obs_t.unsqueeze(0)
        norm_obs = (obs_t - self.obs_mean.view(1, 1, -1)) / self.obs_std.view(1, 1, -1)

        if not self.use_gru:
            norm_obs = norm_obs[:, -1:, :]
        if not self.use_mask:
            masks = torch.zeros((2, self.num_stages), dtype=torch.float32, device=device)
        else:
            masks = torch.from_numpy(
                np.stack([completed_mask, floor_mask], axis=0).astype(np.float32)
            ).to(device)

        x = self.frame_encoder(norm_obs)
        gru_out, _ = self.gru(x)
        h_t = gru_out[:, -1, :].expand(2, -1)
        m_feat = self.mask_encoder(masks)
        fused = torch.cat([h_t, m_feat], dim=-1)
        logits = self.stage_head(fused)
        prog = self.progress_head(fused[:1]).squeeze(-1)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        return probs[0], float(prog.item()), probs[1]
