# -*- coding: utf-8 -*-
"""Lightweight Action-Conditioned Multi-Horizon Forward World Model for Failure Detection.

Predicts k-step future exteroceptive (object state or dual-view SpatialSoftmax visual keypoints)
and proprioceptive state deltas from short observation history and commanded actions:
    (v_{t-k-1}, v_{t-k}, p_{t-k-1}, p_{t-k}, a_{t-k:t-1}) -> (delta_v_t, logvar_v_t, delta_p_t, logvar_p_t)
for k in {1, 4, 8}.

At closed-loop inference step t (strictly causal, zero future leakage):
  - Evaluates backward-verified dynamics surprise between newly observed (v_t, p_t)
    and the world model's k-step prediction made from cached (v_{t-k}, p_{t-k}) and
    commanded actions a_{t-k:t-1}.
  - Explicitly separates exteroceptive-only surprise (wm_exo_*, wm_wrist_*) from
    joint surprise (wm_full_*) so physical object drops can be audited independently
    of any proprioceptive action-override mismatch.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResidualMLPHead(nn.Module):
    """3-layer LayerNorm-SiLU residual MLP outputting (mu_exo, logvar_exo, mu_prop, logvar_prop)."""

    def __init__(
        self,
        in_dim: int,
        exo_dim: int,
        prop_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.exo_dim = int(exo_dim)
        self.prop_dim = int(prop_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.exo_out = nn.Linear(hidden_dim, 2 * self.exo_dim)
        self.prop_out = nn.Linear(hidden_dim, 2 * self.prop_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        h = F.silu(h + self.block1(h))
        h = F.silu(h + self.block2(h))
        exo_raw = self.exo_out(h)
        prop_raw = self.prop_out(h)
        mu_exo, lv_exo = exo_raw.chunk(2, dim=-1)
        mu_prop, lv_prop = prop_raw.chunk(2, dim=-1)
        lv_exo = lv_exo.clamp(min=-2.0, max=2.0)
        lv_prop = lv_prop.clamp(min=-2.0, max=2.0)
        return mu_exo, lv_exo, mu_prop, lv_prop


class ActionConditionedWorldModel(nn.Module):
    """Multi-horizon heteroscedastic forward dynamics model (k in {1, 4, 8})."""

    def __init__(
        self,
        exo_dim: int,
        prop_dim: int,
        action_dim: int = 7,
        horizons: Sequence[int] = (1, 4, 8),
        hidden_dim: int = 256,
        dropout: float = 0.05,
        wrist_slice: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()
        self.exo_dim = int(exo_dim)
        self.prop_dim = int(prop_dim)
        self.action_dim = int(action_dim)
        self.horizons = tuple(int(k) for k in horizons)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.wrist_slice = tuple(wrist_slice) if wrist_slice is not None else None

        # Per-dimension normalization buffers (populated before training via set_stats)
        self.register_buffer("exo_mean", torch.zeros(self.exo_dim))
        self.register_buffer("exo_std", torch.ones(self.exo_dim))
        self.register_buffer("prop_mean", torch.zeros(self.prop_dim))
        self.register_buffer("prop_std", torch.ones(self.prop_dim))
        self.register_buffer("act_mean", torch.zeros(self.action_dim))
        self.register_buffer("act_std", torch.ones(self.action_dim))

        # Per-horizon delta scale buffers
        for k in self.horizons:
            self.register_buffer(f"d_exo_std_{k}", torch.ones(self.exo_dim))
            self.register_buffer(f"d_prop_std_{k}", torch.ones(self.prop_dim))

        # Input per horizon k: [v_{t-k-1}, v_{t-k}, v_{t-k}-v_{t-k-1}, p_{t-k-1}, p_{t-k}, p_{t-k}-p_{t-k-1}, a_{t-k:t-1}]
        base_in = 3 * self.exo_dim + 3 * self.prop_dim
        self.heads = nn.ModuleDict(
            {
                str(k): _ResidualMLPHead(
                    in_dim=base_in + k * self.action_dim,
                    exo_dim=self.exo_dim,
                    prop_dim=self.prop_dim,
                    hidden_dim=self.hidden_dim,
                    dropout=self.dropout,
                )
                for k in self.horizons
            }
        )

    def set_stats(
        self,
        exo_all: np.ndarray,
        prop_all: np.ndarray,
        act_all: np.ndarray,
        d_exo_by_k: Dict[int, np.ndarray],
        d_prop_by_k: Dict[int, np.ndarray],
        min_std: float = 1e-4,
    ) -> None:
        self.exo_mean.copy_(torch.from_numpy(exo_all.mean(axis=0).astype(np.float32)))
        self.exo_std.copy_(torch.from_numpy(np.maximum(exo_all.std(axis=0), min_std).astype(np.float32)))
        self.prop_mean.copy_(torch.from_numpy(prop_all.mean(axis=0).astype(np.float32)))
        self.prop_std.copy_(torch.from_numpy(np.maximum(prop_all.std(axis=0), min_std).astype(np.float32)))
        self.act_mean.copy_(torch.from_numpy(act_all.mean(axis=0).astype(np.float32)))
        self.act_std.copy_(torch.from_numpy(np.maximum(act_all.std(axis=0), min_std).astype(np.float32)))
        for k in self.horizons:
            de = d_exo_by_k[k]
            dp = d_prop_by_k[k]
            getattr(self, f"d_exo_std_{k}").copy_(
                torch.from_numpy(np.maximum(de.std(axis=0), min_std).astype(np.float32))
            )
            getattr(self, f"d_prop_std_{k}").copy_(
                torch.from_numpy(np.maximum(dp.std(axis=0), min_std).astype(np.float32))
            )

    def _build_input(
        self,
        v_prev: torch.Tensor,
        v_curr: torch.Tensor,
        p_prev: torch.Tensor,
        p_curr: torch.Tensor,
        acts: torch.Tensor,
    ) -> torch.Tensor:
        vn_prev = (v_prev - self.exo_mean) / self.exo_std
        vn_curr = (v_curr - self.exo_mean) / self.exo_std
        pn_prev = (p_prev - self.prop_mean) / self.prop_std
        pn_curr = (p_curr - self.prop_mean) / self.prop_std
        an = (acts - self.act_mean) / self.act_std
        B = v_curr.shape[0]
        return torch.cat(
            [vn_prev, vn_curr, vn_curr - vn_prev, pn_prev, pn_curr, pn_curr - pn_prev, an.reshape(B, -1)],
            dim=-1,
        )

    def forward_horizon(
        self,
        k: int,
        v_prev: torch.Tensor,
        v_curr: torch.Tensor,
        p_prev: torch.Tensor,
        p_curr: torch.Tensor,
        acts: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._build_input(v_prev, v_curr, p_prev, p_curr, acts)
        return self.heads[str(k)](x)

    def compute_horizon_loss(
        self,
        k: int,
        v_prev: torch.Tensor,
        v_curr: torch.Tensor,
        v_next: torch.Tensor,
        p_prev: torch.Tensor,
        p_curr: torch.Tensor,
        p_next: torch.Tensor,
        acts: torch.Tensor,
    ) -> Tuple[torch.Tensor, float, float]:
        mu_e, lv_e, mu_p, lv_p = self.forward_horizon(k, v_prev, v_curr, p_prev, p_curr, acts)
        d_exo_std = getattr(self, f"d_exo_std_{k}")
        d_prop_std = getattr(self, f"d_prop_std_{k}")
        tgt_e = (v_next - v_curr) / d_exo_std
        tgt_p = (p_next - p_curr) / d_prop_std

        var_e = torch.exp(lv_e) + 1e-3
        var_p = torch.exp(lv_p) + 1e-3
        nll_e = 0.5 * ((tgt_e - mu_e).pow(2) / var_e + lv_e).mean()
        nll_p = 0.5 * ((tgt_p - mu_p).pow(2) / var_p + lv_p).mean()
        sl1_e = F.smooth_l1_loss(mu_e, tgt_e)
        sl1_p = F.smooth_l1_loss(mu_p, tgt_p)
        loss = (nll_e + 0.5 * sl1_e) + (nll_p + 0.5 * sl1_p)
        return loss, float(F.mse_loss(mu_e, tgt_e).item()), float(F.mse_loss(mu_p, tgt_p).item())

    @torch.no_grad()
    def compute_horizon_surprise(
        self,
        k: int,
        v_prev: torch.Tensor,
        v_curr: torch.Tensor,
        v_next: torch.Tensor,
        p_prev: torch.Tensor,
        p_curr: torch.Tensor,
        p_next: torch.Tensor,
        acts: torch.Tensor,
    ) -> Dict[str, float]:
        mu_e, lv_e, mu_p, lv_p = self.forward_horizon(k, v_prev, v_curr, p_prev, p_curr, acts)
        d_exo_std = getattr(self, f"d_exo_std_{k}")
        d_prop_std = getattr(self, f"d_prop_std_{k}")
        tgt_e = (v_next - v_curr) / d_exo_std
        tgt_p = (p_next - p_curr) / d_prop_std

        err_e = (tgt_e - mu_e).pow(2) / (torch.exp(lv_e) + 1e-2)  # (1, exo_dim)
        err_p = (tgt_p - mu_p).pow(2) / (torch.exp(lv_p) + 1e-2)  # (1, prop_dim)

        exo_score = float(err_e.mean().item())
        prop_score = float(err_p.mean().item())
        full_score = 0.5 * (exo_score + prop_score)

        if self.wrist_slice is not None:
            s0, s1 = self.wrist_slice
            wrist_score = float(err_e[:, s0:s1].mean().item())
        else:
            wrist_score = exo_score

        return {
            "exo": exo_score,
            "wrist": wrist_score,
            "prop": prop_score,
            "full": full_score,
        }


WM_SIGNAL_NAMES = [
    "wm_exo_k1",
    "wm_exo_k4",
    "wm_exo_k8",
    "wm_exo_k8_ma2",
    "wm_wrist_k4",
    "wm_wrist_k8",
    "wm_wrist_k8_ma2",
    "wm_full_k4",
    "wm_full_k8",
    "wm_full_k4_ma2",
]


class CausalWorldModelMonitor:
    """Online causal ring-buffer wrapper around ActionConditionedWorldModel.

    Call sequence at each step t:
      1. `scores = monitor.observe(v_t, p_t)`  # computes causal surprise using past obs & past actions
      2. choose action `a_t`
      3. `monitor.record_action(a_t)`          # logs commanded action for future verification
    """

    def __init__(self, model: ActionConditionedWorldModel, device: torch.device):
        self.model = model.to(device).eval()
        self.device = device
        self.max_k = max(model.horizons)
        self.v_buf: deque = deque(maxlen=self.max_k + 3)
        self.p_buf: deque = deque(maxlen=self.max_k + 3)
        self.a_buf: deque = deque(maxlen=self.max_k + 2)
        self._prev_scores: Dict[str, float] = {}

    def reset(self) -> None:
        self.v_buf.clear()
        self.p_buf.clear()
        self.a_buf.clear()
        self._prev_scores.clear()

    def record_action(self, action: np.ndarray) -> None:
        self.a_buf.append(np.asarray(action, dtype=np.float32).reshape(-1))

    @torch.no_grad()
    def observe(self, v_t: np.ndarray, p_t: np.ndarray) -> Dict[str, float]:
        v_np = np.asarray(v_t, dtype=np.float32).reshape(-1)
        p_np = np.asarray(p_t, dtype=np.float32).reshape(-1)
        self.v_buf.append(v_np)
        self.p_buf.append(p_np)

        scores = {name: 0.0 for name in WM_SIGNAL_NAMES}
        n_obs = len(self.v_buf)
        n_act = len(self.a_buf)

        # v_buf[-1] is step t; v_buf[-1 - k] is step t - k; v_buf[-2 - k] is step t - k - 1
        # a_buf[-k:] are actions a_{t-k}, ..., a_{t-1}
        for k in self.model.horizons:
            if n_obs >= k + 2 and n_act >= k:
                v_prev = torch.from_numpy(self.v_buf[-2 - k]).unsqueeze(0).to(self.device)
                v_curr = torch.from_numpy(self.v_buf[-1 - k]).unsqueeze(0).to(self.device)
                v_next = torch.from_numpy(self.v_buf[-1]).unsqueeze(0).to(self.device)
                p_prev = torch.from_numpy(self.p_buf[-2 - k]).unsqueeze(0).to(self.device)
                p_curr = torch.from_numpy(self.p_buf[-1 - k]).unsqueeze(0).to(self.device)
                p_next = torch.from_numpy(self.p_buf[-1]).unsqueeze(0).to(self.device)
                acts_np = np.stack(list(self.a_buf)[-k:], axis=0)
                acts = torch.from_numpy(acts_np).unsqueeze(0).to(self.device)
                res = self.model.compute_horizon_surprise(
                    k, v_prev, v_curr, v_next, p_prev, p_curr, p_next, acts
                )
                if k == 1:
                    scores["wm_exo_k1"] = res["exo"]
                elif k == 4:
                    scores["wm_exo_k4"] = res["exo"]
                    scores["wm_wrist_k4"] = res["wrist"]
                    scores["wm_full_k4"] = res["full"]
                elif k == 8:
                    scores["wm_exo_k8"] = res["exo"]
                    scores["wm_wrist_k8"] = res["wrist"]
                    scores["wm_full_k8"] = res["full"]

        # 2-step causal moving average to suppress single-frame nominal spikes
        for raw_key, ma_key in [
            ("wm_exo_k8", "wm_exo_k8_ma2"),
            ("wm_wrist_k8", "wm_wrist_k8_ma2"),
            ("wm_full_k4", "wm_full_k4_ma2"),
        ]:
            prev_val = self._prev_scores.get(raw_key, scores[raw_key])
            scores[ma_key] = 0.5 * (prev_val + scores[raw_key])
            self._prev_scores[raw_key] = scores[raw_key]

        return scores


def load_world_model(ckpt_path: str, device: torch.device) -> Tuple[ActionConditionedWorldModel, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ActionConditionedWorldModel(
        exo_dim=int(ckpt["exo_dim"]),
        prop_dim=int(ckpt["prop_dim"]),
        action_dim=int(ckpt.get("action_dim", 7)),
        horizons=tuple(ckpt.get("horizons", (1, 4, 8))),
        hidden_dim=int(ckpt.get("hidden_dim", 256)),
        dropout=float(ckpt.get("dropout", 0.05)),
        wrist_slice=ckpt.get("wrist_slice", None),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, ckpt
