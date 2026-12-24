"""Exploration and training helpers for paired post-slip calibration."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from recal_dp.models.forward_world_model import ActionConditionedWorldModel
from recovery.c2_metrics import HORIZONS


def sample_explore_chunk(
    rng: np.random.Generator,
    dp_chunk: np.ndarray,
    act_std: np.ndarray,
    kind: Optional[int] = None,
) -> np.ndarray:
    """Sample an unlabeled 8-step exploratory or physical recovery action chunk."""
    if kind is None:
        kind = int(rng.integers(0, 4))
    scale6 = np.maximum(act_std[:6], 0.08).astype(np.float32)
    if kind == 0:
        out = dp_chunk.copy()
        sigma = float(rng.choice([0.5, 0.8, 1.2]))
        out[:, :6] += rng.normal(0.0, sigma, size=(8, 6)).astype(np.float32) * scale6[None, :]
        if rng.random() < 0.5:
            out[:, 6] = -1.0 if rng.random() < 0.7 else 1.0
    elif kind == 1:
        vel = rng.uniform(-0.7, 0.7, size=(1, 6)).astype(np.float32)
        vel[:, 3:6] *= 0.4
        grip = np.full((8, 1), -1.0 if rng.random() < 0.6 else 1.0, dtype=np.float32)
        out = np.concatenate([np.repeat(vel, 8, axis=0), grip], axis=1)
    elif kind == 2:
        p = int(rng.integers(0, 4))
        out = np.zeros((8, 7), dtype=np.float32)
        if p == 0:
            out[:, 2] = 0.50
            out[:, 6] = -1.0
        elif p == 1:
            out[:4, 2] = -0.50
            out[:4, 6] = -1.0
            out[4:, 2] = -0.20
            out[4:, 6] = 1.0
        elif p == 2:
            out[:, 0] = float(rng.choice([-0.35, 0.35]))
            out[:, 2] = 0.35
            out[:, 6] = -1.0
        else:
            out[:, 6] = -1.0
    else:
        steps = rng.normal(0.0, 0.5, size=(8, 6)).astype(np.float32)
        steps[:, 3:6] *= 0.35
        grip = np.full((8, 1), -1.0 if rng.random() < 0.5 else 1.0, dtype=np.float32)
        out = np.concatenate([steps, grip], axis=1)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def split_segments_by_seed(
    segments: List[Dict], val_ratio: float = 0.15, seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    uniq_seeds = sorted({int(s["seed"]) for s in segments})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq_seeds)
    n_val = max(1, int(round(len(uniq_seeds) * val_ratio)))
    val_seeds = set(perm[:n_val].tolist())
    tr = [s for s in segments if int(s["seed"]) not in val_seeds]
    va = [s for s in segments if int(s["seed"]) in val_seeds]
    return tr, va


def copy_norm_buffers(dst: ActionConditionedWorldModel, src: ActionConditionedWorldModel) -> None:
    for name in ("exo_mean", "exo_std", "prop_mean", "prop_std", "act_mean", "act_std"):
        getattr(dst, name).copy_(getattr(src, name))
    for k in HORIZONS:
        getattr(dst, f"d_exo_std_{k}").copy_(getattr(src, f"d_exo_std_{k}"))
        getattr(dst, f"d_prop_std_{k}").copy_(getattr(src, f"d_prop_std_{k}"))


def eval_loader(model: ActionConditionedWorldModel, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            bmse = 0.0
            for k in HORIZONS:
                _, me, mp = model.compute_horizon_loss(
                    k,
                    batch[f"v_prev_{k}"],
                    batch[f"v_curr_{k}"],
                    batch[f"v_next_{k}"] if f"v_next_{k}" in batch else batch["v_next"],
                    batch[f"p_prev_{k}"],
                    batch[f"p_curr_{k}"],
                    batch[f"p_next_{k}"] if f"p_next_{k}" in batch else batch["p_next"],
                    batch[f"acts_{k}"],
                )
                bmse += 0.5 * (me + mp)
            total += bmse / len(HORIZONS)
            n += 1
    return total / max(1, n)


def infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch
