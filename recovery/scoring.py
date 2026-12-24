"""Within-fork dynamics predictions and the fixed nearest-neighbor diagnostic."""

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from recal_dp.train_world_model import load_libero_visual_episodes, load_robomimic_episodes, split_episodes

ROOT = Path(__file__).resolve().parents[1]


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def concordance(y: np.ndarray, scores: np.ndarray) -> Optional[float]:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def resolve_wm_path(task: str, wm_ckpt: Optional[str]) -> Path:
    if wm_ckpt:
        return Path(wm_ckpt)
    if task in ("tool_hang", "square", "can"):
        return ROOT / f"checkpoints/world_model_{task}_ph_seed42/best.pt"
    tid = int(task[-1])
    return ROOT / f"checkpoints/world_model_libero_10_task{tid}_stage_dp_seed42/best.pt"


def build_expert_bank(
    task: str,
    model,
    device: torch.device,
    max_bank: int = 20000,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Load clean expert training demos (90% split) and normalize by WM stats."""
    if task in ("tool_hang", "square", "can"):
        ds_path = str(ROOT / f"data/robomimic/datasets/{task}/ph/low_dim.hdf5")
        episodes, _, _ = load_robomimic_episodes(ds_path)
    else:
        try:
            import triton  # noqa: F401 - Initialize LLVM before LIBERO imports Numba.
        except Exception:
            pass
        tid = int(task[-1])
        episodes, _, _, _ = load_libero_visual_episodes(ROOT, "libero_10", tid, "stage_dp", device)
    tr_eps, _ = split_episodes(episodes, val_ratio=0.1, seed=seed)
    exo = np.concatenate([e["exo"] for e in tr_eps], axis=0).astype(np.float32)
    prop = np.concatenate([e["prop"] for e in tr_eps], axis=0).astype(np.float32)

    if len(exo) > max_bank:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(exo), size=max_bank, replace=False)
        exo, prop = exo[idx], prop[idx]

    exo_mean = model.exo_mean.cpu().numpy()
    exo_std = model.exo_std.cpu().numpy()
    prop_mean = model.prop_mean.cpu().numpy()
    prop_std = model.prop_std.cpu().numpy()

    exo_n = (exo - exo_mean) / exo_std
    prop_n = (prop - prop_mean) / prop_std
    joint_n = np.concatenate([exo_n, prop_n], axis=-1)

    return {
        "exo": torch.from_numpy(exo_n).to(device),
        "prop": torch.from_numpy(prop_n).to(device),
        "joint": torch.from_numpy(joint_n).to(device),
    }


@torch.no_grad()
def knn_distance(queries: torch.Tensor, bank: torch.Tensor, k_nn: int = 5, chunk: int = 4096) -> np.ndarray:
    """Mean L2 distance (normalized by sqrt(dim)) to k nearest expert states."""
    Q, D = queries.shape
    best = torch.full((Q, k_nn), float("inf"), device=queries.device, dtype=queries.dtype)
    q_sq = (queries * queries).sum(dim=1, keepdim=True)
    for start in range(0, bank.shape[0], chunk):
        b = bank[start : start + chunk]
        b_sq = (b * b).sum(dim=1).unsqueeze(0)
        d2 = (q_sq + b_sq - 2.0 * (queries @ b.T)).clamp(min=0.0)
        cand = torch.cat([best, d2], dim=1)
        best = torch.topk(cand, k=k_nn, dim=1, largest=False).values
    return torch.sqrt(best / float(D)).mean(dim=1).cpu().numpy()


@torch.no_grad()
def predict_horizon_batch(
    model,
    context: np.ndarray,
    actions: np.ndarray,
    k: int,
    device: torch.device,
) -> np.ndarray:
    """Predict normalized (exo, prop) delta at horizon k for `actions` of shape (N, >=k, A)."""
    ctx = torch.as_tensor(context, dtype=torch.float32, device=device)[None]
    v0, p0, v, p = torch.split(ctx, [model.exo_dim, model.prop_dim] * 2, dim=1)
    acts = torch.as_tensor(actions[:, :k], dtype=torch.float32, device=device)
    n = acts.shape[0]
    mu_e, _, mu_p, _ = model.forward_horizon(
        k, v0.expand(n, -1), v.expand(n, -1), p0.expand(n, -1), p.expand(n, -1), acts
    )
    return torch.cat([mu_e, mu_p], dim=-1).cpu().numpy()


def select_from_scores(scores_13: np.ndarray, use_13way: bool, margin_std: float = 0.0) -> int:
    s12 = scores_13[:12]
    best12 = int(np.argmax(s12))
    if not use_13way:
        return best12
    fifo_idx = 12
    spread = max(float(np.std(scores_13)), 1e-6)
    if (s12[best12] - scores_13[fifo_idx]) > margin_std * spread:
        return best12
    return fifo_idx
