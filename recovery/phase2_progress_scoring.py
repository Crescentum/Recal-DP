"""Phase 2 Core Module: Progress-Aware & Stage-Constrained Recovery Scoring (B0–B3).

Implements the exact recovery scoring objective (lower J(a) is better; a* = argmin_a J(a)):

    J(a) = d_local(s_hat_{t+k}) - alpha * Delta_P(s_hat_{t+k}) + beta * U(s_hat_{t+k})

where:
  - d_local(s_hat)  : kNN distance from predicted/realized future state s_hat_{t+k}
                      to the local clean expert manifold D_E^local(s_t) restricted around
                      current task progress P(s_t) or current HS-DP stage c(s_t).
  - Delta_P(s_hat)  : P_hat(s_hat_{t+k}) - P_hat(s_t), expected task progress gain
                      estimated causally via inverse-distance-weighted kNN over clean
                      expert demonstrations (supports both unsupervised timestamp progress
                      t/(T-1) and HS-DP 5-stage continuous progress (stage_id + stage_progress)/5).
  - U(s_hat)        : predictive uncertainty (RMS std in expert-bank normalized coordinates)
                      from the heteroscedastic world model's log-variance head.

Four progressive scoring variants:
  - B0 : Global Expert kNN              (d_global, alpha=0, beta=0)
  - B1 : Local Expert kNN               (d_local,  alpha=0, beta=0)
  - B2 : Local kNN + Progress           (d_local - alpha * Delta_P, beta=0)
  - B3 : Local kNN + Progress + Uncert  (d_local - alpha * Delta_P + beta * U)

WM scoring uses only the fork context and proposed actions. Realized states are diagnostic only: no task success labels,
no rewards, no privileged simulator flags, and no future ground-truth states are
ever used in online scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

from hs_dp.train_world_model import (
    extract_visual_keypoints_batch,
    load_frozen_libero_obs_encoder,
    split_episodes,
)
from recovery.stage2_eval import select_from_scores, zscore

ROOT = Path(__file__).resolve().parents[1]
NUM_STAGES = 5


@dataclass(frozen=True)
class ScoreConfig:
    """Configuration for a single B0/B1/B2/B3 scoring rule."""

    name: str
    locality: str = "global"           # "global" | "progress" | "stage" | "stage_progress"
    progress_type: str = "stage"       # "stage" ((stage_id + stage_progress)/5) | "time" (t/(T-1))
    space: str = "exo"                 # "exo" | "joint"
    k_nn: int = 5
    alpha: float = 0.0                 # weight on -Delta_P(s_hat)
    beta: float = 0.0                  # weight on +U(s_hat)
    prog_back: float = 0.15            # local progress window lower offset: P_t - prog_back
    prog_fwd: float = 0.25             # local progress window upper offset: P_t + prog_fwd
    stage_back: int = 1                # local stage window lower offset: c_t - stage_back
    stage_fwd: int = 1                 # local stage window upper offset: c_t + stage_fwd
    scale_mode: str = "raw"            # "raw" (exact literal formula) | "zscore" (within-pool standardized)
    uncertainty_mode: str = "absolute" # "absolute" (U_i) | "excess_over_fifo" (max(0, U_i - U_fifo))
    fifo_margin: float = 0.0           # margin (in pool score SD) required to override FIFO in 13-way


def _load_robomimic_episodes_with_stages(ds_path: str) -> List[Dict[str, np.ndarray]]:
    obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    episodes: List[Dict[str, np.ndarray]] = []
    with h5py.File(ds_path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))
        for dk in keys:
            obs_grp = f["data"][dk]["obs"]
            parts = [obs_grp[k][:].astype(np.float32) for k in obs_keys]
            exo = parts[0]
            prop = np.concatenate(parts[1:], axis=-1)
            T = min(len(exo), len(prop))
            prog_time = np.linspace(0.0, 1.0, T, dtype=np.float32)
            if "stage_id" in obs_grp and "stage_progress" in obs_grp:
                sid = obs_grp["stage_id"][:T].reshape(-1).astype(np.int64)
                sprog = np.clip(obs_grp["stage_progress"][:T].reshape(-1).astype(np.float32), 0.0, 1.0)
                prog_stage = np.clip((sid.astype(np.float32) + sprog) / float(NUM_STAGES), 0.0, 1.0)
            else:
                raise ValueError(f"Missing expert stage annotations in {dk}, cannot label time bins as stages")
            if len(sid) != T or len(sprog) != T or (sid < 0).any() or (sid >= NUM_STAGES).any() or not np.isfinite(sprog).all():
                raise ValueError(f"Invalid expert stages in {dk}")
            episodes.append({
                "exo": exo[:T],
                "prop": prop[:T],
                "demo_id": int(dk.split("_")[-1]),
                "stage_id": sid,
                "prog_time": prog_time,
                "prog_stage": prog_stage,
            })
    return episodes


@torch.no_grad()
def _load_libero_episodes_with_stages(
    task_id: int,
    device: torch.device,
    encoder_source: str = "stage_dp",
    encode_batch: int = 256,
) -> List[Dict[str, np.ndarray]]:
    try:
        import triton  # noqa: F401
    except Exception:
        pass
    from hs_dp.env.libero_adapter import get_libero_task_info

    info = get_libero_task_info(suite_name="libero_10", task_id=task_id)
    enc, _ = load_frozen_libero_obs_encoder(ROOT, "libero_10", task_id, encoder_source, device)
    episodes: List[Dict[str, np.ndarray]] = []
    with h5py.File(info["hdf5_path"], "r") as f:
        keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))
        for dk in keys:
            obs_grp = f["data"][dk]["obs"]
            ag_raw = obs_grp["agentview_rgb"][:]
            ey_raw = obs_grp["eye_in_hand_rgb"][:]
            T = len(ag_raw)
            kps_list = []
            for s in range(0, T, encode_batch):
                ag = torch.from_numpy(np.transpose(ag_raw[s : s + encode_batch], (0, 3, 1, 2)).astype(np.float32) / 255.0).to(device)
                ey = torch.from_numpy(np.transpose(ey_raw[s : s + encode_batch], (0, 3, 1, 2)).astype(np.float32) / 255.0).to(device)
                kps_list.append(extract_visual_keypoints_batch(enc, ag, ey).cpu().numpy())
            exo = np.concatenate(kps_list, axis=0).astype(np.float32)
            prop = np.concatenate(
                [
                    obs_grp["ee_pos"][:T].astype(np.float32),
                    obs_grp["ee_ori"][:T].astype(np.float32),
                    obs_grp["gripper_states"][:T].astype(np.float32),
                ],
                axis=-1,
            )
            prog_time = np.linspace(0.0, 1.0, T, dtype=np.float32)
            if "stage_id" in obs_grp and "stage_progress" in obs_grp:
                sid = obs_grp["stage_id"][:T].reshape(-1).astype(np.int64)
                sprog = np.clip(obs_grp["stage_progress"][:T].reshape(-1).astype(np.float32), 0.0, 1.0)
                prog_stage = np.clip((sid.astype(np.float32) + sprog) / float(NUM_STAGES), 0.0, 1.0)
            else:
                raise ValueError(f"Missing expert stage annotations in {dk}, cannot label time bins as stages")
            if len(sid) != T or len(sprog) != T or (sid < 0).any() or (sid >= NUM_STAGES).any() or not np.isfinite(sprog).all():
                raise ValueError(f"Invalid expert stages in {dk}")
            episodes.append({
                "exo": exo,
                "prop": prop,
                "demo_id": int(dk.split("_")[-1]),
                "stage_id": sid,
                "prog_time": prog_time,
                "prog_stage": prog_stage,
            })
    return episodes


def build_progress_stage_expert_bank(
    task: str,
    model,
    device: torch.device,
    max_bank: int = 20000,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Build clean expert training bank (90% split) with normalized features, stage_id, and progress."""
    if task in ("tool_hang", "square", "can"):
        ds_path = str(ROOT / f"data/robomimic/datasets/{task}/ph/low_dim.hdf5")
        episodes = _load_robomimic_episodes_with_stages(ds_path)
    else:
        tid = int(task[-1])
        episodes = _load_libero_episodes_with_stages(tid, device, encoder_source="stage_dp")

    tr_eps, _ = split_episodes(episodes, val_ratio=0.1, seed=seed)
    exo = np.concatenate([e["exo"] for e in tr_eps], axis=0).astype(np.float32)
    prop = np.concatenate([e["prop"] for e in tr_eps], axis=0).astype(np.float32)
    stage_id = np.concatenate([e["stage_id"] for e in tr_eps], axis=0).astype(np.int64)
    prog_time = np.concatenate([e["prog_time"] for e in tr_eps], axis=0).astype(np.float32)
    prog_stage = np.concatenate([e["prog_stage"] for e in tr_eps], axis=0).astype(np.float32)

    demo = np.concatenate([np.full(len(e["exo"]), e["demo_id"], dtype=np.int64) for e in tr_eps])
    frame = np.concatenate([np.arange(len(e["exo"])) for e in tr_eps])
    previous = np.arange(len(exo)) - (frame > 0).astype(np.int64)
    prev_e, prev_p = exo[previous], prop[previous]
    if len(exo) > max_bank:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(exo), size=max_bank, replace=False)
        exo, prop = exo[idx], prop[idx]
        demo, frame = demo[idx], frame[idx]
        prev_e, prev_p = prev_e[idx], prev_p[idx]
        stage_id, prog_time, prog_stage = stage_id[idx], prog_time[idx], prog_stage[idx]

    exo_mean = model.exo_mean.cpu().numpy()
    exo_std = model.exo_std.cpu().numpy()
    prop_mean = model.prop_mean.cpu().numpy()
    prop_std = model.prop_std.cpu().numpy()

    exo_n = (exo - exo_mean) / exo_std
    prop_n = (prop - prop_mean) / prop_std
    joint_n = np.concatenate([exo_n, prop_n], axis=-1)

    return {
        "demo": torch.from_numpy(demo).to(device),
        "frame": torch.from_numpy(frame).to(device),
        "prev_exo": torch.from_numpy((prev_e - exo_mean) / exo_std).to(device),
        "prev_joint": torch.from_numpy(np.concatenate([(prev_e - exo_mean) / exo_std,
                        (prev_p - prop_mean) / prop_std], axis=-1)).to(device),
        "exo": torch.from_numpy(exo_n).to(device),
        "prop": torch.from_numpy(prop_n).to(device),
        "joint": torch.from_numpy(joint_n).to(device),
        "stage_id": torch.from_numpy(stage_id).to(device),
        "prog_time": torch.from_numpy(prog_time).to(device),
        "prog_stage": torch.from_numpy(prog_stage).to(device),
    }


@torch.no_grad()
def knn_query_bank(
    queries: torch.Tensor,
    bank_feats: torch.Tensor,
    bank_prog: torch.Tensor,
    bank_stage: Optional[torch.Tensor] = None,
    k_nn: int = 5,
    chunk: int = 4096,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Query kNN distance, inverse-distance-weighted progress, and weighted stage vote.

    If `valid_mask` has fewer than `k_nn` True entries, safely falls back to the full bank.
    """
    if k_nn < 1 or chunk < 1 or bank_feats.shape[0] == 0:
        raise ValueError("Empty expert bank or invalid kNN parameters")
    if valid_mask is not None and int(valid_mask.sum()) >= k_nn:
        bank_feats = bank_feats[valid_mask]
        bank_prog = bank_prog[valid_mask]
        if bank_stage is not None:
            bank_stage = bank_stage[valid_mask]

    Q, D = queries.shape
    k_eff = min(k_nn, bank_feats.shape[0])
    best_d2 = torch.full((Q, k_eff), float("inf"), device=queries.device, dtype=queries.dtype)
    best_prog = torch.zeros((Q, k_eff), device=queries.device, dtype=queries.dtype)
    best_stage = (
        torch.zeros((Q, k_eff), device=queries.device, dtype=torch.long) if bank_stage is not None else None
    )
    q_sq = (queries * queries).sum(dim=1, keepdim=True)

    for start in range(0, bank_feats.shape[0], chunk):
        b = bank_feats[start : start + chunk]
        bp = bank_prog[start : start + chunk]
        b_sq = (b * b).sum(dim=1).unsqueeze(0)
        d2 = (q_sq + b_sq - 2.0 * (queries @ b.T)).clamp(min=0.0)
        cand_d2 = torch.cat([best_d2, d2], dim=1)
        cand_p = torch.cat([best_prog, bp.unsqueeze(0).expand(Q, -1)], dim=1)
        top_d2, top_idx = torch.topk(cand_d2, k=k_eff, dim=1, largest=False)
        best_d2 = top_d2
        best_prog = torch.gather(cand_p, 1, top_idx)
        if best_stage is not None and bank_stage is not None:
            bs = bank_stage[start : start + chunk]
            cand_s = torch.cat([best_stage, bs.unsqueeze(0).expand(Q, -1)], dim=1)
            best_stage = torch.gather(cand_s, 1, top_idx)

    dists = torch.sqrt(best_d2 / float(D))  # (Q, k_eff)
    weights = 1.0 / (dists + 1e-4)
    weights = weights / weights.sum(dim=1, keepdim=True)
    est_prog = (weights * best_prog).sum(dim=1).cpu().numpy()

    est_stage = None
    if best_stage is not None:
        # Inverse-distance-weighted vote over discrete stage_id in {0..NUM_STAGES-1}
        votes = torch.zeros((Q, NUM_STAGES), device=queries.device, dtype=queries.dtype)
        votes.scatter_add_(1, best_stage.clamp(0, NUM_STAGES - 1), weights)
        est_stage = votes.argmax(dim=1).cpu().numpy()

    return dists.mean(dim=1).cpu().numpy(), est_prog, est_stage


def build_local_bank_mask(
    bank: Dict[str, torch.Tensor],
    curr_prog: float,
    curr_stage: int,
    cfg: ScoreConfig,
) -> Optional[torch.Tensor]:
    """Construct the local expert manifold mask D_E^local(s_t) for B1/B2/B3."""
    if cfg.locality == "global":
        return None
    prog_vec = bank["prog_stage"] if cfg.progress_type == "stage" else bank["prog_time"]
    if cfg.locality == "progress":
        lo = max(0.0, float(curr_prog) - cfg.prog_back)
        hi = min(1.0, float(curr_prog) + cfg.prog_fwd)
        return (prog_vec >= lo) & (prog_vec <= hi)
    if cfg.locality == "stage":
        s_lo = max(0, int(curr_stage) - cfg.stage_back)
        s_hi = min(NUM_STAGES - 1, int(curr_stage) + cfg.stage_fwd)
        return (bank["stage_id"] >= s_lo) & (bank["stage_id"] <= s_hi)
    if cfg.locality == "stage_progress":
        lo = max(0.0, float(curr_prog) - cfg.prog_back)
        hi = min(1.0, float(curr_prog) + cfg.prog_fwd)
        s_lo = max(0, int(curr_stage) - cfg.stage_back)
        s_hi = min(NUM_STAGES - 1, int(curr_stage) + cfg.stage_fwd)
        return (prog_vec >= lo) & (prog_vec <= hi) & (bank["stage_id"] >= s_lo) & (bank["stage_id"] <= s_hi)
    raise ValueError(f"Unknown locality mode: {cfg.locality}")


@torch.no_grad()
def predict_states_and_uncertainty(
    model,
    context: np.ndarray,
    actions: np.ndarray,
    k: int,
    device: torch.device,
    reference=None,
) -> Dict[str, np.ndarray]:
    """Predict future states s_hat_{t+k} in normalized exo/joint coordinates + RMS uncertainty U."""
    exo_dim, prop_dim = model.exo_dim, model.prop_dim
    reference = model if reference is None else reference
    if (exo_dim, prop_dim) != (reference.exo_dim, reference.prop_dim):
        raise ValueError("WM and expert bank feature dimensions differ")
    exo_mean, exo_std = reference.exo_mean.cpu().numpy(), reference.exo_std.cpu().numpy()
    prop_mean, prop_std = reference.prop_mean.cpu().numpy(), reference.prop_std.cpu().numpy()

    ctx = torch.as_tensor(context, dtype=torch.float32, device=device)[None]
    v0, p0, v, p = torch.split(ctx, [exo_dim, prop_dim] * 2, dim=1)
    acts = torch.as_tensor(actions[:, :k], dtype=torch.float32, device=device)
    n = acts.shape[0]
    mu_e, lv_e, mu_p, lv_p = model.forward_horizon(
        k, v0.expand(n, -1), v.expand(n, -1), p0.expand(n, -1), p.expand(n, -1), acts
    )

    d_exo_std = getattr(model, f"d_exo_std_{k}")
    d_prop_std = getattr(model, f"d_prop_std_{k}")
    origin = context[exo_dim + prop_dim :]
    pred_e = origin[:exo_dim][None, :] + mu_e.cpu().numpy() * d_exo_std.cpu().numpy()[None, :]
    pred_p = origin[exo_dim : exo_dim + prop_dim][None, :] + mu_p.cpu().numpy() * d_prop_std.cpu().numpy()[None, :]

    e_norm = ((pred_e - exo_mean) / exo_std).astype(np.float32)
    p_norm = ((pred_p - prop_mean) / prop_std).astype(np.float32)
    j_norm = np.concatenate([e_norm, p_norm], axis=-1).astype(np.float32)

    # RMS predictive std in expert-bank normalized coordinates (exact physical units)
    var_e = (lv_e.exp() + 1e-3) * (d_exo_std / reference.exo_std).square()
    var_p = (lv_p.exp() + 1e-3) * (d_prop_std / reference.prop_std).square()
    u_exo = var_e.mean(dim=1).sqrt().cpu().numpy().astype(np.float64)
    u_joint = torch.cat([var_e, var_p], dim=1).mean(dim=1).sqrt().cpu().numpy().astype(np.float64)

    curr_e = ((origin[:exo_dim] - exo_mean) / exo_std)[None, :].astype(np.float32)
    curr_p = ((origin[exo_dim : exo_dim + prop_dim] - prop_mean) / prop_std)[None, :].astype(np.float32)
    curr_j = np.concatenate([curr_e, curr_p], axis=-1).astype(np.float32)

    return {
        "prev_exo": ((context[:exo_dim] - exo_mean) / exo_std)[None].astype(np.float32),
        "prev_joint": np.concatenate([(context[:exo_dim] - exo_mean) / exo_std,
                       (context[exo_dim:exo_dim + prop_dim] - prop_mean) / prop_std])[None].astype(np.float32),
        "curr_exo": curr_e,
        "curr_joint": curr_j,
        "next_exo": e_norm,
        "next_joint": j_norm,
        "unc_exo": u_exo,
        "unc_joint": u_joint,
    }


def extract_realized_states(
    clean_wm,
    data: dict,
    k: int = 8,
    pool_key: str = "div12",
) -> Optional[Dict[str, np.ndarray]]:
    """Extract TRUE realized future states s_{t+k} in normalized exo/joint space (for factual objective verification)."""
    tgt = data[f"{pool_key}_target{k}"]
    if not np.isfinite(tgt).all():
        return None
    exo_dim, prop_dim = clean_wm.exo_dim, clean_wm.prop_dim
    exo_mean, exo_std = clean_wm.exo_mean.cpu().numpy(), clean_wm.exo_std.cpu().numpy()
    prop_mean, prop_std = clean_wm.prop_mean.cpu().numpy(), clean_wm.prop_std.cpu().numpy()
    context = data["context"]
    origin = context[exo_dim + prop_dim :]
    states = origin[None, :] + tgt * data[f"scale{k}"][None, :]

    e_norm = ((states[:, :exo_dim] - exo_mean) / exo_std).astype(np.float32)
    p_norm = ((states[:, exo_dim : exo_dim + prop_dim] - prop_mean) / prop_std).astype(np.float32)
    j_norm = np.concatenate([e_norm, p_norm], axis=-1).astype(np.float32)

    curr_e = ((origin[:exo_dim] - exo_mean) / exo_std)[None, :].astype(np.float32)
    curr_p = ((origin[exo_dim : exo_dim + prop_dim] - prop_mean) / prop_std)[None, :].astype(np.float32)
    curr_j = np.concatenate([curr_e, curr_p], axis=-1).astype(np.float32)
    n = e_norm.shape[0]
    return {
        "prev_exo": ((context[:exo_dim] - exo_mean) / exo_std)[None].astype(np.float32),
        "prev_joint": np.concatenate([(context[:exo_dim] - exo_mean) / exo_std,
                       (context[exo_dim:exo_dim + prop_dim] - prop_mean) / prop_std])[None].astype(np.float32),
        "curr_exo": curr_e,
        "curr_joint": curr_j,
        "next_exo": e_norm,
        "next_joint": j_norm,
        "unc_exo": np.zeros(n, dtype=np.float64),
        "unc_joint": np.zeros(n, dtype=np.float64),
    }


def compute_objective_j(
    d_local: np.ndarray,
    delta_p: np.ndarray,
    uncertainty: np.ndarray,
    cfg: ScoreConfig,
) -> np.ndarray:
    """Evaluate exact objective J(a) = d_local(s_hat) - alpha * Delta_P(s_hat) + beta * U(s_hat).

    Lower J(a) is better (select argmin_a J(a)).
    """
    d = np.asarray(d_local, dtype=np.float64)
    dp = np.asarray(delta_p, dtype=np.float64)
    u = np.asarray(uncertainty, dtype=np.float64)

    if not (d.shape == dp.shape == u.shape and d.ndim == 1 and np.isfinite([d, dp, u]).all()):
        raise ValueError("Invalid objective inputs")
    if cfg.uncertainty_mode == "excess_over_fifo":
        if len(u) not in (2, 13):
            raise ValueError("FIFO-relative uncertainty requires FIFO as the last candidate")
        u_eff = np.maximum(0.0, u - u[-1])
    elif cfg.uncertainty_mode == "absolute":
        u_eff = u
    else:
        raise ValueError(f"Unknown uncertainty_mode: {cfg.uncertainty_mode}")

    if cfg.scale_mode == "raw":
        return d - float(cfg.alpha) * dp + float(cfg.beta) * u_eff
    if cfg.scale_mode == "zscore":
        d_z = zscore(d)
        dp_z = zscore(dp) if cfg.alpha != 0.0 else np.zeros_like(d_z)
        if cfg.beta != 0.0:
            if cfg.uncertainty_mode == "excess_over_fifo" and len(u) in (2, 13):
                u_z = np.maximum(0.0, zscore(u) - zscore(u)[-1])
            else:
                u_z = zscore(u_eff)
        else:
            u_z = np.zeros_like(d_z)
        return d_z - float(cfg.alpha) * dp_z + float(cfg.beta) * u_z
    raise ValueError(f"Unknown scale_mode: {cfg.scale_mode}")


class ProgressAwareScorer:
    """Reusable scorer computing (J, d_local, delta_p, U, curr_prog, curr_stage) for any ScoreConfig."""

    def __init__(self, bank: Dict[str, torch.Tensor], device: torch.device):
        self.bank = bank
        self.device = device

    @torch.no_grad()
    def score_states(
        self,
        state_bundle: Dict[str, np.ndarray],
        cfg: ScoreConfig,
        pool_size: Optional[int] = None,
    ) -> Dict[str, object]:
        space = cfg.space
        bank_feats = self.bank[space]
        bank_prog = self.bank["prog_stage"] if cfg.progress_type == "stage" else self.bank["prog_time"]
        bank_stage = self.bank["stage_id"]

        curr_q = torch.from_numpy(state_bundle[f"curr_{space}"]).to(self.device)
        next_arr = state_bundle[f"next_{space}"]
        unc_arr = state_bundle[f"unc_{space}"]
        if pool_size is not None:
            next_arr = next_arr[:pool_size]
            unc_arr = unc_arr[:pool_size]
        next_q = torch.from_numpy(next_arr).to(self.device)

        # 1. Estimate current state progress P(s_t) and discrete stage c(s_t) causally from global clean bank
        curr_d, curr_p_arr, curr_s_arr = knn_query_bank(
            curr_q, bank_feats, bank_prog, bank_stage=bank_stage, k_nn=cfg.k_nn
        )
        curr_prog = float(curr_p_arr[0])
        curr_stage = int(curr_s_arr[0])

        # 2. Build local expert manifold mask D_E^local(s_t)
        anchors = []
        if cfg.locality == "segments":
            # Retrieve once from observed history, then use identical windows for every action.
            prev = torch.from_numpy(state_bundle[f"prev_{space}"]).to(self.device)
            distances = ((bank_feats - curr_q).square() + (self.bank[f"prev_{space}"] - prev).square()).sum(1)
            ids = torch.topk(distances, min(cfg.k_nn, len(distances)), largest=False).indices
            mask = torch.zeros_like(bank_stage, dtype=torch.bool)
            for i in ids:
                mask |= ((self.bank["demo"] == self.bank["demo"][i])
                         & (bank_prog >= bank_prog[i] - cfg.prog_back)
                         & (bank_prog <= bank_prog[i] + cfg.prog_fwd))
                anchors.append([int(self.bank["demo"][i]), int(self.bank["frame"][i])])
            curr_prog = float(bank_prog[ids].mean())
        else:
            mask = build_local_bank_mask(self.bank, curr_prog, curr_stage, cfg)
        local_bank_size = int(mask.sum().item()) if mask is not None else int(bank_feats.shape[0])
        fell_back_global = (mask is not None) and (local_bank_size < cfg.k_nn)

        # 3. Query d_local(s_hat) and P_hat(s_hat) on local expert manifold (or global for B0)
        d_local, next_prog, next_stage = knn_query_bank(
            next_q, bank_feats, bank_prog, bank_stage=bank_stage, k_nn=cfg.k_nn, valid_mask=mask
        )
        delta_p = next_prog - curr_prog

        # 4. Evaluate exact objective J(a) = d_local - alpha * Delta_P + beta * U
        j_cost = (np.asarray(d_local, dtype=np.float64) if fell_back_global
                  else compute_objective_j(d_local, delta_p, unc_arr, cfg))
        if not np.isfinite(j_cost).all():
            raise ValueError("Non-finite candidate costs")
        scores = -j_cost  # higher score = lower J(a)

        use_13way = len(scores) == 13
        chosen_idx = (
            select_from_scores(scores, use_13way=True, margin_std=0.0 if fell_back_global else cfg.fifo_margin)
            if use_13way
            else int(np.argmin(j_cost))
        )

        return {
            "anchors": anchors,
            "J": j_cost,
            "scores": scores,
            "chosen_idx": int(chosen_idx),
            "d_local": d_local,
            "delta_p": delta_p,
            "uncertainty": unc_arr,
            "curr_dist": float(curr_d[0]),
            "curr_prog": curr_prog,
            "curr_stage": curr_stage,
            "next_prog": next_prog,
            "next_stage": next_stage,
            "local_bank_size": local_bank_size,
            "fell_back_global": fell_back_global,
        }


def default_phase2_configs() -> List[ScoreConfig]:
    """Canonical B0 / B1 / B2 / B3 comparison suite (both raw formula and z-scored)."""
    return [
        # B0: Global Expert kNN (exact Stage 2 / 2B baseline)
        ScoreConfig(name="B0_global_knn", locality="global", alpha=0.0, beta=0.0, scale_mode="raw"),
        # B1: Local Expert kNN (progress window vs HS-DP stage window vs combined)
        ScoreConfig(name="B1_local_prog_time", locality="progress", progress_type="time", alpha=0.0, beta=0.0, scale_mode="raw"),
        ScoreConfig(name="B1_local_prog_stage", locality="progress", progress_type="stage", alpha=0.0, beta=0.0, scale_mode="raw"),
        ScoreConfig(name="B1_local_stage_pm1", locality="stage", progress_type="stage", stage_back=1, stage_fwd=1, alpha=0.0, beta=0.0, scale_mode="raw"),
        ScoreConfig(name="B1_local_stage_0p1", locality="stage", progress_type="stage", stage_back=0, stage_fwd=1, alpha=0.0, beta=0.0, scale_mode="raw"),
        # B2: Local kNN + Progress  [J = d_local - alpha * Delta_P]
        ScoreConfig(name="B2_raw_prog_a0.5", locality="progress", progress_type="stage", alpha=0.5, beta=0.0, scale_mode="raw"),
        ScoreConfig(name="B2_raw_prog_a1.0", locality="progress", progress_type="stage", alpha=1.0, beta=0.0, scale_mode="raw"),
        ScoreConfig(name="B2_raw_stage_a1.0", locality="stage", progress_type="stage", stage_back=1, stage_fwd=1, alpha=1.0, beta=0.0, scale_mode="raw"),
        ScoreConfig(name="B2_z_prog_a0.5", locality="progress", progress_type="stage", alpha=0.5, beta=0.0, scale_mode="zscore"),
        ScoreConfig(name="B2_z_stage_a0.5", locality="stage", progress_type="stage", stage_back=1, stage_fwd=1, alpha=0.5, beta=0.0, scale_mode="zscore"),
        ScoreConfig(name="B1_history_segments_time", locality="segments", progress_type="time"),
        ScoreConfig(name="B2_history_segments_time_a0.5", locality="segments", progress_type="time", alpha=0.5, scale_mode="zscore"),
        # B3: Local kNN + Progress + Uncertainty  [J = d_local - alpha * Delta_P + beta * U]
        ScoreConfig(name="B3_raw_prog_a1.0_b0.25", locality="progress", progress_type="stage", alpha=1.0, beta=0.25, scale_mode="raw"),
        ScoreConfig(name="B3_raw_prog_a1.0_b0.5", locality="progress", progress_type="stage", alpha=1.0, beta=0.5, scale_mode="raw"),
        ScoreConfig(name="B3_raw_stage_a1.0_b0.25", locality="stage", progress_type="stage", stage_back=1, stage_fwd=1, alpha=1.0, beta=0.25, scale_mode="raw"),
        ScoreConfig(name="B3_z_prog_a0.5_b0.25", locality="progress", progress_type="stage", alpha=0.5, beta=0.25, scale_mode="zscore"),
        ScoreConfig(name="B3_z_stage_a0.5_b0.25", locality="stage", progress_type="stage", stage_back=1, stage_fwd=1, alpha=0.5, beta=0.25, scale_mode="zscore"),
        ScoreConfig(name="B3_z_stage_a0.5_b0.25_m0.25", locality="stage", progress_type="stage", stage_back=1, stage_fwd=1, alpha=0.5, beta=0.25, scale_mode="zscore", uncertainty_mode="excess_over_fifo", fifo_margin=0.25),
    ]
