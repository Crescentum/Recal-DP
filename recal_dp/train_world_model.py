#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean Trainer for Lightweight Action-Conditioned Multi-Horizon Forward World Model.

Trains strictly on clean expert demonstrations (90/10 demo-level train/val split,
zero test or perturbation trajectories) for:
  1. Low-Dim Robomimic (`tool_hang`, `square`, `can`):
       exo = obs[:-9] (object state), prop = obs[-9:] (eef_pos, eef_quat, gripper)
  2. Dual-View RGB LIBERO-10 (`task_id` in {2, 3, 4, 8}):
       exo = 256-D deterministic center-cropped SpatialSoftmax keypoints
             [agentview_kp(128), eye_in_hand_kp(128)] from frozen policy obs_encoder
       prop = 8-D [ee_pos(3), ee_ori(3), gripper_states(2)]
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from recal_dp.models.forward_world_model import ActionConditionedWorldModel
from recal_dp.models.visual_encoder import MultiViewVisualObsEncoder


class MultiHorizonTransitionDataset(Dataset):
    """Samples (t-k-1, t-k, t, a[t-k:t]) tuples simultaneously across all horizons k in (1, 4, 8)."""

    def __init__(
        self,
        episodes: List[Dict[str, np.ndarray]],
        horizons: Tuple[int, ...] = (1, 4, 8),
    ):
        self.episodes = episodes
        self.horizons = tuple(int(k) for k in horizons)
        self.max_k = max(self.horizons)
        self.samples: List[Tuple[int, int]] = []
        for ep_idx, ep in enumerate(self.episodes):
            T = len(ep["action"])
            for t in range(self.max_k + 1, T):
                self.samples.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx, t = self.samples[idx]
        ep = self.episodes[ep_idx]
        exo = ep["exo"]
        prop = ep["prop"]
        act = ep["action"]
        out: Dict[str, torch.Tensor] = {
            "v_next": torch.from_numpy(exo[t]),
            "p_next": torch.from_numpy(prop[t]),
        }
        for k in self.horizons:
            out[f"v_prev_{k}"] = torch.from_numpy(exo[t - k - 1])
            out[f"v_curr_{k}"] = torch.from_numpy(exo[t - k])
            out[f"p_prev_{k}"] = torch.from_numpy(prop[t - k - 1])
            out[f"p_curr_{k}"] = torch.from_numpy(prop[t - k])
            out[f"acts_{k}"] = torch.from_numpy(act[t - k : t])
        return out


def split_episodes(episodes: List[Dict[str, np.ndarray]], val_ratio: float = 0.1, seed: int = 42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(episodes))
    n_val = max(1, int(round(len(episodes) * val_ratio)))
    val_set = set(perm[:n_val].tolist())
    tr = [e for i, e in enumerate(episodes) if i not in val_set]
    va = [e for i, e in enumerate(episodes) if i in val_set]
    return tr, va


def load_robomimic_episodes(ds_path: str) -> Tuple[List[Dict[str, np.ndarray]], int, int]:
    obs_keys = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
    episodes: List[Dict[str, np.ndarray]] = []
    with h5py.File(ds_path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))
        for dk in keys:
            grp = f["data"][dk]
            obs_grp = grp["obs"]
            parts = [obs_grp[k][:].astype(np.float32) for k in obs_keys]
            exo = parts[0]  # object state
            prop = np.concatenate(parts[1:], axis=-1)  # 3 + 4 + 2 = 9D proprio
            act = grp["actions"][:].astype(np.float32)
            T = min(len(exo), len(prop), len(act))
            episodes.append({"exo": exo[:T], "prop": prop[:T], "action": act[:T]})
    return episodes, int(episodes[0]["exo"].shape[-1]), int(episodes[0]["prop"].shape[-1])


@torch.no_grad()
def extract_visual_keypoints_batch(
    obs_encoder: MultiViewVisualObsEncoder,
    ag_rgb: torch.Tensor,
    ey_rgb: torch.Tensor,
) -> torch.Tensor:
    """Deterministic center-cropped SpatialSoftmax keypoints [ag_kp(128), ey_kp(128)] -> (N, 256)."""
    obs_encoder.eval()
    kp_ag = obs_encoder.rgb_encoders["agentview_rgb"](ag_rgb)
    kp_ey = obs_encoder.rgb_encoders["eye_in_hand_rgb"](ey_rgb)
    return torch.cat([kp_ag, kp_ey], dim=-1)


def load_frozen_libero_obs_encoder(
    root: Path,
    suite: str,
    task_id: int,
    encoder_source: str,
    device: torch.device,
    visual_ckpt_override: str = None,
) -> Tuple[MultiViewVisualObsEncoder, str]:
    if encoder_source == "stage_dp":
        ckpt_path = visual_ckpt_override or str(
            root / f"checkpoints/visual_stage_dp_{suite}_task{task_id}/latest.pt"
        )
    else:
        base_dir = root / f"checkpoints/baseline1_dp_{suite}_task{task_id}_visual"
        default_p = base_dir / "best.pt"
        if not default_p.exists():
            default_p = base_dir / "latest.pt"
        ckpt_path = visual_ckpt_override or str(default_p)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt.get("ema_policy_state_dict", ckpt.get("policy_state_dict"))
    enc_sd = {k[len("obs_encoder.") :]: v for k, v in sd.items() if k.startswith("obs_encoder.")}

    # Infer exact num_kp and out_dim directly from checkpoint tensors (handles both num_kp=32 and 64)
    kp_key = "rgb_encoders.agentview_rgb.spatial_softmax.conv_kp.weight"
    num_kp = int(enc_sd[kp_key].shape[0]) if kp_key in enc_sd else int(ckpt.get("num_kp", 32))
    fus_key = "fusion_mlp.0.weight"
    out_dim = int(enc_sd[fus_key].shape[0]) if fus_key in enc_sd else int(ckpt.get("obs_feat_dim", 256))

    enc = MultiViewVisualObsEncoder(
        camera_names=("agentview_rgb", "eye_in_hand_rgb"),
        proprio_dim=8,
        num_kp=num_kp,
        out_dim=out_dim,
        pretrained=False,
        use_group_norm=True,
        crop_size=(116, 116),
    ).to(device)
    enc.load_state_dict(enc_sd, strict=True)
    enc.eval()
    return enc, ckpt_path


@torch.no_grad()
def load_libero_visual_episodes(
    root: Path,
    suite: str,
    task_id: int,
    encoder_source: str,
    device: torch.device,
    visual_ckpt_override: str = None,
    encode_batch: int = 256,
) -> Tuple[List[Dict[str, np.ndarray]], int, int, str]:
    from recal_dp.env.libero_adapter import get_libero_task_info

    info = get_libero_task_info(suite_name=suite, task_id=task_id)
    enc, ckpt_used = load_frozen_libero_obs_encoder(
        root, suite, task_id, encoder_source, device, visual_ckpt_override
    )
    t0 = time.time()
    episodes: List[Dict[str, np.ndarray]] = []
    with h5py.File(info["hdf5_path"], "r") as f:
        keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))
        for dk in keys:
            grp = f["data"][dk]
            obs_grp = grp["obs"]
            ag_raw = obs_grp["agentview_rgb"][:]  # (T, H, W, 3) uint8
            ey_raw = obs_grp["eye_in_hand_rgb"][:]
            T = len(ag_raw)
            kps_list = []
            for s in range(0, T, encode_batch):
                ag = torch.from_numpy(
                    np.transpose(ag_raw[s : s + encode_batch], (0, 3, 1, 2)).astype(np.float32) / 255.0
                ).to(device)
                ey = torch.from_numpy(
                    np.transpose(ey_raw[s : s + encode_batch], (0, 3, 1, 2)).astype(np.float32) / 255.0
                ).to(device)
                kps_list.append(extract_visual_keypoints_batch(enc, ag, ey).cpu().numpy())
            exo = np.concatenate(kps_list, axis=0).astype(np.float32)
            prop = np.concatenate(
                [
                    obs_grp["ee_pos"][:].astype(np.float32),
                    obs_grp["ee_ori"][:].astype(np.float32),
                    obs_grp["gripper_states"][:].astype(np.float32),
                ],
                axis=-1,
            )
            act = grp["actions"][:].astype(np.float32)
            episodes.append({"exo": exo[:T], "prop": prop[:T], "action": act[:T]})
    print(
        f"[WM-Encode] Encoded {len(episodes)} LIBERO {suite} task{task_id} demos ({encoder_source}) in {time.time() - t0:.1f}s | exo_dim={episodes[0]['exo'].shape[-1]}",
        flush=True,
    )
    return episodes, int(episodes[0]["exo"].shape[-1]), int(episodes[0]["prop"].shape[-1]), ckpt_used


def compute_delta_arrays(episodes: List[Dict[str, np.ndarray]], horizons: Tuple[int, ...]):
    d_exo, d_prop = {}, {}
    for k in horizons:
        de_list = [ep["exo"][k:] - ep["exo"][:-k] for ep in episodes if len(ep["exo"]) > k]
        dp_list = [ep["prop"][k:] - ep["prop"][:-k] for ep in episodes if len(ep["prop"]) > k]
        d_exo[k] = np.concatenate(de_list, axis=0)
        d_prop[k] = np.concatenate(dp_list, axis=0)
    return d_exo, d_prop


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", choices=["robomimic", "libero"], default="robomimic")
    p.add_argument("--task", choices=["square", "can", "tool_hang"], default="tool_hang")
    p.add_argument("--dtype", choices=["ph", "mh"], default="ph")
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--task_id", type=int, default=2)
    p.add_argument("--encoder_source", choices=["stage_dp", "vanilla_dp"], default="stage_dp")
    p.add_argument("--visual_ckpt", default=None)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = Path(os.environ.get("RECAL_DP_ROOT", str(Path(__file__).resolve().parents[1])))
    device = torch.device(args.device)
    horizons = (1, 4, 8)

    if args.benchmark == "robomimic":
        ds_path = str(root / f"data/robomimic/datasets/{args.task}/{args.dtype}/low_dim.hdf5")
        episodes, exo_dim, prop_dim = load_robomimic_episodes(ds_path)
        wrist_slice = None
        encoder_ckpt_used = None
        out_dir = (
            Path(args.output_dir)
            if args.output_dir
            else (root / f"checkpoints/world_model_{args.task}_{args.dtype}_seed{args.seed}")
        )
        tag = f"{args.task}_{args.dtype}"
    else:
        episodes, exo_dim, prop_dim, encoder_ckpt_used = load_libero_visual_episodes(
            root, args.suite, args.task_id, args.encoder_source, device, args.visual_ckpt
        )
        half = exo_dim // 2
        wrist_slice = (half, exo_dim)
        out_dir = (
            Path(args.output_dir)
            if args.output_dir
            else (
                root
                / f"checkpoints/world_model_{args.suite}_task{args.task_id}_{args.encoder_source}_seed{args.seed}"
            )
        )
        tag = f"{args.suite}_task{args.task_id}_{args.encoder_source}"

    out_dir.mkdir(parents=True, exist_ok=True)
    tr_eps, va_eps = split_episodes(episodes, val_ratio=0.1, seed=args.seed)
    tr_ds = MultiHorizonTransitionDataset(tr_eps, horizons=horizons)
    va_ds = MultiHorizonTransitionDataset(va_eps, horizons=horizons)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=1, pin_memory=True)

    model = ActionConditionedWorldModel(
        exo_dim=exo_dim,
        prop_dim=prop_dim,
        action_dim=7,
        horizons=horizons,
        hidden_dim=args.hidden_dim,
        dropout=0.05,
        wrist_slice=wrist_slice,
    ).to(device)

    exo_all = np.concatenate([e["exo"] for e in tr_eps], axis=0)
    prop_all = np.concatenate([e["prop"] for e in tr_eps], axis=0)
    act_all = np.concatenate([e["action"] for e in tr_eps], axis=0)
    d_exo_by_k, d_prop_by_k = compute_delta_arrays(tr_eps, horizons)
    model.set_stats(exo_all, prop_all, act_all, d_exo_by_k, d_prop_by_k)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[TrainWM | {tag}] tr_demos={len(tr_eps)} va_demos={len(va_eps)} tr_samples={len(tr_ds)} | params={n_params:,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val = float("inf")
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in tr_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            loss = 0.0
            for k in horizons:
                lk, _, _ = model.compute_horizon_loss(
                    k,
                    batch[f"v_prev_{k}"],
                    batch[f"v_curr_{k}"],
                    batch["v_next"],
                    batch[f"p_prev_{k}"],
                    batch[f"p_curr_{k}"],
                    batch["p_next"],
                    batch[f"acts_{k}"],
                )
                loss = loss + lk
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            tr_loss += float(loss.item())
        scheduler.step()
        tr_loss /= max(1, len(tr_loader))

        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            model.eval()
            va_loss, va_mse, va_e8, va_p4 = 0.0, 0.0, 0.0, 0.0
            with torch.no_grad():
                for batch in va_loader:
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    loss = 0.0
                    bmse = 0.0
                    for k in horizons:
                        lk, me, mp = model.compute_horizon_loss(
                            k,
                            batch[f"v_prev_{k}"],
                            batch[f"v_curr_{k}"],
                            batch["v_next"],
                            batch[f"p_prev_{k}"],
                            batch[f"p_curr_{k}"],
                            batch["p_next"],
                            batch[f"acts_{k}"],
                        )
                        loss = loss + lk
                        bmse += 0.5 * (me + mp)
                        if k == 8:
                            va_e8 += me
                        if k == 4:
                            va_p4 += mp
                    va_loss += float(loss.item())
                    va_mse += bmse / len(horizons)
            va_loss /= max(1, len(va_loader))
            va_mse /= max(1, len(va_loader))
            va_e8 /= max(1, len(va_loader))
            va_p4 /= max(1, len(va_loader))
            if va_mse < best_val:
                best_val = va_mse
                torch.save(
                    {
                        "epoch": ep,
                        "benchmark": args.benchmark,
                        "tag": tag,
                        "exo_dim": exo_dim,
                        "prop_dim": prop_dim,
                        "action_dim": 7,
                        "horizons": horizons,
                        "hidden_dim": args.hidden_dim,
                        "dropout": 0.05,
                        "wrist_slice": wrist_slice,
                        "encoder_source": args.encoder_source if args.benchmark == "libero" else None,
                        "encoder_ckpt": encoder_ckpt_used,
                        "best_val_mse": best_val,
                        "model_state_dict": model.state_dict(),
                    },
                    out_dir / "best.pt",
                )
            print(
                f"[TrainWM | {tag}] Ep {ep:3d}/{args.epochs} | tr={tr_loss:.4f} | va_nll={va_loss:.4f} | va_mse={va_mse:.4f} | e8={va_e8:.4f} | p4={va_p4:.4f} | best_mse={best_val:.4f}",
                flush=True,
            )

    print(
        f"[TrainWM | {tag}] Done in {time.time() - t_start:.1f}s | saved -> {out_dir / 'best.pt'}", flush=True
    )


if __name__ == "__main__":
    main()
