# -*- coding: utf-8 -*-
"""Unified LIBERO-Long Data & Closed-Loop Environment Adapter for HS-DP.

Provides:
  1. LiberoStageLowdimDataset  : Drop-in PyTorch Dataset + LinearNormalizer for
                                 Low-Level StageDiffusionUnetLowdimPolicy.
  2. LiberoMultimodalDataset   : Dual-camera RGB (agentview + eye_in_hand) +
                                 proprioception + stage/progress Dataset for
                                 Visual HS-DP (ResNet-18 + Spatial Softmax).
  3. LiberoHSDPWrapper         : Closed-loop headless LIBERO simulator wrapper
                                 with exact HDF5 observation parity and
                                 mid-trajectory slip/impulse perturbations.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from diffusion_policy.model.common.normalizer import (
    LinearNormalizer,
    SingleFieldLinearNormalizer,
)

try:
    from robosuite.utils.transform_utils import quat2axisangle
except ImportError:
    quat2axisangle = None


def get_hsdp_root() -> Path:
    return Path(os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[2])))


def get_libero_task_info(
    suite_name: str = "libero_10",
    task_id: int = 0,
    data_root: Optional[Path] = None,
) -> Dict:
    """Resolve LIBERO task metadata, BDDL file path, HDF5 path, and canonical init states."""
    from libero.libero import benchmark, get_libero_path

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    root = Path(data_root) if data_root is not None else (get_hsdp_root() / "data" / "libero")
    hdf5_path = root / suite_name / f"{task.name}_demo.hdf5"
    init_states = suite.get_task_init_states(task_id)
    return {
        "suite_name": suite_name,
        "task_id": task_id,
        "task_name": task.name,
        "language": task.language,
        "bddl_file": bddl_file,
        "hdf5_path": str(hdf5_path),
        "init_states": init_states,
    }


def _split_demo_keys(demo_keys: List[str], split: str, val_ratio: float, seed: int) -> List[str]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(demo_keys))
    n_val = max(1, int(round(len(demo_keys) * val_ratio)))
    val_idx = set(perm[:n_val].tolist())
    if split == "val":
        return [k for i, k in enumerate(demo_keys) if i in val_idx]
    elif split == "train":
        return [k for i, k in enumerate(demo_keys) if i not in val_idx]
    elif split == "all":
        return list(demo_keys)
    raise ValueError(f"Unknown split: {split}")


class LiberoStageLowdimDataset(Dataset):
    """Low-dim + stage-conditioned trajectory chunk dataset for LIBERO-Long.

    Produces batches compatible with `StageDiffusionUnetLowdimPolicy`:
      - batch["obs"]           : (horizon, obs_dim + 1) float32 where last dim = stage_id
      - batch["action"]        : (horizon, 7) float32
      - batch["stage_id"]      : (horizon,) int64
      - batch["stage_progress"]: (horizon,) float32
    """

    def __init__(
        self,
        hdf5_path: str,
        horizon: int = 16,
        pad_before: int = 1,
        pad_after: int = 7,
        split: str = "train",
        val_ratio: float = 0.1,
        seed: int = 42,
    ):
        self.hdf5_path = str(hdf5_path)
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

        self.episodes: List[Dict[str, np.ndarray]] = []
        self.indices: List[Tuple[int, int]] = []  # (ep_idx, start_offset_in_padded)

        with h5py.File(self.hdf5_path, "r") as f:
            all_keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))
            use_keys = _split_demo_keys(all_keys, split, val_ratio, seed)

            for dk in use_keys:
                grp = f["data"][dk]
                obs_grp = grp["obs"]
                if "lowdim_obs" not in obs_grp or "stage_id" not in obs_grp:
                    raise RuntimeError(
                        f"{self.hdf5_path} is missing obs/lowdim_obs or obs/stage_id. "
                        "Run `python scripts/annotate_libero_stages.py --suite libero_10` first."
                    )
                lowdim = obs_grp["lowdim_obs"][:].astype(np.float32)
                stage_id = obs_grp["stage_id"][:].reshape(-1).astype(np.int64)
                stage_prog = obs_grp["stage_progress"][:].reshape(-1).astype(np.float32)
                actions = grp["actions"][:].astype(np.float32)
                T = len(actions)

                ep_idx = len(self.episodes)
                self.episodes.append(
                    {
                        "obs": lowdim,
                        "action": actions,
                        "stage_id": stage_id,
                        "stage_progress": stage_prog,
                    }
                )
                # Valid window start positions in [-pad_before, T - horizon + pad_after]
                max_start = T - horizon + pad_after
                for s in range(-pad_before, max_start + 1):
                    self.indices.append((ep_idx, s))

        self.obs_dim = int(self.episodes[0]["obs"].shape[-1])
        self.action_dim = int(self.episodes[0]["action"].shape[-1])

    def get_normalizer(self) -> LinearNormalizer:
        all_obs = np.concatenate([ep["obs"] for ep in self.episodes], axis=0)
        all_act = np.concatenate([ep["action"] for ep in self.episodes], axis=0)
        normalizer = LinearNormalizer()
        normalizer["obs"] = SingleFieldLinearNormalizer.create_fit(all_obs)
        normalizer["action"] = SingleFieldLinearNormalizer.create_fit(all_act)
        return normalizer

    def __len__(self) -> int:
        return len(self.indices)

    def _slice_padded(self, arr: np.ndarray, start: int) -> np.ndarray:
        T = arr.shape[0]
        idxs = np.clip(np.arange(start, start + self.horizon), 0, T - 1)
        return arr[idxs]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx, start = self.indices[idx]
        ep = self.episodes[ep_idx]
        obs = self._slice_padded(ep["obs"], start)  # (H, D)
        act = self._slice_padded(ep["action"], start)  # (H, 7)
        stg = self._slice_padded(ep["stage_id"], start)  # (H,)
        prg = self._slice_padded(ep["stage_progress"], start)  # (H,)

        obs_with_stage = np.concatenate([obs, stg[:, None].astype(np.float32)], axis=-1)
        return {
            "obs": torch.from_numpy(obs_with_stage),
            "action": torch.from_numpy(act),
            "stage_id": torch.from_numpy(stg),
            "stage_progress": torch.from_numpy(prg),
        }


class LiberoMultimodalDataset(Dataset):
    """Dual-view RGB + Proprioception + Stage/Progress Dataset for Visual HS-DP.

    Lazily loads RGB frames from HDF5 to keep RAM footprint small across 10 tasks.
    Returns:
      - "agentview_rgb"   : (n_obs_steps, 3, H, W) float32 in [0, 1]
      - "eye_in_hand_rgb" : (n_obs_steps, 3, H, W) float32 in [0, 1]
      - "proprio"         : (n_obs_steps, 8) float32 ([ee_pos(3), ee_ori(3), gripper(2)])
      - "action"          : (horizon, 7) float32
      - "stage_id"        : (horizon,) int64
      - "stage_progress"  : (horizon,) float32
    """

    def __init__(
        self,
        hdf5_path: str,
        horizon: int = 16,
        n_obs_steps: int = 2,
        pad_before: int = 1,
        pad_after: int = 7,
        split: str = "train",
        val_ratio: float = 0.1,
        seed: int = 42,
    ):
        self.hdf5_path = str(hdf5_path)
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.pad_before = pad_before
        self.pad_after = pad_after
        self._h5: Optional[h5py.File] = None

        self.demo_meta: List[Dict] = []
        self.indices: List[Tuple[int, int]] = []

        with h5py.File(self.hdf5_path, "r") as f:
            all_keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))
            use_keys = _split_demo_keys(all_keys, split, val_ratio, seed)
            for dk in use_keys:
                grp = f["data"][dk]
                obs_grp = grp["obs"]
                T = grp["actions"].shape[0]
                proprio = np.concatenate(
                    [
                        obs_grp["ee_pos"][:].astype(np.float32),
                        obs_grp["ee_ori"][:].astype(np.float32),
                        obs_grp["gripper_states"][:].astype(np.float32),
                    ],
                    axis=-1,
                )
                ep_idx = len(self.demo_meta)
                self.demo_meta.append(
                    {
                        "demo_key": dk,
                        "length": T,
                        "proprio": proprio,
                        "action": grp["actions"][:].astype(np.float32),
                        "stage_id": obs_grp["stage_id"][:].reshape(-1).astype(np.int64),
                        "stage_progress": obs_grp["stage_progress"][:].reshape(-1).astype(np.float32),
                    }
                )
                max_start = T - horizon + pad_after
                for s in range(-pad_before, max_start + 1):
                    self.indices.append((ep_idx, s))

    def _get_h5(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.hdf5_path, "r", swmr=True)
        return self._h5

    def get_normalizer(self) -> LinearNormalizer:
        all_p = np.concatenate([m["proprio"] for m in self.demo_meta], axis=0)
        all_a = np.concatenate([m["action"] for m in self.demo_meta], axis=0)
        normalizer = LinearNormalizer()
        normalizer["proprio"] = SingleFieldLinearNormalizer.create_fit(all_p)
        normalizer["action"] = SingleFieldLinearNormalizer.create_fit(all_a)
        return normalizer

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx, start = self.indices[idx]
        meta = self.demo_meta[ep_idx]
        T = meta["length"]

        h_idxs = np.clip(np.arange(start, start + self.horizon), 0, T - 1)
        o_idxs = h_idxs[: self.n_obs_steps]

        h5f = self._get_h5()
        obs_grp = h5f["data"][meta["demo_key"]]["obs"]
        # Read individual frame indices safely (h5py requires strictly increasing unique indices)
        uniq_o, inv_o = np.unique(o_idxs, return_inverse=True)
        ag_u = obs_grp["agentview_rgb"][uniq_o]
        ey_u = obs_grp["eye_in_hand_rgb"][uniq_o]
        ag = np.transpose(ag_u[inv_o], (0, 3, 1, 2)).astype(np.float32) / 255.0
        ey = np.transpose(ey_u[inv_o], (0, 3, 1, 2)).astype(np.float32) / 255.0

        return {
            "agentview_rgb": torch.from_numpy(ag),
            "eye_in_hand_rgb": torch.from_numpy(ey),
            "proprio": torch.from_numpy(meta["proprio"][o_idxs]),
            "action": torch.from_numpy(meta["action"][h_idxs]),
            "stage_id": torch.from_numpy(meta["stage_id"][h_idxs]),
            "stage_progress": torch.from_numpy(meta["stage_progress"][h_idxs]),
        }


class LiberoHSDPWrapper:
    """Closed-loop LIBERO-Long simulator wrapper with exact HDF5 obs parity & perturbation injection."""

    def __init__(
        self,
        suite_name: str = "libero_10",
        task_id: int = 0,
        camera_size: int = 128,
        use_camera_obs: bool = True,
        perturbation: str = "none",  # "none" | "slip" | "eef_impulse"
        perturb_step: int = 90,
        perturb_duration: int = 8,
        lift_thresh_dz: float = 0.035,
        physics_triggered_slip: bool = True,
        seed: int = 0,
    ):
        from libero.libero.envs import OffScreenRenderEnv

        self.info = get_libero_task_info(suite_name=suite_name, task_id=task_id)
        self.env = OffScreenRenderEnv(
            bddl_file_name=self.info["bddl_file"],
            camera_heights=camera_size,
            camera_widths=camera_size,
            has_renderer=False,
            has_offscreen_renderer=use_camera_obs,
            use_camera_obs=use_camera_obs,
        )
        if hasattr(self.env, "env") and hasattr(self.env.env, "horizon"):
            self.env.env.horizon = max(int(self.env.env.horizon), 1000)
        self.env.seed(seed)
        self.init_states = self.info["init_states"]
        self.use_camera_obs = use_camera_obs
        self.perturbation = perturbation
        self.perturb_step = int(perturb_step)
        self.perturb_duration = int(perturb_duration)
        self.lift_thresh_dz = float(lift_thresh_dz)
        self.physics_triggered_slip = bool(physics_triggered_slip)
        self.step_count = 0
        self.perturb_triggered = False
        self.perturbation_step = -1
        self.slip_steps_remaining = 0
        self.target_pos_keys: List[str] = []
        self.init_obj_z: Dict[str, float] = {}

    def _extract_lowdim(self, obs_dict: Dict) -> np.ndarray:
        """Build [ee_pos(3), ee_ori(3), gripper_qpos(2), object_state(D_obj)] matching HDF5."""
        ee_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
        ee_quat = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float32)
        if quat2axisangle is not None:
            ee_ori = np.asarray(quat2axisangle(ee_quat), dtype=np.float32)
        else:
            ee_ori = ee_quat[:3].astype(np.float32)
        gripper = np.asarray(obs_dict["robot0_gripper_qpos"], dtype=np.float32)
        obj_state = np.asarray(obs_dict["object-state"], dtype=np.float32)
        return np.concatenate([ee_pos, ee_ori, gripper, obj_state], axis=-1)

    def extract_visual_obs(self, obs_dict: Dict) -> Dict[str, np.ndarray]:
        """Build dual-view RGB (3,H,W) float32 [0,1] + 8D proprio matching LiberoMultimodalDataset."""
        ee_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
        ee_quat = np.asarray(obs_dict["robot0_eef_quat"], dtype=np.float32)
        ee_ori = (
            np.asarray(quat2axisangle(ee_quat), dtype=np.float32)
            if quat2axisangle is not None
            else ee_quat[:3].astype(np.float32)
        )
        gripper = np.asarray(obs_dict["robot0_gripper_qpos"], dtype=np.float32)
        proprio = np.concatenate([ee_pos, ee_ori, gripper], axis=-1)
        ag = np.transpose(obs_dict["agentview_image"], (2, 0, 1)).astype(np.float32) / 255.0
        ey = np.transpose(obs_dict["robot0_eye_in_hand_image"], (2, 0, 1)).astype(np.float32) / 255.0
        return {"agentview_rgb": ag, "eye_in_hand_rgb": ey, "proprio": proprio}

    def _eval_bddl_subgoals(self) -> np.ndarray:
        be = self.env.env
        gps = be.parsed_problem["goal_state"]
        return np.array([1 if be._eval_predicate(gp) else 0 for gp in gps], dtype=np.uint8)

    def reset(self, init_state_idx: Optional[int] = 0) -> Tuple[np.ndarray, Dict]:
        self.step_count = 0
        self.perturb_triggered = False
        self.perturbation_step = -1
        self.slip_steps_remaining = 0
        obs_dict = self.env.reset()
        if init_state_idx is not None:
            idx = int(init_state_idx) % len(self.init_states)
            obs_dict = self.env.set_init_state(self.init_states[idx])
            # Settle physics for 10 zero-action frames (standard LIBERO eval protocol)
            for _ in range(10):
                obs_dict, _, _, _ = self.env.step([0.0] * 6 + [-1.0])

        # Identify movable goal objects strictly for environment-side perturbation triggering
        be = self.env.env
        tkeys: List[str] = []
        for gp in be.parsed_problem.get("goal_state", []):
            if len(gp) >= 2 and gp[0] in ("on", "in"):
                cand = f"{gp[1]}_pos"
                if cand in obs_dict and cand not in tkeys:
                    tkeys.append(cand)
        if not tkeys:
            tkeys = [
                k for k in sorted(obs_dict.keys())
                if k.endswith("_pos") and not k.startswith("robot0") and "_to_robot0" not in k
            ]
        self.target_pos_keys = tkeys
        self.init_obj_z = {k: float(obs_dict[k][2]) for k in self.target_pos_keys}
        return self._extract_lowdim(obs_dict), obs_dict

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        act = np.asarray(action, dtype=np.float64).copy()
        perturbed_now = False

        if self.slip_steps_remaining > 0:
            perturbed_now = True
            if self.perturbation == "slip":
                # Force gripper open + gentle upward release so lifted object drops cleanly onto workspace
                act[:3] = np.array([0.0, 0.0, 0.25], dtype=np.float64)
                act[3:6] = 0.0
                act[6] = -1.0
            elif self.perturbation == "eef_impulse":
                act[:3] = np.array([0.6, -0.5, 0.25], dtype=np.float64)
                act[6] = -1.0
            self.slip_steps_remaining -= 1

        obs_dict, reward, done, info = self.env.step(act)
        self.step_count += 1

        # Trigger once per episode when any target object is physically lifted >= lift_thresh_dz (3.5 cm)
        if self.perturbation != "none" and not self.perturb_triggered:
            if self.physics_triggered_slip and self.init_obj_z:
                eef_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float64)
                for k in self.target_pos_keys:
                    obj_p = np.asarray(obs_dict[k], dtype=np.float64)
                    if (obj_p[2] - self.init_obj_z[k]) >= self.lift_thresh_dz and np.linalg.norm(eef_pos - obj_p) < 0.22:
                        self.perturb_triggered = True
                        self.perturbation_step = self.step_count
                        self.slip_steps_remaining = max(8, self.perturb_duration)
                        break
            elif self.step_count == self.perturb_step:
                self.perturb_triggered = True
                self.perturbation_step = self.step_count
                self.slip_steps_remaining = self.perturb_duration

        success = bool(self.env.check_success())
        info = dict(info)
        info["success"] = success
        info["bddl_subgoals"] = self._eval_bddl_subgoals()
        info["perturbed"] = perturbed_now
        info["perturbation_step"] = self.perturbation_step
        info["slip_active"] = self.slip_steps_remaining > 0
        info["obs_dict"] = obs_dict
        return self._extract_lowdim(obs_dict), float(reward), bool(done or success), info

    def close(self) -> None:
        self.env.close()
