#!/usr/bin/env python3
"""
Task A2 Starter: Automatic 5-Stage & Intra-Stage Progress Annotation for Robomimic (Square & Can).
Writes Contract-1 fields directly into HDF5:
  data/demo_i/obs/stage_id       : (T, 1) int64   in {0, 1, 2, 3, 4}
  data/demo_i/obs/stage_progress : (T, 1) float32 in [0.0, 1.0]
"""
import argparse
import shutil
import h5py
import numpy as np


def segment_trajectory(eef_pos: np.ndarray, grip_qpos: np.ndarray, obj_state: np.ndarray, task: str):
    """
    Deterministic 5-stage segmentation from offline ground-truth states:
      Stage 0: Approach           (far from object, gripper open)
      Stage 1: Align & Grasp      (near object, closing fingers until lifted)
      Stage 2: Lift & Transport   (object lifted, moving horizontally toward target)
      Stage 3: Precision Insert   (aligned horizontally over target, descending/seating)
      Stage 4: Release & Finish   (gripper opening / object seated at goal)
    """
    T = eef_pos.shape[0]
    obj_pos = obj_state[:, :3]  # first 3 dims of robomimic 'object' obs are object xyz
    z_init = float(np.median(obj_pos[:5, 2]))
    goal_xy = obj_pos[-1, :2]   # expert demo ends at target peg/bin xy

    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos, axis=-1)
    dist_obj_goal_xy = np.linalg.norm(obj_pos[:, :2] - goal_xy[None, :], axis=-1)
    grip_width = np.abs(grip_qpos[:, 0] - grip_qpos[:, 1]) if grip_qpos.shape[-1] >= 2 else grip_qpos[:, 0]
    grip_mid = 0.5 * (float(np.max(grip_width)) + float(np.min(grip_width)))

    d_reach = 0.065 if task == "square" else 0.075
    d_align = 0.035 if task == "square" else 0.050
    z_lift = z_init + 0.015

    # Identify key transition indices monotonically along expert trajectory
    near_idxs = np.where(dist_eef_obj <= d_reach)[0]
    t1 = int(near_idxs[0]) if len(near_idxs) > 0 else int(0.2 * T)

    lifted_idxs = np.where((np.arange(T) >= t1) & (obj_pos[:, 2] > z_lift))[0]
    t2 = int(lifted_idxs[0]) if len(lifted_idxs) > 0 else min(T - 3, int(0.4 * T))

    aligned_idxs = np.where((np.arange(T) >= t2) & (dist_obj_goal_xy <= d_align))[0]
    t3 = int(aligned_idxs[0]) if len(aligned_idxs) > 0 else min(T - 2, int(0.75 * T))

    release_idxs = np.where((np.arange(T) >= t3) & (grip_width > grip_mid))[0]
    t4 = int(release_idxs[0]) if len(release_idxs) > 0 else max(t3 + 1, T - max(5, int(0.08 * T)))

    # Enforce strict ordering 0 < t1 < t2 < t3 < t4 < T
    t1 = int(np.clip(t1, 1, max(1, T - 4)))
    t2 = int(np.clip(max(t2, t1 + 1), 2, max(2, T - 3)))
    t3 = int(np.clip(max(t3, t2 + 1), 3, max(3, T - 2)))
    t4 = int(np.clip(max(t4, t3 + 1), 4, max(4, T - 1)))

    bounds = [0, t1, t2, t3, t4, T]
    stage_id = np.zeros((T, 1), dtype=np.int64)
    stage_progress = np.zeros((T, 1), dtype=np.float32)

    for s in range(5):
        s_start, s_end = bounds[s], bounds[s + 1]
        if s_end > s_start:
            stage_id[s_start:s_end, 0] = s
            denom = max(1, s_end - s_start - 1)
            stage_progress[s_start:s_end, 0] = np.linspace(0.0, 1.0, s_end - s_start, dtype=np.float32) if denom > 0 else 1.0

    return stage_id, stage_progress


def annotate_hdf5(src_path: str, dst_path: str, task: str):
    if src_path != dst_path:
        shutil.copyfile(src_path, dst_path)
    with h5py.File(dst_path, "r+") as f:
        demos = sorted(list(f["data"].keys()), key=lambda x: int(x.split("_")[1]))
        counts = np.zeros(5, dtype=np.int64)
        for ep in demos:
            obs = f["data"][ep]["obs"]
            eef_pos = obs["robot0_eef_pos"][:]
            grip_qpos = obs["robot0_gripper_qpos"][:]
            obj_state = obs["object"][:]
            s_id, s_prog = segment_trajectory(eef_pos, grip_qpos, obj_state, task)
            for k, arr in [("stage_id", s_id), ("stage_progress", s_prog)]:
                if k in obs:
                    del obs[k]
                obs.create_dataset(k, data=arr, compression="gzip")
            for s in range(5):
                counts[s] += int(np.sum(s_id == s))
        print(f"[ANNOTATED] {dst_path} | Demos: {len(demos)} | Frame counts per stage 0..4: {counts.tolist()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input HDF5 path")
    parser.add_argument("--output", default=None, help="Output HDF5 path (in-place if omitted)")
    parser.add_argument("--task", choices=["square", "can"], required=True)
    args = parser.parse_args()
    annotate_hdf5(args.input, args.output or args.input, args.task)
