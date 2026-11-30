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
    if task == "tool_hang":
        # Robosuite ToolHang 44D object obs:
        #   [0:7] base, [14:21] frame, [28:35] tool, [42] frame_is_assembled, [43] tool_on_frame
        frame_pos = obj_state[:, 14:17]
        tool_pos = obj_state[:, 28:31]
        frame_assembled = obj_state[:, 42] > 0.5
        tool_on_frame = obj_state[:, 43] > 0.5

        grip_width = np.abs(grip_qpos[:, 0] - grip_qpos[:, 1]) if grip_qpos.shape[-1] >= 2 else grip_qpos[:, 0]
        grip_mid = 0.5 * (float(np.max(grip_width)) + float(np.min(grip_width)))
        frame_z0 = float(np.median(frame_pos[:5, 2]))
        tool_z0 = float(np.median(tool_pos[:5, 2]))

        # t2: persistent frame_is_assembled
        tr_fa = np.where((~frame_assembled[:-1]) & frame_assembled[1:])[0] + 1
        if len(tr_fa) > 0:
            t2 = int(tr_fa[-1])
        else:
            fa_idx = np.where(frame_assembled)[0]
            t2 = int(fa_idx[0]) if len(fa_idx) > 0 else int(0.55 * T)

        # t4: persistent tool_on_frame (after t2)
        tr_tf = np.where((~tool_on_frame[:-1]) & tool_on_frame[1:])[0] + 1
        tr_tf_post = tr_tf[tr_tf > t2]
        if len(tr_tf_post) > 0:
            t4 = int(tr_tf_post[-1])
        else:
            tf_idx = np.where(tool_on_frame & (np.arange(T) > t2))[0]
            t4 = int(tf_idx[0]) if len(tf_idx) > 0 else max(t2 + 4, T - max(8, int(0.05 * T)))

        # t1: grasp/lift frame before t2
        closed_before_t2 = np.where((np.arange(T) >= 10) & (np.arange(T) < t2) & (grip_width < grip_mid))[0]
        lifted_frame = np.where((np.arange(T) >= 10) & (np.arange(T) < t2) & (frame_pos[:, 2] > frame_z0 + 0.015))[0]
        if len(closed_before_t2) > 0:
            t1 = int(closed_before_t2[0])
        elif len(lifted_frame) > 0:
            t1 = int(lifted_frame[0])
        else:
            t1 = int(0.18 * t2)

        # t3: grasp/lift tool between t2 and t4 (after gripper reopens from frame release)
        reopen = np.where((np.arange(T) >= t2) & (np.arange(T) < t4) & (grip_width > grip_mid))[0]
        search_start = int(reopen[0]) if len(reopen) > 0 else t2 + 5
        closed_tool = np.where((np.arange(T) > search_start) & (np.arange(T) < t4) & (grip_width < grip_mid))[0]
        lifted_tool = np.where((np.arange(T) > t2) & (np.arange(T) < t4) & (tool_pos[:, 2] > tool_z0 + 0.015))[0]
        if len(closed_tool) > 0:
            t3 = int(closed_tool[0])
        elif len(lifted_tool) > 0:
            t3 = int(lifted_tool[0])
        else:
            t3 = t2 + max(5, int(0.35 * (t4 - t2)))

        t1 = int(np.clip(t1, 2, max(2, t2 - 4)))
        t2 = int(np.clip(max(t2, t1 + 4), 6, max(6, T - 8)))
        t4 = int(np.clip(max(t4, t2 + 6), 12, max(12, T - 2)))
        t3 = int(np.clip(t3, t2 + 2, max(t2 + 2, t4 - 2)))

        bounds = [0, t1, t2, t3, t4, T]
        stage_id = np.zeros((T, 1), dtype=np.int64)
        stage_progress = np.zeros((T, 1), dtype=np.float32)
        for s in range(5):
            s_start, s_end = bounds[s], bounds[s + 1]
            if s_end > s_start:
                stage_id[s_start:s_end, 0] = s
                denom = max(1, s_end - s_start - 1)
                stage_progress[s_start:s_end, 0] = (
                    np.linspace(0.0, 1.0, s_end - s_start, dtype=np.float32) if denom > 0 else 1.0
                )
        return stage_id, stage_progress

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
    parser.add_argument("--task", choices=["square", "can", "tool_hang"], required=True)
    args = parser.parse_args()
    annotate_hdf5(args.input, args.output or args.input, args.task)
