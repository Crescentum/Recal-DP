#!/usr/bin/env python3
"""Offline BDDL-guided 5-stage & progress annotator for LIBERO-Long (libero_10).

For every demonstration in each LIBERO HDF5 file, replays simulator states without
rendering (~0.05s/demo) to:
  1. Evaluate exact BDDL goal predicates frame-by-frame (`obs/bddl_subgoals`).
  2. Extract simulator low-dim object state (`obs/object_state`) and concatenated
     low-dim observation (`obs/lowdim_obs` = [ee_pos(3), ee_ori(3), gripper(2), object_state]).
  3. Generate unified 5-stage labels (`obs/stage_id` in {0..4}) and normalized
     intra-stage progress (`obs/stage_progress` in [0.0, 1.0]) matching HS-DP Contract 1.

Academic rigor note:
  BDDL predicates and simulator object states are used STRICTLY for offline dataset
  supervision generation. At closed-loop test time, HS-DP predicts (stage_id, progress)
  autonomously from observations via HighLevelStageProgressNet.

Usage:
    source activate_hsdp.sh
    python scripts/annotate_libero_stages.py --suite libero_10
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = ROOT / "data" / "libero"

TWO_SUBGOAL_STAGE_NAMES = [
    "Stage0_Approach_SubGoal1",
    "Stage1_Execute_SubGoal1",
    "Stage2_Transition_Approach_SubGoal2",
    "Stage3_Execute_SubGoal2",
    "Stage4_Release_Finish",
]

SINGLE_SUBGOAL_STAGE_NAMES = [
    "Stage0_Approach_Object",
    "Stage1_Grasp_Lift",
    "Stage2_Transport_Target",
    "Stage3_Precision_Insert",
    "Stage4_Release_Finish",
]


def _last_false_to_true(vec: np.ndarray) -> int:
    """Return index of the final 0->1 transition (handles brief contact bounces)."""
    tr = np.where((vec[:-1] == 0) & (vec[1:] == 1))[0] + 1
    if len(tr) > 0:
        return int(tr[-1])
    ones = np.where(vec == 1)[0]
    return int(ones[0]) if len(ones) > 0 else len(vec) - 1


def _first_grasp_in_window(
    actions: np.ndarray,
    t_start: int,
    t_end: int,
    min_offset: int = 5,
    max_margin: int = 5,
) -> int | None:
    """Find first gripper-close command (action[-1] > 0) inside [t_start, t_end)."""
    lo = min(t_start + min_offset, max(t_start + 1, t_end - 1))
    hi = max(lo + 1, t_end - max_margin)
    if lo >= hi:
        return None
    g_cmd = (actions[:, -1] > 0.0).astype(np.int32)
    # Look for a 0->1 rising edge first
    for t in range(lo, hi):
        if g_cmd[t] == 1 and (t == 0 or g_cmd[t - 1] == 0):
            return int(t)
    # Fallback: already closing inside window after an open phase
    return None


def _compute_progress(stage_ids: np.ndarray) -> np.ndarray:
    """Compute normalized intra-stage progress g_t in [0.0, 1.0] per contiguous segment."""
    T = len(stage_ids)
    progress = np.zeros(T, dtype=np.float32)
    i = 0
    while i < T:
        j = i + 1
        while j < T and stage_ids[j] == stage_ids[i]:
            j += 1
        seg_len = j - i
        if seg_len == 1:
            progress[i] = 1.0
        else:
            progress[i:j] = np.linspace(0.0, 1.0, seg_len, dtype=np.float32)
        i = j
    return progress


def segment_two_subgoal_demo(
    pred_hist: np.ndarray,
    active_cols: List[int],
    actions: np.ndarray,
    obj_states: np.ndarray,
) -> np.ndarray:
    """Segment a 2-subgoal LIBERO-Long trajectory into 5 monotonic stages (0..4)."""
    T = pred_hist.shape[0]
    comp_times = sorted(_last_false_to_true(pred_hist[:, c]) for c in active_cols)
    t_sub1 = int(np.clip(comp_times[0], 10, T - 10))
    t_sub2 = int(np.clip(comp_times[-1], t_sub1 + 6, T - 2))

    # Boundary 0->1: grasp/contact for subgoal 1
    t_g1 = _first_grasp_in_window(actions, 0, t_sub1, min_offset=8, max_margin=5)
    if t_g1 is None:
        t_g1 = max(5, int(0.45 * t_sub1))

    # Boundary 2->3: grasp for subgoal 2, OR for pushing tasks (close drawer/microwave),
    # first frame after t_sub1 where object/fixture state changes significantly
    t_g2 = _first_grasp_in_window(actions, t_sub1, t_sub2, min_offset=5, max_margin=5)
    if t_g2 is None:
        ref = obj_states[t_sub1]
        diffs = np.linalg.norm(obj_states[t_sub1:t_sub2] - ref[None, :], axis=1)
        # Look for motion onset after initial transition
        moved = np.where(diffs > max(0.02, 0.20 * float(diffs.max())))[0]
        if len(moved) > 0 and 5 <= int(moved[0]) <= (t_sub2 - t_sub1 - 5):
            t_g2 = t_sub1 + int(moved[0])
        else:
            t_g2 = t_sub1 + max(3, int(0.45 * (t_sub2 - t_sub1)))

    # Guarantee strictly ordered boundaries: 0 < t_g1 < t_sub1 < t_g2 < t_sub2 < T
    t_g1 = int(np.clip(t_g1, 2, t_sub1 - 2))
    t_g2 = int(np.clip(t_g2, t_sub1 + 2, t_sub2 - 2))

    stages = np.zeros(T, dtype=np.int64)
    stages[0:t_g1] = 0
    stages[t_g1:t_sub1] = 1
    stages[t_sub1:t_g2] = 2
    stages[t_g2:t_sub2] = 3
    stages[t_sub2:T] = 4
    return stages


def segment_single_subgoal_demo(
    pred_hist: np.ndarray,
    active_col: int,
    actions: np.ndarray,
    ee_pos: np.ndarray,
    obj_states: np.ndarray,
) -> np.ndarray:
    """Segment a 1-subgoal precision pick-and-insert task (e.g., Study book->caddy)."""
    T = pred_hist.shape[0]
    t_done = int(np.clip(_last_false_to_true(pred_hist[:, active_col]), 16, T - 2))

    # Stage 0->1: grasp
    t_grasp = _first_grasp_in_window(actions, 0, t_done, min_offset=8, max_margin=10)
    if t_grasp is None:
        t_grasp = max(5, int(0.25 * t_done))

    # Stage 1->2: lifted (EEF rises >= 0.06m above grasp height)
    z0 = ee_pos[t_grasp, 2]
    lifted = np.where(ee_pos[t_grasp:t_done, 2] > z0 + 0.06)[0]
    if len(lifted) > 0:
        t_lift = t_grasp + int(lifted[0])
    else:
        t_lift = t_grasp + max(4, int(0.30 * (t_done - t_grasp)))

    # Stage 2->3: aligned over target (EEF reaches peak height then begins descending)
    post_lift_z = ee_pos[t_lift:t_done, 2]
    if len(post_lift_z) > 6:
        peak_rel = int(np.argmax(post_lift_z))
        # Descend onset after peak
        t_align = t_lift + max(4, min(len(post_lift_z) - 4, peak_rel + 3))
    else:
        t_align = t_lift + max(3, int(0.50 * (t_done - t_lift)))

    # Enforce strict ordering: 0 < t_grasp < t_lift < t_align < t_done < T
    t_grasp = int(np.clip(t_grasp, 2, t_done - 6))
    t_lift = int(np.clip(t_lift, t_grasp + 2, t_done - 4))
    t_align = int(np.clip(t_align, t_lift + 2, t_done - 2))

    stages = np.zeros(T, dtype=np.int64)
    stages[0:t_grasp] = 0
    stages[t_grasp:t_lift] = 1
    stages[t_lift:t_align] = 2
    stages[t_align:t_done] = 3
    stages[t_done:T] = 4
    return stages


def _write_or_replace(grp: h5py.Group, name: str, data: np.ndarray) -> None:
    if name in grp:
        del grp[name]
    grp.create_dataset(name, data=data)


def annotate_task(suite, task_id: int, data_root: Path) -> Dict:
    task = suite.get_task(task_id)
    hdf5_path = data_root / suite.name / f"{task.name}_demo.hdf5"
    if not hdf5_path.exists():
        raise FileNotFoundError(f"Missing HDF5: {hdf5_path}")

    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    env.seed(0)
    env.reset()
    be = env.env
    goal_preds = be.parsed_problem["goal_state"]
    n_preds = len(goal_preds)

    t0 = time.time()
    stage_counts = np.zeros(5, dtype=np.int64)
    total_frames = 0
    lowdim_dim = 0
    obj_dim = 0

    with h5py.File(hdf5_path, "r+") as f:
        demos = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))
        active_cols_global = None

        for dkey in demos:
            dgrp = f["data"][dkey]
            states = dgrp["states"][:]
            actions = dgrp["actions"][:]
            ee_pos = dgrp["obs/ee_pos"][:]
            ee_ori = dgrp["obs/ee_ori"][:]
            gripper = dgrp["obs/gripper_states"][:]
            T = len(states)

            pred_hist = np.zeros((T, n_preds), dtype=np.uint8)
            obj_list = []
            for t in range(T):
                be.sim.set_state_from_flattened(states[t])
                be.sim.forward()
                for j, gp in enumerate(goal_preds):
                    pred_hist[t, j] = 1 if be._eval_predicate(gp) else 0
                obs_now = be._get_observations(force_update=True)
                obj_list.append(obs_now["object-state"].astype(np.float32))

            obj_states = np.stack(obj_list, axis=0)  # (T, D_obj)
            obj_dim = obj_states.shape[1]

            # Active predicates = those that start False at t=0
            active_cols = [j for j in range(n_preds) if pred_hist[0, j] == 0]
            if not active_cols:
                active_cols = list(range(n_preds))
            if active_cols_global is None:
                active_cols_global = active_cols

            if len(active_cols) >= 2:
                stage_ids = segment_two_subgoal_demo(pred_hist, active_cols, actions, obj_states)
                stage_names = TWO_SUBGOAL_STAGE_NAMES
            else:
                stage_ids = segment_single_subgoal_demo(
                    pred_hist, active_cols[0], actions, ee_pos, obj_states
                )
                stage_names = SINGLE_SUBGOAL_STAGE_NAMES

            progress = _compute_progress(stage_ids)
            lowdim_obs = np.concatenate(
                [
                    ee_pos.astype(np.float32),
                    ee_ori.astype(np.float32),
                    gripper.astype(np.float32),
                    obj_states,
                ],
                axis=-1,
            )
            lowdim_dim = lowdim_obs.shape[1]

            obs_grp = dgrp["obs"]
            _write_or_replace(obs_grp, "stage_id", stage_ids)
            _write_or_replace(obs_grp, "stage_progress", progress)
            _write_or_replace(obs_grp, "bddl_subgoals", pred_hist)
            _write_or_replace(obs_grp, "object_state", obj_states)
            _write_or_replace(obs_grp, "lowdim_obs", lowdim_obs)

            for s in range(5):
                stage_counts[s] += int((stage_ids == s).sum())
            total_frames += T

        f["data"].attrs["hsdp_num_stages"] = 5
        f["data"].attrs["hsdp_stage_names"] = json.dumps(stage_names)
        f["data"].attrs["hsdp_goal_predicates"] = json.dumps(goal_preds)
        f["data"].attrs["hsdp_active_predicate_indices"] = json.dumps(active_cols_global)
        f["data"].attrs["hsdp_lowdim_obs_dim"] = int(lowdim_dim)
        f["data"].attrs["hsdp_object_state_dim"] = int(obj_dim)

    env.close()
    elapsed = time.time() - t0
    return {
        "task_id": task_id,
        "task_name": task.name,
        "language": task.language,
        "num_demos": len(demos),
        "total_frames": total_frames,
        "obj_dim": obj_dim,
        "lowdim_dim": lowdim_dim,
        "stage_counts": stage_counts.tolist(),
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate LIBERO HDF5 demos with 5-stage labels.")
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--tasks", type=int, nargs="*", default=None, help="Specific task IDs (default: all)")
    args = parser.parse_args()

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = args.tasks if args.tasks is not None else list(range(suite.n_tasks))

    print(f"[LIBERO Annotator] Suite={args.suite} | Tasks={task_ids}")
    summaries = []
    for tid in task_ids:
        res = annotate_task(suite, tid, args.data_root)
        summaries.append(res)
        sc = res["stage_counts"]
        print(
            f"  [{tid}] {res['task_name'][:48]:48s} | demos={res['num_demos']:2d} | "
            f"lowdim={res['lowdim_dim']:3d} | stages={sc} | {res['elapsed_sec']:5.1f}s",
            flush=True,
        )

    out_json = ROOT / "results" / f"{args.suite}_stage_stats.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"[LIBERO Annotator] Done! Saved summary to {out_json}")


if __name__ == "__main__":
    main()
