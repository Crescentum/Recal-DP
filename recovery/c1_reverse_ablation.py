"""C1 mechanism actions. Execute the six-arm experiment via run_c1_suite.sh."""
from typing import Optional

import numpy as np

from recovery.proposals import clip_action


def build_reverse_open_chunk(last_cmd: Optional[np.ndarray], dp0: np.ndarray) -> np.ndarray:
    """Exact replica of frozen `prim_reverse_cmd` (8 steps, -0.6*xyz clipped ±0.6, rot=0, grip=-1)."""
    ref = last_cmd if last_cmd is not None else dp0[0]
    chunk = np.zeros((8, 7), dtype=np.float32)
    chunk[:, :3] = np.clip(-0.6 * ref[:3], -0.6, 0.6)
    chunk[:, 6] = -1.0
    return clip_action(chunk)


def build_forward_open_chunk(last_cmd: Optional[np.ndarray], dp0: np.ndarray) -> np.ndarray:
    """Mechanism control 1: equal-magnitude POSITIVE translation (+0.6*xyz clipped ±0.6), rot=0, grip=-1."""
    ref = last_cmd if last_cmd is not None else dp0[0]
    chunk = np.zeros((8, 7), dtype=np.float32)
    chunk[:, :3] = np.clip(+0.6 * ref[:3], -0.6, 0.6)
    chunk[:, 6] = -1.0
    return clip_action(chunk)


def build_reverse_keep_grip_chunk(last_cmd: Optional[np.ndarray], dp0: np.ndarray) -> np.ndarray:
    """Mechanism control 2: identical reverse xyz (-0.6*xyz clipped ±0.6), rot=0, KEEP prior gripper."""
    ref = last_cmd if last_cmd is not None else dp0[0]
    chunk = np.zeros((8, 7), dtype=np.float32)
    chunk[:, :3] = np.clip(-0.6 * ref[:3], -0.6, 0.6)
    chunk[:, 6] = float(ref[6])
    return clip_action(chunk)


def build_pause_open_chunk() -> np.ndarray:
    """Exact replica of frozen `prim_pause_settle` (zero xyz/rot, grip=-1)."""
    chunk = np.zeros((8, 7), dtype=np.float32)
    chunk[:, 6] = -1.0
    return clip_action(chunk)


def controls(last, dp0):
    """Four controls added to reverse_open and pause_open already in Diverse-12."""
    fwd = build_forward_open_chunk(last, dp0)
    keep = build_reverse_keep_grip_chunk(last, dp0)
    fwd_keep = fwd.copy()
    fwd_keep[:, 6] = keep[:, 6]
    pause_keep = build_pause_open_chunk()
    pause_keep[:, 6] = keep[:, 6]
    return dict(forward_open=fwd, forward_keep=fwd_keep,
                pause_keep=pause_keep, reverse_keep=keep)


if __name__ == "__main__":
    raise SystemExit("Retired four-arm CLI. Use bash scripts/run_c1_suite.sh collect TAG TASK for all six arms.")
