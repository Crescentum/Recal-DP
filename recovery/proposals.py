"""Shared causal triggers, proposal generators, and deterministic action helpers for Stage 1 & Stage 2.

Keeps `noisy_s08_a` and `Diverse-12` bit-for-bit identical to `gate1_headroom.py`
so Pilot and Held-Out evaluations share the exact same action-space exploration
and recovery primitive definitions.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from recovery.collect import sample

DIVERSE_SPECS: List[Tuple[str, str]] = [
    ("dp_0", "dp_base"),
    ("dp_1", "dp_base"),
    ("noisy_s04_a", "dp_noisy"),
    ("noisy_s04_open", "dp_noisy"),
    ("noisy_s08_a", "dp_noisy"),
    ("neg_fifo_repel", "dp_noisy"),
    ("prim_retreat_open", "primitives"),
    ("prim_lift_hold", "primitives"),
    ("prim_descend_grasp", "primitives"),
    ("prim_retract_xy", "primitives"),
    ("prim_pause_settle", "primitives"),
    ("prim_reverse_cmd", "primitives"),
]

NOISY_S08_IDX = 4  # index of `noisy_s08_a` inside DIVERSE_SPECS


def clip_action(chunk: np.ndarray) -> np.ndarray:
    out = np.asarray(chunk, dtype=np.float32).copy()
    out[:, :6] = np.clip(out[:, :6], -1.0, 1.0)
    out[:, 6] = np.clip(out[:, 6], -1.0, 1.0)
    return out


class CausalTrigger:
    """Strictly causal WM alarm & trigger rule (never reads env perturbation state).

    Supported modes:
      - delay0 / delay2 / delay4 / delay8:
          t_a = min {t >= 9 : e_t > threshold}
          t_r = t_a + delay
      - falling_edge:
          t_a = min {t >= 9 : e_t > threshold}
          t_r = min( {t > t_a : e_t < e_{t-1}} U {t_a + max_wait} )
    """

    def __init__(self, mode: str, threshold: float, max_wait: int = 8):
        valid = ("delay0", "delay2", "delay4", "delay8", "falling_edge")
        if mode not in valid:
            raise ValueError(f"Unknown causal trigger mode {mode!r}; expected one of {valid}")
        self.mode = mode
        self.threshold = float(threshold)
        self.max_wait = int(max_wait)
        self.delay = int(mode[5:]) if mode.startswith("delay") else None
        self.first_alarm: Optional[int] = None
        self.trigger_step: Optional[int] = None
        self.prev_score: Optional[float] = None

    def update(self, t: int, score: float) -> bool:
        if not np.isfinite(score):
            raise ValueError(f"Non-finite WM surprise at t={t}: {score}")

        fired = False
        if self.first_alarm is None and t >= 9 and score > self.threshold:
            self.first_alarm = t

        if self.first_alarm is not None and self.trigger_step is None:
            if self.mode == "falling_edge":
                if t > self.first_alarm and (
                    (self.prev_score is not None and score < self.prev_score)
                    or (t >= self.first_alarm + self.max_wait)
                ):
                    self.trigger_step = t
                    fired = True
            else:
                if t == self.first_alarm + self.delay:
                    self.trigger_step = t
                    fired = True

        self.prev_score = float(score)
        return fired


def build_diverse_12_from_dp01(
    dp0: np.ndarray,
    dp1: np.ndarray,
    q: deque,
    last_cmd: Optional[np.ndarray],
    act_std: np.ndarray,
    seed: int,
) -> List[np.ndarray]:
    """Construct the exact 12 heterogeneous recovery candidates given (dp0, dp1).

    Matches `gate1_headroom.build_diverse_candidates` bit-for-bit, including RNG
    seed stream (`41000000 + 32 * seed`), noise scales, gripper handling, and clipping.
    """
    rng = np.random.default_rng(41000000 + 32 * seed)
    scale6 = np.maximum(act_std[:6], 0.05).astype(np.float32)

    # Family B: action-space noisy exploration + negative FIFO repulsion
    n1 = dp0.copy()
    n1[:, :6] += rng.normal(0.0, 0.4, size=(8, 6)).astype(np.float32) * scale6[None, :]

    n2 = dp0.copy()
    n2[:, :6] += rng.normal(0.0, 0.4, size=(8, 6)).astype(np.float32) * scale6[None, :]
    n2[:, 6] = -1.0

    # `noisy_s08_a`: frozen strong action-space noisy exploration baseline (B2)
    n3 = dp0.copy()
    n3[:, :6] += rng.normal(0.0, 0.8, size=(8, 6)).astype(np.float32) * scale6[None, :]

    neg_fifo = dp0.copy()
    if len(q) > 0:
        pend = np.stack(list(q), axis=0).astype(np.float32)
        m = min(8, len(pend))
        diff = dp0[:m, :6] - pend[:m, :6]
        if float(np.linalg.norm(diff)) < 0.15:
            neg_fifo[:, 0] = -0.5 * pend[0, 0] + rng.normal(0.0, 0.25)
            neg_fifo[:, 1] = -0.5 * pend[0, 1] + rng.normal(0.0, 0.25)
            neg_fifo[:, 2] = np.clip(dp0[:, 2] + 0.35, -1.0, 1.0)
        else:
            neg_fifo[:m, :6] = dp0[:m, :6] + 1.2 * diff
        neg_fifo[:, 6] = -1.0
    else:
        neg_fifo[:, :2] = -0.5 * dp0[:, :2]
        neg_fifo[:, 2] = np.clip(dp0[:, 2] + 0.35, -1.0, 1.0)
        neg_fifo[:, 6] = -1.0

    # Family C: 6 task-agnostic physical recovery primitives (8 steps each)
    grip_curr = float(last_cmd[6]) if last_cmd is not None else float(dp0[0, 6])

    p_retreat_open = np.tile(np.array([0.0, 0.0, 0.50, 0.0, 0.0, 0.0, -1.0], dtype=np.float32), (8, 1))
    p_lift_hold = np.tile(np.array([0.0, 0.0, 0.40, 0.0, 0.0, 0.0, grip_curr], dtype=np.float32), (8, 1))

    p_descend_grasp = np.zeros((8, 7), dtype=np.float32)
    p_descend_grasp[:4, 2] = -0.50
    p_descend_grasp[:4, 6] = -1.0
    p_descend_grasp[4:, 2] = -0.20
    p_descend_grasp[4:, 6] = 1.0

    p_retract_xy = np.tile(np.array([-0.30, 0.0, 0.35, 0.0, 0.0, 0.0, -1.0], dtype=np.float32), (8, 1))
    p_pause_settle = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32), (8, 1))

    p_reverse_cmd = np.zeros((8, 7), dtype=np.float32)
    if last_cmd is not None:
        p_reverse_cmd[:, :3] = np.clip(-0.6 * last_cmd[:3], -0.6, 0.6)
    else:
        p_reverse_cmd[:, :3] = np.clip(-0.6 * dp0[0, :3], -0.6, 0.6)
    p_reverse_cmd[:, 6] = -1.0

    candidates = [
        clip_action(c)
        for c in (
            dp0,
            dp1,
            n1,
            n2,
            n3,
            neg_fifo,
            p_retreat_open,
            p_lift_hold,
            p_descend_grasp,
            p_retract_xy,
            p_pause_settle,
            p_reverse_cmd,
        )
    ]
    assert len(candidates) == len(DIVERSE_SPECS)
    return candidates


def build_noisy_s08_a(dp0: np.ndarray, act_std: np.ndarray, seed: int) -> np.ndarray:
    """Return the exact frozen `noisy_s08_a` action chunk (bit-for-bit identical to Pilot)."""
    rng = np.random.default_rng(41000000 + 32 * seed)
    scale6 = np.maximum(act_std[:6], 0.05).astype(np.float32)
    # Advance RNG identically to `build_diverse_12_from_dp01` (n1, n2, then n3)
    _ = rng.normal(0.0, 0.4, size=(8, 6))
    _ = rng.normal(0.0, 0.4, size=(8, 6))
    n3 = dp0.copy()
    n3[:, :6] += rng.normal(0.0, 0.8, size=(8, 6)).astype(np.float32) * scale6[None, :]
    return clip_action(n3)


def sample_dp12_and_diverse12(
    policy,
    hist,
    q: deque,
    last_cmd: Optional[np.ndarray],
    act_std: np.ndarray,
    seed: int,
    device: torch.device,
) -> Tuple[List[np.ndarray], List[np.ndarray], torch.Tensor, torch.Tensor]:
    """Sample equal-budget DP-12 and Diverse-12 sharing exact (dp0, dp1) and tail_rng."""
    before_rng = torch.cuda.get_rng_state()
    dp0 = sample(policy, hist, device)
    tail_rng = torch.cuda.get_rng_state()

    dp12: List[np.ndarray] = [clip_action(dp0)]
    for i in range(1, 12):
        torch.cuda.manual_seed(31000000 + 32 * seed + i)
        dp12.append(clip_action(sample(policy, hist, device)))

    div12 = build_diverse_12_from_dp01(dp0, dp12[1], q, last_cmd, act_std, seed)
    return dp12, div12, before_rng, tail_rng


def build_causal_fifo_proxy(pending: np.ndarray, queue_len: int, dp0: np.ndarray) -> np.ndarray:
    """Strictly causal 8-step proxy action sequence for scoring `commit_fifo` at step t_r.

    NEVER reads future replanned actions from the executed `continued` rollout:
      - Steps 0..m-1 use the exact known pending FIFO commands currently in queue.
      - Steps m..7 (if queue < 8) use the tail of current-step `dp0[m:8]`.
    """
    m = max(0, min(int(queue_len), 8))
    if m == 0:
        return dp0.astype(np.float32).copy()
    proxy = dp0.astype(np.float32).copy()
    proxy[:m] = pending[:m].astype(np.float32)
    return proxy
