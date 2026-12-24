"""Read and validate transition caches and record realized disturbance timing."""

import json

import numpy as np


def check_train_range(task, start, stop):
    if start < 0 or start >= stop or (task in ("libero2", "libero3", "libero5", "libero9") and stop > 25):
        raise ValueError(f"Invalid training range {task}: [{start},{stop})")


def check_seeds(seeds, start, stop, target, branches):
    ids = np.asarray(seeds)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("Expected a vector of integer initial-state IDs")
    distinct, counts = np.unique(ids, return_counts=True)
    if len(distinct) < 2 or len(distinct) > target or np.any(counts > branches):
        raise ValueError("Invalid number of OOD seeds or branches")
    if np.any(ids < start) or np.any(ids >= stop):
        raise ValueError(f"Out-of-range OOD initial state in {distinct.tolist()}")
    return sorted(map(int, distinct))


def read_segments(path, task, start, stop, target, branches, steps):
    check_train_range(task, start, stop)
    with np.load(path, allow_pickle=False) as z:
        seeds = z["segment_seeds"]
        check_seeds(seeds, start, stop, target, branches)
        if int(z["n_segments"]) != len(seeds):
            raise ValueError("Cache count mismatch")
        signature = [task, start, stop, target, branches, steps]
        if "config_json" in z and json.loads(str(z["config_json"])) != signature:
            raise ValueError("Incompatible OOD cache configuration")
        segments = []
        for i, seed in enumerate(seeds):
            x, p, a = (z[f"{k}_{i}"] for k in ("exo", "prop", "act"))
            if (
                not 10 < len(a) <= steps
                or a.shape != (len(a), 7)
                or any(arr.ndim != 2 or len(arr) != len(a) or not np.isfinite(arr).all() for arr in (x, p, a))
            ):
                raise ValueError(f"Invalid segment {i} in {path}")
            segments.append(dict(seed=int(seed), exo=x, prop=p, action=a))
    return segments


def record_event(env, outcome):
    # Wrapper schedules AFTER executing step_count actions. The next action is
    # overridden only if the episode actually continues for another step.
    scheduled = int(env.perturbation_step)
    actual = scheduled if 0 <= scheduled < int(env.step_count) else -1
    outcome.update(scheduled_onset=scheduled, actual_perturbation_step=actual, actual_perturbed=actual >= 0)
