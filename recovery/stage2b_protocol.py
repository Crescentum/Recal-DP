"""Shared Stage 2B guards. Time indices are zero-based action indices."""
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_train_range(task, start, stop):
    if start < 0 or start >= stop or (task in ("libero2", "libero3") and stop > 25):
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
            if not 10 < len(a) <= steps or a.shape != (len(a), 7) or any(
                arr.ndim != 2 or len(arr) != len(a) or not np.isfinite(arr).all()
                for arr in (x, p, a)
            ):
                raise ValueError(f"Invalid segment {i} in {path}")
            segments.append(dict(seed=int(seed), exo=x, prop=p, action=a))
    return segments


def check_cohort(cfg):
    if not cfg.get("protocol", "").startswith("stage2b"):
        return
    task = cfg["task"]
    pert = "eef_impulse" if task == "libero4" else "slip"
    tau = {"libero2": 11.5334, "libero3": 5.7062, "libero4": 11.7853}
    if (task not in tau or cfg["trigger"] != "falling_edge" or
            cfg["perturbation"] != pert or cfg["frozen_threshold"] != tau[task] or
            cfg["cross_perturbation"] != (task == "libero4") or
            cfg["start"] != 25 or cfg["n"] != 25 or cfg["modes"] != [pert, "clean"]):
        raise ValueError(f"Invalid frozen Stage 2B configuration for {task}")


def check_checkpoint(cfg, meta, root):
    if not cfg.get("protocol", "").startswith("stage2b"):
        return
    task = cfg["task"]
    if meta.get("tag") != f"{task}_post_slip_ood_dyn":
        raise ValueError("OOD checkpoint task mismatch")
    ids = meta.get("ood_seeds")
    if ids is None and task == "libero4":
        # The original L4 checkpoint predates seed metadata.
        path = root / "results/gate_tests/gate3_ood_wm_libero4/post_slip_rollouts_v2.npz"
        with np.load(path, allow_pickle=False) as z:
            ids = np.unique(z["segment_seeds"])
    if ids is None:
        raise ValueError("Missing OOD seed provenance")
    return check_seeds(ids, 0, 25, 20, 1)


def observed_event(row):
    """Return first applied override action, -1 for none, None if legacy prefix is censored."""
    if row["mode"] == "clean":
        return -1
    cont = row["continued"]
    if "actual_perturbation_step" in cont:
        return int(cont["actual_perturbation_step"])
    scheduled = int(row.get("onset", -1))
    fork = row.get("intervention")
    if scheduled < 0:
        if fork is not None and row.get("task", "").startswith("libero"):
            return None
        return -1
    if not row.get("task", "").startswith("libero"):
        return scheduled
    end = cont.get("steps") if fork is None else fork + cont.get("steps_from_fork", 1)
    return scheduled if end is None or scheduled < end else -1


def record_event(env, outcome):
    # Wrapper schedules AFTER executing step_count actions. The next action is
    # overridden only if the episode actually continues for another step.
    scheduled = int(env.perturbation_step)
    actual = scheduled if 0 <= scheduled < int(env.step_count) else -1
    outcome.update(scheduled_onset=scheduled, actual_perturbation_step=actual,
                   actual_perturbed=actual >= 0)


def apply_event_sidecar(directory, row):
    p = directory / "fifo_events" / f"{row['seed']}_{row['mode']}.json"
    if not p.exists() or observed_event(row) is not None:
        return
    info = json.loads(p.read_text())
    source = directory / f"{row['seed']}_{row['mode']}.json"
    if info["source_sha256"] != digest(source):
        raise ValueError(f"Stale FIFO replay: {p}")
    row["continued"].update(info["event"])

