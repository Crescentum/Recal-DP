"""Paired, task-stratified intervals shared by simulation and archive verification."""

from typing import Dict, Sequence, Tuple

import numpy as np


def require(cond, message):
    if not cond:
        raise ValueError(message)


def paired_seed_averaged_bootstrap(
    per_task_arm_a: Dict[str, Dict[int, Sequence[float]]],
    per_task_arm_b: Dict[str, Dict[int, Sequence[float]]],
    n_boot: int = 10000,
    seed: int = 0,
) -> dict:
    """Stratified paired bootstrap after averaging across paired training seeds per initial state.

    Convention: `diff = arm_b - arm_a` (negative diff = arm_b reduces error vs arm_a);
    `rel_reduction_pct = 100 * (arm_a - arm_b) / arm_a` (positive = error reduced).
    Equal weight is given to each task in the pooled estimate. Never double-counts
    training seeds, action pairs, or overlapping windows.
    """
    require(n_boot >= 2, "Need at least two bootstrap resamples")
    n_seeds = None
    tasks = sorted(per_task_arm_a.keys())
    require(tasks and set(tasks) == set(per_task_arm_b.keys()), "Mismatched tasks in paired bootstrap")

    rng = np.random.default_rng(seed)
    per_task_out: Dict[str, dict] = {}
    task_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for t in tasks:
        seeds_a = sorted(per_task_arm_a[t].keys())
        seeds_b = sorted(per_task_arm_b[t].keys())
        require(seeds_a == seeds_b and len(seeds_a) > 0, f"Unpaired initial states in {t}")

        for table in (per_task_arm_a, per_task_arm_b):
            for s in seeds_a:
                values = np.asarray(table[t][s], dtype=np.float64)
                if n_seeds is None:
                    n_seeds = values.size
                require(
                    values.shape == (n_seeds,)
                    and n_seeds > 0
                    and np.isfinite(values).all()
                    and (values >= 0).all(),
                    "Invalid paired seed vector",
                )
        # Average across paired training seeds FIRST per initial state
        va = np.array([float(np.mean(per_task_arm_a[t][s])) for s in seeds_a], dtype=np.float64)
        vb = np.array([float(np.mean(per_task_arm_b[t][s])) for s in seeds_b], dtype=np.float64)
        task_arrays[t] = (va, vb)

        ma, mb = float(va.mean()), float(vb.mean())
        diff = mb - ma
        rel_red = 100.0 * (ma - mb) / ma if ma > 1e-12 else None

        n_t = len(va)
        idx = rng.integers(0, n_t, size=(n_boot, n_t))
        ba = va[idx].mean(axis=1)
        bb = vb[idx].mean(axis=1)
        b_diff = bb - ba
        b_rel = np.divide(100.0 * (ba - bb), ba, out=np.full_like(ba, np.nan), where=ba > 1e-12)
        b_rel_fin = b_rel[np.isfinite(b_rel)]

        per_task_out[t] = {
            "n_initial_states": n_t,
            "n_training_seeds": len(per_task_arm_a[t][seeds_a[0]]),
            "mean_a": ma,
            "mean_b": mb,
            "diff_b_minus_a": diff,
            "diff_ci95": [
                round(float(np.percentile(b_diff, 2.5)), 6),
                round(float(np.percentile(b_diff, 97.5)), 6),
            ],
            "rel_reduction_pct": rel_red,
            "rel_reduction_ci95_pct": (
                [
                    round(float(np.percentile(b_rel_fin, 2.5)), 3),
                    round(float(np.percentile(b_rel_fin, 97.5)), 3),
                ]
                if len(b_rel_fin) > 0
                else None
            ),
            "ci95_excludes_zero_reduction": bool(float(np.percentile(b_diff, 97.5)) < 0.0),
        }

    # Stratified equal-task-weighted bootstrap across tasks
    boot_diffs = np.zeros((n_boot, len(tasks)), dtype=np.float64)
    boot_rels = np.zeros((n_boot, len(tasks)), dtype=np.float64)
    for ti, t in enumerate(tasks):
        va, vb = task_arrays[t]
        n_t = len(va)
        idx = rng.integers(0, n_t, size=(n_boot, n_t))
        ba = va[idx].mean(axis=1)
        bb = vb[idx].mean(axis=1)
        boot_diffs[:, ti] = bb - ba
        boot_rels[:, ti] = np.divide(100.0 * (ba - bb), ba, out=np.full_like(ba, np.nan), where=ba > 1e-12)

    eq_diff_boot = boot_diffs.mean(axis=1)
    eq_rel_boot = boot_rels.mean(axis=1)
    eq_rel_fin = eq_rel_boot[np.isfinite(eq_rel_boot)]

    eq_mean_a = float(np.mean([per_task_out[t]["mean_a"] for t in tasks]))
    eq_mean_b = float(np.mean([per_task_out[t]["mean_b"] for t in tasks]))
    eq_diff = float(np.mean([per_task_out[t]["diff_b_minus_a"] for t in tasks]))
    reductions = [per_task_out[t]["rel_reduction_pct"] for t in tasks]
    eq_rel = float(np.mean(reductions)) if None not in reductions else None
    diff_lo, diff_hi = float(np.percentile(eq_diff_boot, 2.5)), float(np.percentile(eq_diff_boot, 97.5))

    return {
        "n_boot": int(n_boot),
        "per_task": per_task_out,
        "equal_task_weighted": {
            "tasks": tasks,
            "n_tasks": len(tasks),
            "total_initial_states": sum(per_task_out[t]["n_initial_states"] for t in tasks),
            "mean_a": eq_mean_a,
            "mean_b": eq_mean_b,
            "diff_b_minus_a": eq_diff,
            "diff_ci95": [diff_lo, diff_hi],
            "rel_reduction_pct": eq_rel,
            "rel_reduction_ci95_pct": (
                [
                    round(float(np.percentile(eq_rel_fin, 2.5)), 3),
                    round(float(np.percentile(eq_rel_fin, 97.5)), 3),
                ]
                if len(eq_rel_fin) > 0
                else None
            ),
            "ci95_excludes_zero_reduction": bool(diff_hi < 0.0),
        },
    }
