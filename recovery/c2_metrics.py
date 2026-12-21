"""C2 Metrics, Compatibility Audit, Stratified Paired Bootstrap, and Pre-Registered Decision Gate.

Implements the exact evaluation protocol from the C2 Experimental Plan:
  - Primary metric: within-fork visual (exogenous) pairwise action-difference MSE at K8:
        mean_{i < j} mean_{d} ((pred_i - pred_j) - (target_i - target_j))^2
    computed over fixed expert normalization scales, averaged over valid pairs per fork,
    then equal-weighted across initial states (forks).
  - Constant-predictor baseline (predicted difference identically 0) & relative-diff R^2.
  - Necessary sanity checks: single-action factual MSE, static MSE, shifted MSE,
    all off-diagonal mismatched actions MSE (i != j), separated across `exo`, `prop`, `joint`.
  - C1-linked subgroup diagnostics (`dp_base`, `noise_explore`, `physical_primitives`) and
    named recovery pairs (`reverse_vs_pause`, `reverse_vs_lift`, `reverse_vs_retreat`,
    `reverse_vs_dp0`, `pause_vs_lift`) with exact denominators.
  - Secondary metrics: K1/K4 dynamics, mixed-fork Pair Accuracy (+ denominator), fixed global
    5NN 13-way Top-1 success rate across ALL episodes, and Clean side-effect check.
  - Uncertainty: per-initial-state averaging across paired training seeds first, then
    stratified per-task paired bootstrap (equal task weighting) with 95% CI.
  - Pre-registered Section 4 decision gate (never selects predictor checkpoints using test SR).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from recovery.proposals import DIVERSE_SPECS

NAMES = [nm for nm, _ in DIVERSE_SPECS]
HORIZONS = (1, 4, 8)
DEV_TASKS = {"libero2", "libero3", "libero4", "libero8", "tool_hang"}
NEW_TASKS = {"libero5", "libero9"}

C1_SUBGROUPS: Dict[str, List[int]] = {
    "dp_base": [0, 1],
    "noise_explore": [2, 3, 4, 5],
    "physical_primitives": [6, 7, 8, 9, 10, 11],
}

NAMED_PAIRS: Dict[str, Tuple[int, int]] = {
    "reverse_vs_pause": (11, 10),
    "reverse_vs_lift": (11, 7),
    "reverse_vs_retreat": (11, 6),
    "reverse_vs_dp0": (11, 0),
    "pause_vs_lift": (10, 7),
}

PERTURBED_STRATA = ("main_post_override", "all_alarm", "in_override", "early_pre_onset")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def exact_mcnemar(a: Sequence[int], b: Sequence[int]) -> dict:
    require(len(a) == len(b) and len(a) > 0, "Invalid paired outcomes")
    wins = sum(int(x) > int(y) for x, y in zip(a, b))
    losses = sum(int(x) < int(y) for x, y in zip(a, b))
    m = wins + losses
    p = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(min(wins, losses) + 1)) / (2 ** m)) if m > 0 else 1.0
    return {
        "n": len(a),
        "wins": wins,
        "losses": losses,
        "delta_episodes": wins - losses,
        "delta_pp": round(100.0 * (wins - losses) / len(a), 3),
        "mcnemar_exact_p": round(p, 6),
    }


def classify_fork_stratum(row: dict, is_clean: bool) -> str:
    """Classify one episode into exact C2 analysis strata (offline diagnostic stratification only)."""
    if row.get("intervention") is None:
        return "no_fork"
    if is_clean:
        return "clean_alarm"
    onset = int(row.get("onset", -1))
    if onset < 0:
        return "early_pre_onset"
    ov = int(row["override_remaining"])
    require(0 <= ov <= 8 and onset <= row["intervention"], "Invalid override metadata")
    return "in_override" if ov > 0 else "main_post_override"


def verify_norm_buffers_equal(ref_wm, other_wm, label: str = "model") -> None:
    """Verify bit-for-bit equality of expert normalization & horizon delta scales."""
    require(
        (ref_wm.exo_dim, ref_wm.prop_dim, ref_wm.action_dim)
        == (other_wm.exo_dim, other_wm.prop_dim, other_wm.action_dim),
        f"Dimension mismatch for {label}",
    )
    for name in ("exo_mean", "exo_std", "prop_mean", "prop_std", "act_mean", "act_std"):
        a = getattr(ref_wm, name).detach().cpu()
        b = getattr(other_wm, name).detach().cpu()
        require(torch.equal(a, b), f"Normalization buffer mismatch ({name}) for {label}")
    for k in HORIZONS:
        for pref in ("d_exo_std_", "d_prop_std_"):
            a = getattr(ref_wm, f"{pref}{k}").detach().cpu()
            b = getattr(other_wm, f"{pref}{k}").detach().cpu()
            require(torch.equal(a, b), f"Scale buffer mismatch ({pref}{k}) for {label}")


def verify_matched_arm_metas(task: str, seed: int, arm_metas: Dict[str, dict]) -> dict:
    """Strictly verify matched training provenance across arms of the same seed.

    Forbids mixing A2 loss variants, best-val-selected checkpoints, or different update budgets.
    """
    require(len(arm_metas) >= 2, f"Expected >=2 matched arms for {task} seed={seed}")
    arm_names = sorted(arm_metas.keys())
    ref_name = arm_names[0]
    ref = arm_metas[ref_name]

    for key in ("seed", "init_sha256", "updates", "epoch", "batch_size", "selection", "n_clean_tr", "encoder_ckpt"):
        require(key in ref, f"Missing metadata key '{key}' in {task}/{ref_name}")

    require(int(ref["seed"]) == int(seed), f"Seed mismatch: {ref['seed']} vs {seed}")
    require(ref["selection"] == "fixed_final", f"Expected fixed_final selection, got {ref['selection']}")
    require(int(ref["epoch"]) == 80, f"Expected fixed epoch=80, got {ref['epoch']}")
    require(int(ref["batch_size"]) == 512, f"Expected batch_size=512, got {ref['batch_size']}")
    require(int(ref["updates"]) > 0, f"Invalid updates={ref['updates']}")
    require(len(str(ref["init_sha256"])) == 64, "Invalid init_sha256")
    # Guard against accidentally loading A2 relative-loss checkpoints
    require(float(ref.get("lambda_rel", 0.0)) == 0.0, f"Forbidden A2 relative-loss checkpoint in {task}/{ref_name}")

    require(
        set(arm_names) in ({"expert", "post_slip"}, {"expert", "post_slip", "normal_explore"}),
        f"Unexpected arms {arm_names}",
    )
    require(Path(ref["encoder_ckpt"]).is_file(), "Missing encoder file")
    ref_enc_sha = file_sha256(Path(ref["encoder_ckpt"]))
    ids = arm_metas["post_slip"]["ood_seeds"]
    require(
        2 <= len(ids) <= 20 and sorted(set(ids)) == ids and all(type(i) is int and 0 <= i < 25 for i in ids),
        "Invalid calibration states",
    )
    expected_val = sorted(np.random.default_rng(42).permutation(ids)[: max(1, round(len(ids) * 0.15))].tolist())
    legacy = ref.get("matched_arm") == "clean"
    require(
        not legacy or (task in {"libero2", "libero3"} and seed == 42 and len(arm_names) == 2),
        "Legacy weights allowed only for the historical matched pair",
    )
    require(ref["updates"] == 80 * (ref["n_clean_tr"] // 435), "Update budget mismatch")
    enc_files = {Path(ref["encoder_ckpt"]).resolve(): ref_enc_sha}

    for aname, meta in arm_metas.items():
        require(
            float(meta.get("lambda_rel", 0.0)) == 0.0, f"Forbidden A2 relative-loss checkpoint in {task}/{aname}"
        )
        for key in ("seed", "init_sha256", "updates", "epoch", "batch_size", "selection", "n_clean_tr"):
            require(
                meta.get(key) == ref[key],
                f"Unmatched '{key}' between {ref_name} and {aname}: {ref[key]} vs {meta.get(key)}",
            )
        arm_id = {"expert": "clean", "post_slip": "ood"}[aname] if legacy else aname
        tag = f"{task}_post_slip_ood_dyn" if legacy else f"{task}_c2_{aname}"
        require(meta.get("tag") == tag and meta.get("matched_arm") == arm_id, f"Wrong task/arm: {task}/{aname}")
        require(
            meta.get("ood_seeds") == ids and meta.get("validation_ood_seeds") == expected_val,
            "Different OOD data or validation split",
        )
        require(
            meta.get("train_ood_seeds") == ([] if aname == "expert" else sorted(set(ids) - set(expected_val))),
            "Unexpected training split",
        )
        if not legacy:
            require(
                meta.get("split_seed") == 42
                and meta.get("lr") == 1e-3
                and meta.get("encoder_sha256") == ref_enc_sha,
                "Wrong training configuration",
            )
        enc_file = Path(meta["encoder_ckpt"]).resolve()
        if enc_file not in enc_files:
            enc_files[enc_file] = file_sha256(enc_file)
        require(enc_files[enc_file] == ref_enc_sha, "Different encoder weights")
        if aname != "expert":
            require(
                meta["n_ood_tr"] == arm_metas["post_slip"]["n_ood_tr"] > 0, "Different calibration window counts"
            )
        # Validate arm-specific mixing ratios & split hygiene
        if aname in ("expert", "clean"):
            require(
                float(meta.get("ood_ratio", 0.0)) == 0.0,
                f"Expert arm must have ood_ratio=0, got {meta.get('ood_ratio')}",
            )
        else:
            require(
                abs(float(meta.get("ood_ratio", 0.0)) - (77.0 / 512.0)) < 1e-6,
                f"Calibrated arm {aname} must use 77/512 ratio, got {meta.get('ood_ratio')}",
            )
            tr_ids = set(meta.get("train_ood_seeds", []))
            va_ids = set(meta.get("validation_ood_seeds", []))
            require(bool(tr_ids), f"Empty train_ood_seeds in {task}/{aname}")
            require(tr_ids.isdisjoint(va_ids), f"Train/val seed leakage in {task}/{aname}: {tr_ids & va_ids}")
            all_ids = tr_ids | va_ids
            require(
                all(0 <= int(i) < 25 for i in all_ids),
                f"Development seed out of [0,24] in {task}/{aname}: {sorted(all_ids)}",
            )

    return {
        "task": task,
        "seed": int(seed),
        "arms": arm_names,
        "init_sha256": ref["init_sha256"],
        "updates": int(ref["updates"]),
        "epoch": int(ref["epoch"]),
        "batch_size": int(ref["batch_size"]),
        "selection": ref["selection"],
        "n_clean_tr": int(ref["n_clean_tr"]),
        "ood_seeds": ids,
        "validation_ood_seeds": expected_val,
        "n_ood_tr": int(arm_metas["post_slip"]["n_ood_tr"]),
        "encoder_sha256": ref_enc_sha,
    }


def verify_run_and_model_compatibility(
    run_cfg: dict,
    det_wm,
    det_meta: dict,
    pred_models: Dict[str, object],
    pred_metas: Dict[str, dict],
    sample_npz: Optional[dict] = None,
) -> dict:
    """Verify feature encoder, dims, normalization scales, candidate order, and NPZ scale parity."""
    require(run_cfg["diverse_names"] == NAMES, "Diverse candidate order mismatch in run config")
    require(run_cfg["trigger"] == "falling_edge", f"Unexpected trigger: {run_cfg['trigger']}")
    expected_enc_sha = run_cfg.get("weights", {}).get("encoder")

    require(expected_enc_sha and det_meta.get("encoder_ckpt"), "Missing detector encoder provenance")
    if expected_enc_sha:
        det_enc_sha = file_sha256(Path(det_meta["encoder_ckpt"]))
        require(
            det_enc_sha == expected_enc_sha,
            f"Detector WM encoder SHA mismatch: {det_enc_sha} vs {expected_enc_sha}",
        )

    for label, wm in pred_models.items():
        verify_norm_buffers_equal(det_wm, wm, label=label)
        meta = pred_metas[label]
        require(meta.get("encoder_ckpt"), "Missing predictor encoder")
        if Path(meta["encoder_ckpt"]).resolve() != Path(det_meta["encoder_ckpt"]).resolve():
            m_enc_sha = file_sha256(Path(meta["encoder_ckpt"]))
            require(
                m_enc_sha == expected_enc_sha,
                f"Model {label} encoder SHA mismatch: {m_enc_sha} vs {expected_enc_sha}",
            )

    if sample_npz is not None:
        exo_dim, prop_dim = det_wm.exo_dim, det_wm.prop_dim
        require(sample_npz["context"].shape == (2 * (exo_dim + prop_dim),), "Context feature dimension mismatch")
        require(sample_npz["div12_actions"].shape == (12, 8, 7), "div12_actions shape mismatch")
        require(sample_npz["dp12_actions"].shape == (12, 8, 7), "dp12_actions shape mismatch")
        for k in HORIZONS:
            expected_scale = (
                torch.cat([getattr(det_wm, f"d_exo_std_{k}"), getattr(det_wm, f"d_prop_std_{k}")])
                .detach()
                .cpu()
                .numpy()
            )
            np.testing.assert_allclose(
                sample_npz[f"scale{k}"],
                expected_scale,
                rtol=1e-5,
                atol=1e-6,
                err_msg=f"NPZ scale{k} disagrees with detector WM normalization scale",
            )

    return {
        "verified": True,
        "protocol": run_cfg.get("protocol"),
        "renderer": run_cfg.get("renderer"),
        "exo_dim": int(det_wm.exo_dim),
        "prop_dim": int(det_wm.prop_dim),
        "encoder_sha256": expected_enc_sha,
        "n_models_checked": len(pred_models),
    }


def compute_fork_dynamics_metrics(pred: np.ndarray, target: np.ndarray, valid_mask: np.ndarray,) -> Optional[dict]:
    """Compute exact C2 dynamics metrics for one fork using a shared boolean `valid_mask`.

    Never imputes zeros for missing/non-finite branches. Returns None if fewer than 2
    valid candidates exist.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    require(pred.shape == target.shape and pred.ndim == 2, f"Shape mismatch: {pred.shape} vs {target.shape}")
    require(mask.shape == (pred.shape[0],), f"Invalid mask shape: {mask.shape}")

    p = pred[mask]
    t = target[mask]
    n = p.shape[0]
    if n < 2:
        return None
    require(np.isfinite(p).all() and np.isfinite(t).all(), "Non-finite values inside valid_mask")

    # 1. Single-action checks
    factual_mse = float(np.mean((p - t) ** 2))
    static_mse = float(np.mean(t ** 2))
    shifted_mse = float(np.mean((np.roll(p, shift=1, axis=0) - t) ** 2))

    # All off-diagonal mismatched actions (i != j): pred_j vs target_i
    diff_ij = p[None, :, :] - t[:, None, :]  # (n, n, D)
    mse_ij = np.mean(diff_ij ** 2, axis=-1)  # (n, n)
    off_mask = ~np.eye(n, dtype=bool)
    all_mismatch_mse = float(np.mean(mse_ij[off_mask]))
    gain_vs_mismatch_pct = (
        100.0 * (all_mismatch_mse - factual_mse) / all_mismatch_mse if all_mismatch_mse > 1e-12 else None
    )

    # 2. Pairwise action-difference metrics (exact Section 4 definition):
    #    mean over feature dims D -> mean over unordered pairs i < j
    iu, ju = np.triu_indices(n, k=1)
    dp = p[iu] - p[ju]  # (P, D)
    dt = t[iu] - t[ju]  # (P, D)
    pair_sq_err = np.mean((dp - dt) ** 2, axis=-1)  # (P,)
    pair_const_err = np.mean(dt ** 2, axis=-1)  # (P,) constant predictor (dp == 0)

    rel_diff_mse = float(np.mean(pair_sq_err))
    const_pred_rel_diff_mse = float(np.mean(pair_const_err))
    rel_diff_r2 = 1.0 - (rel_diff_mse / const_pred_rel_diff_mse) if const_pred_rel_diff_mse > 1e-12 else None

    dp_norm = np.linalg.norm(dp, axis=-1)
    dt_norm = np.linalg.norm(dt, axis=-1)
    cos_ok = (dp_norm > 1e-9) & (dt_norm > 1e-9)
    rel_diff_cosine = (
        float(np.mean(np.sum(dp[cos_ok] * dt[cos_ok], axis=-1) / (dp_norm[cos_ok] * dt_norm[cos_ok])))
        if np.any(cos_ok)
        else None
    )

    return {
        "n_valid_candidates": int(n),
        "n_valid_pairs": int(len(iu)),
        "factual_mse": factual_mse,
        "static_mse": static_mse,
        "shifted_mse": shifted_mse,
        "all_mismatch_mse": all_mismatch_mse,
        "factual_beats_mismatch": bool(factual_mse < all_mismatch_mse),
        "action_gain_vs_mismatch_pct": gain_vs_mismatch_pct,
        "rel_diff_mse": rel_diff_mse,
        "const_pred_rel_diff_mse": const_pred_rel_diff_mse,
        "rel_diff_r2": rel_diff_r2,
        "rel_diff_cosine": rel_diff_cosine,
    }


def compute_subgroup_and_pair_diagnostics(pred: np.ndarray, target: np.ndarray, valid_mask: np.ndarray,) -> dict:
    """Compute C1-linked family subgroup metrics and named recovery pair errors for one Diverse-12 fork."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    require(
        pred.shape[0] == 12 and target.shape[0] == 12, "Subgroup diagnostics require 12-candidate Diverse-12 pool"
    )

    subgroups = {}
    for gname, idxs in C1_SUBGROUPS.items():
        gmask = np.zeros(12, dtype=bool)
        gmask[idxs] = True
        eff = gmask & mask
        sub_m = compute_fork_dynamics_metrics(pred, target, eff)
        if sub_m is not None:
            subgroups[gname] = {
                "n_valid_candidates": sub_m["n_valid_candidates"],
                "n_valid_pairs": sub_m["n_valid_pairs"],
                "factual_mse": sub_m["factual_mse"],
                "rel_diff_mse": sub_m["rel_diff_mse"],
                "const_pred_rel_diff_mse": sub_m["const_pred_rel_diff_mse"],
                "rel_diff_r2": sub_m["rel_diff_r2"],
            }

    named_pairs = {}
    for pname, (ia, ib) in NAMED_PAIRS.items():
        if mask[ia] and mask[ib]:
            dp = pred[ia] - pred[ib]
            dt = target[ia] - target[ib]
            err = float(np.mean((dp - dt) ** 2))
            const_err = float(np.mean(dt ** 2))
            named_pairs[pname] = {
                "pair_indices": [ia, ib],
                "pair_names": [NAMES[ia], NAMES[ib]],
                "rel_diff_mse": err,
                "const_pred_rel_diff_mse": const_err,
            }

    return {"subgroups": subgroups, "named_pairs": named_pairs}


def aggregate_fork_dicts(fork_metrics: Sequence[dict]) -> dict:
    """Equal-weighted mean across valid forks (initial states) for numeric dynamics metrics."""
    if not fork_metrics:
        return {"n_forks": 0}
    scalar_keys = (
        "factual_mse",
        "static_mse",
        "shifted_mse",
        "all_mismatch_mse",
        "action_gain_vs_mismatch_pct",
        "rel_diff_mse",
        "const_pred_rel_diff_mse",
        "rel_diff_r2",
        "rel_diff_cosine",
    )
    out: Dict[str, object] = {
        "n_forks": len(fork_metrics),
        "total_valid_candidates": int(sum(m["n_valid_candidates"] for m in fork_metrics)),
        "total_valid_pairs": int(sum(m["n_valid_pairs"] for m in fork_metrics)),
    }
    for k in scalar_keys:
        vals = [m[k] for m in fork_metrics if m.get(k) is not None and np.isfinite(m[k])]
        out[k] = float(np.mean(vals)) if vals else None
    if out.get("factual_mse") is not None and out.get("all_mismatch_mse") is not None:
        out["factual_beats_mismatch"] = bool(out["factual_mse"] < out["all_mismatch_mse"])
    # Also compute pooled ratio R^2 = 1 - mean(rel_diff_mse) / mean(const_pred_rel_diff_mse)
    if out.get("rel_diff_mse") is not None and out.get("const_pred_rel_diff_mse", 0) > 1e-12:
        out["pooled_ratio_rel_diff_r2"] = round(
            1.0 - float(out["rel_diff_mse"]) / float(out["const_pred_rel_diff_mse"]), 6
        )
    return out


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
                [round(float(np.percentile(b_rel_fin, 2.5)), 3), round(float(np.percentile(b_rel_fin, 97.5)), 3)]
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
                [round(float(np.percentile(eq_rel_fin, 2.5)), 3), round(float(np.percentile(eq_rel_fin, 97.5)), 3)]
                if len(eq_rel_fin) > 0
                else None
            ),
            "ci95_excludes_zero_reduction": bool(diff_hi < 0.0),
        },
    }


def evaluate_c2_decision_gate(
    primary_rel_bootstrap: dict,
    single_action_bootstrap: dict,
    factual_beats_mismatch_by_task: Dict[str, bool],
    rel_r2_post_by_task: Dict[str, Optional[float]],
    rel_reduction_threshold_pct: float = 10.0,
) -> dict:
    """Evaluate the pre-registered Section 4 C2 decision gate.

    Criteria:
      1. Both tasks show reduction in primary `exo_k8_rel_diff_mse` (diff < 0).
      2. Equal-task-weighted average relative reduction >= 10%.
      3. 95% paired bootstrap CI of (post_slip - expert) excludes 0 (upper bound < 0).
      4. Factual action error beats all off-diagonal mismatched actions on every task.
    """
    per_task = primary_rel_bootstrap["per_task"]
    eq = primary_rel_bootstrap["equal_task_weighted"]
    eq_single = single_action_bootstrap["equal_task_weighted"]

    require(
        len(per_task) == 2
        and set(per_task)
        == set(factual_beats_mismatch_by_task)
        == set(rel_r2_post_by_task)
        == set(single_action_bootstrap["per_task"]),
        "Gate requires both paired tasks",
    )
    all_tasks_improved = all(v["diff_b_minus_a"] < 0.0 for v in per_task.values())
    meets_10pct = eq["rel_reduction_pct"] is not None and float(eq["rel_reduction_pct"]) >= float(
        rel_reduction_threshold_pct
    )
    ci_excludes_zero = bool(eq["ci95_excludes_zero_reduction"])
    factual_beats_mismatch_all = all(bool(v) for v in factual_beats_mismatch_by_task.values())
    any_negative_r2 = any((v is None or float(v) <= 0.0) for v in rel_r2_post_by_task.values())
    single_action_improved_ci = bool(eq_single["ci95_excludes_zero_reduction"])

    passed_primary = all_tasks_improved and meets_10pct and ci_excludes_zero and factual_beats_mismatch_all

    single_improved = all(v["diff_b_minus_a"] < 0 for v in single_action_bootstrap["per_task"].values())
    if passed_primary and not single_improved:
        verdict = "PASS_ACTION_DIFFERENCE_ONLY"
        claim_scope = "action_difference_only_no_joint_improvement"
    elif passed_primary and not any_negative_r2:
        verdict = "PASS_FULL"
        claim_scope = "action_conditioned_relative_prediction_improved_positive_r2"
    elif passed_primary and any_negative_r2:
        verdict = "PASS_RELATIVE_ONLY"
        claim_scope = "relative_improvement_only_negative_r2"
    elif not ci_excludes_zero and single_action_improved_ci and single_improved:
        verdict = "NARROW_SINGLE_ACTION_ONLY"
        claim_scope = "perturbed_state_single_action_prediction_only"
    elif all_tasks_improved and not ci_excludes_zero:
        verdict = "PRELIMINARY_CI_CROSSES_ZERO"
        claim_scope = "preliminary_evidence_ci_crosses_zero"
    else:
        verdict = "NOT_SUPPORTED"
        claim_scope = "insufficient_evidence_for_c2"

    return {
        "verdict": verdict,
        "claim_scope": claim_scope,
        "passed_primary_gate": passed_primary,
        "criteria": {
            "all_tasks_primary_reduced": all_tasks_improved,
            "equal_task_rel_reduction_ge_10pct": meets_10pct,
            "ci95_excludes_zero": ci_excludes_zero,
            "factual_beats_all_mismatch_all_tasks": factual_beats_mismatch_all,
            "any_task_rel_diff_r2_nonpositive": any_negative_r2,
            "single_action_improved_all_tasks": single_improved,
            "single_action_ci95_excludes_zero": single_action_improved_ci,
        },
        "equal_task_primary_rel_reduction_pct": eq["rel_reduction_pct"],
        "equal_task_primary_diff_ci95": eq["diff_ci95"],
        "rel_r2_post_by_task": rel_r2_post_by_task,
        "factual_beats_mismatch_by_task": factual_beats_mismatch_by_task,
    }
