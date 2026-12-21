"""Phase 1 — Experiment A1: Factual vs Mismatched Action Sensitivity Diagnostic.

Pure offline diagnostic (ZERO new simulation) on frozen shared-ForkState datasets
(Stage 2 and Stage 2B). Evaluates whether a world model accurately responds to the
specific candidate action sequence `a_i` rather than collapsing to state-only drift.

Metrics computed per horizon k in {1, 4, 8} across `exo`, `prop`, and `joint`:
  - factual_mse          : MSE(pred(s_t, a_i), delta_i)
  - static_mse           : MSE(0, delta_i)
  - shifted_mse          : MSE(pred(s_t, a_{(i+1) mod N}), delta_i)
  - all_mismatch_mse     : exact mean over all i != j of MSE(pred(s_t, a_j), delta_i)
  - mean_action_mse      : MSE(pred(s_t, mean_j(a_j)), delta_i)
  - zero_action_mse      : MSE(pred(s_t, 0), delta_i)
  - action_gain_vs_mismatch_pct : 100 * (all_mismatch_mse - factual_mse) / all_mismatch_mse
  - action_sensitivity_ratio    : Var_i(pred_i) / Var_i(delta_i)  (collapse detector)
  - relative_diff_mse    : mean_{i<j} ||(pred_i - pred_j) - (delta_i - delta_j)||^2
  - relative_diff_r2     : 1 - sum_{i<j}||(pred_i-pred_j)-(delta_i-delta_j)||^2 / sum_{i<j}||delta_i-delta_j||^2
  - relative_diff_cosine : mean_{i<j} cos(pred_i - pred_j, delta_i - delta_j)

Downstream k=8 exo manifold ranking specificity:
  - spearman_factual vs spearman_shifted (mean over all cyclic shifts s=1..N-1)
  - pair_acc_factual vs pair_acc_shifted
  - top1_12way_factual vs top1_12way_shifted
  - per-family (dp_base, dp_noisy, primitives) factual MSE breakdown
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from recal_dp.models.forward_world_model import load_world_model
from recovery.gate2_manifold import (
    build_expert_bank,
    concordance,
    knn_distance,
    resolve_wm_path,
    save_json,
    spearman_corr,
)
from recovery.proposals import DIVERSE_SPECS
from recovery.stage2_eval import load_stage2_records

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = {
    "L2": "stage2b_validation/libero2_slip_1121460",
    "L3": "stage2b_validation/libero3_slip_1121461",
    "L4_impulse": "stage2b_validation/libero4_eef_impulse_1121462",
    "L4_slip": "stage2_validation/libero4_1121253",
    "L8": "stage2_validation/libero8_1121254",
    "ToolHang": "stage2_validation/tool_hang_1121252",
}
FAMILIES = [fam for _, fam in DIVERSE_SPECS]


def compute_action_contrast_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    pred_mean_act: Optional[np.ndarray] = None,
    pred_zero_act: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Compute factual, mismatched, collapse, and pairwise relative metrics for one fork.

    Args:
        pred:   (N, D) predicted normalized deltas for N candidates from the same fork.
        target: (N, D) realized normalized deltas for the same N candidates.
    """
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError(f"Shape mismatch: pred={pred.shape}, target={target.shape}")

    valid = np.isfinite(pred).all(axis=1) & np.isfinite(target).all(axis=1)
    p = pred[valid]
    t = target[valid]
    n = p.shape[0]
    if n < 2:
        return {}

    factual_mse = float(np.mean((p - t) ** 2))
    static_mse = float(np.mean(t ** 2))
    shifted_p = np.roll(p, shift=1, axis=0)
    shifted_mse = float(np.mean((shifted_p - t) ** 2))

    # Exact average MSE over all off-diagonal mismatched pairs (i != j)
    diff_ij = p[None, :, :] - t[:, None, :]  # (N, N, D): pred_j - target_i
    mse_ij = np.mean(diff_ij ** 2, axis=-1)  # (N, N)
    off_mask = ~np.eye(n, dtype=bool)
    all_mismatch_mse = float(np.mean(mse_ij[off_mask]))

    gain_pct = (
        100.0 * (all_mismatch_mse - factual_mse) / all_mismatch_mse
        if all_mismatch_mse > 1e-12
        else None
    )

    # Spread ratio: across-candidate variance of predictions vs targets
    var_p = float(np.mean(np.var(p, axis=0)))
    var_t = float(np.mean(np.var(t, axis=0)))
    sens_ratio = var_p / var_t if var_t > 1e-12 else None

    # Pairwise relative difference error: ||(p_i - p_j) - (t_i - t_j)||^2 for all i < j
    iu, ju = np.triu_indices(n, k=1)
    dp = p[iu] - p[ju]  # (P, D)
    dt = t[iu] - t[ju]  # (P, D)
    rel_mse = float(np.mean((dp - dt) ** 2))
    dt_sq = float(np.mean(dt ** 2))
    rel_r2 = 1.0 - (rel_mse / dt_sq) if dt_sq > 1e-12 else None

    dp_norm = np.linalg.norm(dp, axis=-1)
    dt_norm = np.linalg.norm(dt, axis=-1)
    cos_valid = (dp_norm > 1e-9) & (dt_norm > 1e-9)
    rel_cos = (
        float(np.mean(np.sum(dp[cos_valid] * dt[cos_valid], axis=-1) / (dp_norm[cos_valid] * dt_norm[cos_valid])))
        if np.any(cos_valid)
        else None
    )

    out: Dict[str, Optional[float]] = {
        "factual_mse": factual_mse,
        "static_mse": static_mse,
        "shifted_mse": shifted_mse,
        "all_mismatch_mse": all_mismatch_mse,
        "action_gain_vs_mismatch_pct": gain_pct,
        "action_sensitivity_ratio": sens_ratio,
        "relative_diff_mse": rel_mse,
        "relative_diff_r2": rel_r2,
        "relative_diff_cosine": rel_cos,
    }
    if pred_mean_act is not None:
        pm = np.asarray(pred_mean_act, dtype=np.float64)
        out["mean_action_mse"] = float(np.mean((pm[None, :] - t) ** 2))
    if pred_zero_act is not None:
        pz = np.asarray(pred_zero_act, dtype=np.float64)
        out["zero_action_mse"] = float(np.mean((pz[None, :] - t) ** 2))
    return out


@torch.no_grad()
def predict_horizon_batch(
    model,
    context: np.ndarray,
    actions: np.ndarray,
    k: int,
    device: torch.device,
) -> np.ndarray:
    """Predict normalized (exo, prop) delta at horizon k for `actions` of shape (N, >=k, A)."""
    ctx = torch.as_tensor(context, dtype=torch.float32, device=device)[None]
    v0, p0, v, p = torch.split(ctx, [model.exo_dim, model.prop_dim] * 2, dim=1)
    acts = torch.as_tensor(actions[:, :k], dtype=torch.float32, device=device)
    n = acts.shape[0]
    mu_e, _, mu_p, _ = model.forward_horizon(
        k, v0.expand(n, -1), v.expand(n, -1), p0.expand(n, -1), p.expand(n, -1), acts
    )
    return torch.cat([mu_e, mu_p], dim=-1).cpu().numpy()


def _agg_dict_list(items: List[Dict[str, Optional[float]]]) -> Dict[str, Optional[float]]:
    if not items:
        return {}
    keys = sorted({k for d in items for k in d})
    out: Dict[str, Optional[float]] = {}
    for k in keys:
        vals = [d[k] for d in items if k in d and d[k] is not None and np.isfinite(d[k])]
        out[k] = round(float(np.mean(vals)), 5) if vals else None
    return out


@torch.no_grad()
def evaluate_model_action_sensitivity(
    rows: List[dict],
    model,
    bank: Dict[str, torch.Tensor],
    device: torch.device,
    horizons: Sequence[int] = (1, 4, 8),
    k_nn: int = 5,
    pool_key: str = "div12",
) -> dict:
    """Run full A1 factual-vs-mismatched action diagnostic on a list of Stage 2 rows."""
    exo_dim, prop_dim = model.exo_dim, model.prop_dim
    exo_mean, exo_std = model.exo_mean.cpu().numpy(), model.exo_std.cpu().numpy()
    forks = [r for r in rows if f"y_{pool_key}" in r and "data" in r]

    per_h: Dict[str, Dict[str, List[Dict[str, Optional[float]]]]] = {
        str(k): {"exo": [], "prop": [], "joint": []} for k in horizons if k in model.horizons
    }
    family_mse_k8: Dict[str, List[float]] = {}

    # Ranking specificity at max_k (typically k=8)
    rank_k = max(k for k in horizons if k in model.horizons)
    sp_fact: List[float] = []
    sp_shift: List[float] = []
    pa_fact: List[float] = []
    pa_shift: List[float] = []
    top1_fact_ok = 0
    top1_shift_ok_sum = 0.0
    n_rank_forks = 0

    for r in forks:
        d = r["data"]
        ctx = d["context"]
        acts = d[f"{pool_key}_actions"]  # (N, >=k, 7)
        mean_act = np.mean(acts, axis=0, keepdims=True).astype(np.float32)
        zero_act = np.zeros_like(mean_act, dtype=np.float32)

        for k in horizons:
            if k not in model.horizons:
                continue
            tgt_key = f"{pool_key}_target{k}"
            if tgt_key not in d:
                continue
            tgt = d[tgt_key]
            # Rescale target to this model's delta scale if saved scale differs
            model_scale = torch.cat(
                [getattr(model, f"d_exo_std_{k}"), getattr(model, f"d_prop_std_{k}")]
            ).cpu().numpy()
            saved_scale = d[f"scale{k}"]
            tgt_m = tgt * (saved_scale / model_scale)[None, :]

            pred = predict_horizon_batch(model, ctx, acts, k, device)
            pred_mean = predict_horizon_batch(model, ctx, mean_act, k, device)[0]
            pred_zero = predict_horizon_batch(model, ctx, zero_act, k, device)[0]

            m_exo = compute_action_contrast_metrics(
                pred[:, :exo_dim], tgt_m[:, :exo_dim], pred_mean[:exo_dim], pred_zero[:exo_dim]
            )
            m_prop = compute_action_contrast_metrics(
                pred[:, exo_dim:], tgt_m[:, exo_dim:], pred_mean[exo_dim:], pred_zero[exo_dim:]
            )
            m_joint = compute_action_contrast_metrics(pred, tgt_m, pred_mean, pred_zero)
            if m_exo:
                per_h[str(k)]["exo"].append(m_exo)
            if m_prop:
                per_h[str(k)]["prop"].append(m_prop)
            if m_joint:
                per_h[str(k)]["joint"].append(m_joint)

            if k == rank_k:
                valid = np.isfinite(tgt_m).all(axis=1)
                if pool_key == "div12" and len(FAMILIES) == pred.shape[0]:
                    for ci, fam in enumerate(FAMILIES):
                        if valid[ci]:
                            err = float(np.mean((pred[ci, :exo_dim] - tgt_m[ci, :exo_dim]) ** 2))
                            family_mse_k8.setdefault(fam, []).append(err)

                if valid.all():
                    origin = ctx[exo_dim + prop_dim :]
                    pred_states = origin[None, :] + pred * model_scale[None, :]
                    real_states = origin[None, :] + tgt * saved_scale[None, :]
                    ep = (pred_states[:, :exo_dim] - exo_mean) / exo_std
                    er = (real_states[:, :exo_dim] - exo_mean) / exo_std
                    d_pred = knn_distance(torch.from_numpy(ep.astype(np.float32)).to(device), bank["exo"], k_nn=k_nn)
                    d_real = knn_distance(torch.from_numpy(er.astype(np.float32)).to(device), bank["exo"], k_nn=k_nn)

                    rho_f = spearman_corr(d_pred, d_real)
                    if rho_f is not None:
                        sp_fact.append(rho_f)

                    n_c = len(d_pred)
                    shift_rhos = []
                    for sh in range(1, n_c):
                        r_s = spearman_corr(np.roll(d_pred, sh), d_real)
                        if r_s is not None:
                            shift_rhos.append(r_s)
                    if shift_rhos:
                        sp_shift.append(float(np.mean(shift_rhos)))

                    y = r[f"y_{pool_key}"]
                    c_f = concordance(y, -d_pred)
                    if c_f is not None:
                        pa_fact.append(c_f)
                        c_shifts = [concordance(y, -np.roll(d_pred, sh)) for sh in range(1, n_c)]
                        c_shifts = [v for v in c_shifts if v is not None]
                        if c_shifts:
                            pa_shift.append(float(np.mean(c_shifts)))

                    top1_fact_ok += int(y[int(np.argmin(d_pred))])
                    # Exact average top-1 success under uniform cyclic action mismatch
                    top1_shift_ok_sum += float(np.mean([int(y[int(np.argmin(np.roll(d_pred, sh)))]) for sh in range(1, n_c)]))
                    n_rank_forks += 1

    horizons_summary = {
        hk: {sp: _agg_dict_list(items) for sp, items in spaces.items()}
        for hk, spaces in per_h.items()
    }
    ranking_specificity = {
        "horizon": rank_k,
        "n_forks": n_rank_forks,
        "n_mixed_forks": len(pa_fact),
        "n_spearman": len(sp_fact),
        "spearman_factual": round(float(np.mean(sp_fact)), 4) if sp_fact else None,
        "spearman_mismatched_mean": round(float(np.mean(sp_shift)), 4) if sp_shift else None,
        "spearman_action_gain": (
            round(float(np.mean(sp_fact) - np.mean(sp_shift)), 4) if (sp_fact and sp_shift) else None
        ),
        "pair_acc_factual": round(float(np.mean(pa_fact)), 4) if pa_fact else None,
        "pair_acc_mismatched_mean": round(float(np.mean(pa_shift)), 4) if pa_shift else None,
        "pair_acc_action_gain": (
            round(float(np.mean(pa_fact) - np.mean(pa_shift)), 4) if (pa_fact and pa_shift) else None
        ),
        "top1_12way_factual_successes": top1_fact_ok,
        "top1_12way_mismatched_expected": round(top1_shift_ok_sum, 3),
        "family_exo_mse_at_rank_k": {
            fam: round(float(np.mean(vals)), 5) for fam, vals in sorted(family_mse_k8.items())
        },
    }
    return {
        "n_episodes": len(rows),
        "n_forks": len(forks),
        "n_override": sum(int(r.get("override_remaining", 0) > 0) for r in forks),
        "n_unknown_override": sum("override_remaining" not in r for r in forks),
        "pool": pool_key,
        "horizons": horizons_summary,
        "ranking_specificity": ranking_specificity,
    }


def resolve_models_for_task(task: str, matched_root: Optional[Path], extra_wms: List[str]) -> Dict[str, Path]:
    models: Dict[str, Path] = {"clean": resolve_wm_path(task, None)}
    ood_default = ROOT / f"checkpoints/world_model_{task}_ood_pilot/best.pt"
    if ood_default.exists():
        models["ood"] = ood_default
    if matched_root is not None:
        for arm in ("clean", "ood"):
            p = matched_root / task / f"{arm}.pt"
            if p.exists():
                models[f"matched_{arm}"] = p
    for spec in extra_wms:
        # Format: label=path  OR  task:label=path
        if ":" in spec.split("=", 1)[0]:
            t_target, rest = spec.split(":", 1)
            if t_target != task:
                continue
        else:
            rest = spec
        name, path_str = rest.split("=", 1)
        p = Path(path_str)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            raise FileNotFoundError(p)
        if name in models or name in {"real_8", "clean", "ood", "matched_clean", "matched_ood"}:
            raise ValueError(f"Duplicate or reserved WM label: {name}")
        models[name] = p
    return models


def print_a1_summary(label: str, mode: str, model_results: Dict[str, dict]) -> None:
    print(f"\n================ Phase 1 A1 | {label} [{mode}] ================", flush=True)
    for mname, res in model_results.items():
        h8 = res["horizons"].get("8", {}).get("exo", {})
        rk = res["ranking_specificity"]
        print(
            f"  {mname:18s} | k8_exo: fact={h8.get('factual_mse')} stat={h8.get('static_mse')} "
            f"mism={h8.get('all_mismatch_mse')} meanA={h8.get('mean_action_mse')} "
            f"gain={h8.get('action_gain_vs_mismatch_pct')}% sens={h8.get('action_sensitivity_ratio')} "
            f"relMSE={h8.get('relative_diff_mse')} relR2={h8.get('relative_diff_r2')} relCos={h8.get('relative_diff_cosine')}",
            flush=True,
        )
        print(
            f"  {'':18s} | rank8 : rho={rk.get('spearman_factual')} (mism={rk.get('spearman_mismatched_mean')}) "
            f"pa12={rk.get('pair_acc_factual')} (mism={rk.get('pair_acc_mismatched_mean')}) "
            f"top1={rk.get('top1_12way_factual_successes')}/{rk.get('n_forks')} (mism={rk.get('top1_12way_mismatched_expected')}) "
            f"famMSE={rk.get('family_exo_mse_at_rank_k')}",
            flush=True,
        )


def cohort_rows(task, mode, rows):
    if task == "libero4" and mode == "eef_impulse":
        return {"primary_25_40": [r for r in rows if 25 <= r["seed"] <= 40],
                "extended_25_49": [r for r in rows if 25 <= r["seed"] <= 49]}
    return {"all": rows}


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1 A1: Factual vs Mismatched Action Sensitivity Diagnostic")
    p.add_argument("--out", type=Path, default=ROOT / "results/phase1_dynamics/a1_action_sensitivity.json")
    p.add_argument("--datasets", nargs="+", default=list(DEFAULT_RUNS.keys()), help="Keys in DEFAULT_RUNS or label=relpath")
    p.add_argument("--matched_root", type=Path, default=ROOT / "checkpoints/stage2b_matched_1123329")
    p.add_argument("--extra_wm", nargs="*", default=[], help="Extra WMs as [task:]name=ckpt_path")
    p.add_argument("--pool", choices=("div12", "dp12"), default="div12")
    p.add_argument("--k_nn", type=int, default=5)
    p.add_argument("--include_clean", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.set_num_threads(1)
    report: Dict[str, dict] = {"protocol": "phase1_a1_action_sensitivity_v2", "pool": args.pool, "datasets": {}}

    bank_cache: Dict[str, Dict[str, torch.Tensor]] = {}
    for spec in args.datasets:
        if "=" in spec:
            label, rel = spec.split("=", 1)
            run_dir = Path(rel) if Path(rel).is_absolute() else ROOT / rel
        else:
            label = spec
            run_dir = ROOT / "results" / DEFAULT_RUNS[spec]

        cfg, rows = load_stage2_records(run_dir)
        task = cfg["task"]
        model_paths = resolve_models_for_task(task, args.matched_root, args.extra_wm)
        loaded = {name: load_world_model(str(path), device)[0] for name, path in model_paths.items()}
        if task not in bank_cache:
            bank_cache[task] = build_expert_bank(task, loaded["clean"], device)
        bank = bank_cache[task]

        ds_out = {"task": task, "run_dir": str(run_dir), "models": {k: str(v) for k, v in model_paths.items()}, "modes": {}}
        for mode in cfg["modes"]:
            if mode == "clean" and not args.include_clean:
                continue
            sub = [r for r in rows if r["mode"] == mode]
            if not sub:
                continue
            strata = ds_out.setdefault("strata", {}).setdefault(mode, {})
            for name, subset in cohort_rows(task, mode, sub).items():
                post = [r for r in subset if "data" in r and r.get("override_remaining") == 0]
                strata[name] = {}
                for group, samples in (("all", subset), ("override_free_forks", post)):
                    result = {key: evaluate_model_action_sensitivity(samples, model, bank, device,
                              k_nn=args.k_nn, pool_key=args.pool) for key, model in loaded.items()}
                    strata[name][group] = result
                    print_a1_summary(label, f"{mode}/{name}/{group}", result)
                if name != "extended_25_49":
                    ds_out["modes"][mode] = strata[name]["all"]
        report["datasets"][label] = ds_out

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, report)
    print(f"\n[Phase1-A1] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
