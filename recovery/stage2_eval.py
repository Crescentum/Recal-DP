"""Stage 2 / Stage 2B Paired Evaluation: Cross-Task & Cross-Perturbation Audit.

Evaluates all pre-registered comparison groups on shared-ForkState held-out
collections (`stage2_collect.py`), under BOTH perturbed (`slip` / `eef_impulse`)
and `clean` conditions:
  - B0  : Vanilla DP (Continue FIFO)
  - B1  : DP + WM-Abort (dp_0 single draw)
  - B2  : DP + WM-Noise (frozen `noisy_s08_a` action-space exploration)
  - B3  : DP + WM-Random (exact analytical expectation over Diverse-12)
  - B4  : DP-12 + Clean WM (+ FIFO)
  - B5  : DP-12 + OOD WM (+ FIFO)        [isolates heterogeneous proposal contribution]
  - A1  : Diverse-12 + Clean WM (+ FIFO) [isolates OOD calibration contribution]
  - A2  : Diverse-12 + OOD WM (12-way)   [isolates FIFO retention contribution]
  - Ours: Diverse-12 + OOD WM + FIFO (Stage 2B Primary) / Clean WM + FIFO (Stage 2 Legacy)
  - UB1 : DP-12 Oracle (+ FIFO)
  - UB2 : Diverse-12 Oracle (+ FIFO)

Includes:
  - Wilson 95% CIs and exact two-sided McNemar paired tests
  - Full mechanism diagnostics (perturbation rate, trigger rate, post-pert trigger recall,
    false trigger rate, override collision rate, pair accuracy, Spearman rho, MSE, families)
  - Recovery Utilization eta_recovery = (SR_Ours - SR_Vanilla) / (SR_Oracle - SR_Vanilla)
  - Actually-perturbed subset breakdown alongside full-cohort primary metrics
  - Stratified reporting (e.g., LIBERO-4 eef_impulse: 25..40 Primary, 41..49 Secondary, 25..49 Extended)
  - Pre-registered Stage 2B pass/fail checklist (and Stage 3 legacy checklist)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from recovery.stage2b_protocol import (check_cohort, check_checkpoint, digest,
                                      observed_event, apply_event_sidecar)
from recovery.proposals import NOISY_S08_IDX, build_causal_fifo_proxy

ROOT = Path(__file__).resolve().parents[1]


def exact_mcnemar_p(wins: int, losses: int) -> float:
    """Two-sided exact binomial McNemar p-value (zero external dependencies)."""
    n = int(wins + losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def wilson_ci95(successes: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(successes) / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def compute_recovery_utilization(sr_method: float, sr_vanilla: float, sr_oracle: float) -> Optional[float]:
    """eta_recovery = (SR_method - SR_vanilla) / (SR_oracle - SR_vanilla), None if denom <= 0."""
    denom = float(sr_oracle - sr_vanilla)
    if abs(denom) < 1e-12:
        return None
    return round(float(sr_method - sr_vanilla) / denom, 4)


def paired_comparison(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired binary outcome comparison of method `a` minus reference `b`."""
    n = max(1, len(a))
    wins = int(((a == 1) & (b == 0)).sum())
    losses = int(((a == 0) & (b == 1)).sum())
    return {
        "delta_pp": round(100.0 * (int(a.sum()) - int(b.sum())) / n, 2),
        "wins_losses": [wins, losses],
        "mcnemar_p": round(exact_mcnemar_p(wins, losses), 4),
    }


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = float(np.std(x))
    return (x - float(np.mean(x))) / sd if sd > 1e-12 else np.zeros_like(x)


def load_stage2_records(run_dir: Path, partial: bool = False) -> Tuple[dict, List[dict]]:
    cfg = json.loads((run_dir / "config.json").read_text())
    check_cohort(cfg)
    records: List[dict] = []
    for seed in range(cfg["start"], cfg["start"] + cfg["n"]):
        for mode in cfg["modes"]:
            p = run_dir / f"{seed}_{mode}.json"
            if partial and not p.exists():
                continue
            row = json.loads(p.read_text())
            if cfg.get("protocol", "").startswith("stage2b"):
                expected = dict(seed=seed, mode=mode, task=cfg["task"], trigger_mode=cfg["trigger"],
                                perturbation="none" if mode == "clean" else cfg["perturbation"],
                                threshold=cfg["frozen_threshold"])
                if any(row.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"Record configuration mismatch: {p}")
                apply_event_sidecar(run_dir, row)
            row["baseline"] = int(row["continued"]["success"])
            if row.get("intervention") is not None:
                if not row["verified"] or any(len(row[k]) != 12 for k in ("dp12_candidates","div12_candidates")):
                    raise ValueError(f"Incomplete or unverified fork in {p}")
                row["y_dp12"] = np.array([int(x["success"]) for x in row["dp12_candidates"]], dtype=np.int64)
                row["y_div12"] = np.array([int(x["success"]) for x in row["div12_candidates"]], dtype=np.int64)
                with np.load(p.with_suffix(".npz"), allow_pickle=False) as z:
                    row["data"] = dict(z)
            records.append(row)
    return cfg, records


@torch.no_grad()
def predict_pool(model, context: np.ndarray, actions_13: np.ndarray, device: torch.device) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Run `model.forward_horizon` on 13 action chunks (0..11 candidates + 12 causal commit_fifo proxy)."""
    ctx = torch.as_tensor(context, dtype=torch.float32, device=device)[None]
    v0, p0, v, p = torch.split(ctx, [model.exo_dim, model.prop_dim] * 2, dim=1)
    acts = torch.as_tensor(actions_13, dtype=torch.float32, device=device)
    N = acts.shape[0]
    inputs = [t.expand(N, -1) for t in (v0, v, p0, p)]

    mus, scales = {}, {}
    for k in (4, 8):
        mu_e, _, mu_p, _ = model.forward_horizon(k, *inputs, acts[:, :k])
        mus[k] = torch.cat([mu_e, mu_p], dim=-1).cpu().numpy()
        scales[k] = torch.cat(
            [getattr(model, f"d_exo_std_{k}"), getattr(model, f"d_prop_std_{k}")], dim=-1
        ).cpu().numpy()
    return mus, scales


def score_pool_distances(
    model,
    bank: Dict[str, torch.Tensor],
    context: np.ndarray,
    actions_13: np.ndarray,
    device: torch.device,
    k_nn: int = 5,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Compute kNN distances in `exo` and `joint` spaces at k=4 and k=8 for all 13 chunks."""
    exo_dim, prop_dim = model.exo_dim, model.prop_dim
    exo_mean, exo_std = model.exo_mean.cpu().numpy(), model.exo_std.cpu().numpy()
    prop_mean, prop_std = model.prop_mean.cpu().numpy(), model.prop_std.cpu().numpy()
    origin = context[exo_dim + prop_dim :]

    mus, scales = predict_pool(model, context, actions_13, device)
    dists: Dict[int, Dict[str, np.ndarray]] = {}
    for k in (4, 8):
        states = origin[None, :] + mus[k] * scales[k][None, :]
        e = (states[:, :exo_dim] - exo_mean) / exo_std
        p = (states[:, exo_dim : exo_dim + prop_dim] - prop_mean) / prop_std
        j = np.concatenate([e, p], axis=-1)
        dists[k] = {
            "exo": knn_distance(torch.from_numpy(e.astype(np.float32)).to(device), bank["exo"], k_nn=k_nn),
            "joint": knn_distance(torch.from_numpy(j.astype(np.float32)).to(device), bank["joint"], k_nn=k_nn),
            "mu": mus[k],
        }
    return dists


def secondary_scores(distances, pool_size):
    """Standardize only within the actual choice set (12 or 13)."""
    return 0.5 * zscore(-distances[4]["joint"][:pool_size]) + 0.5 * zscore(-distances[8]["joint"][:pool_size])


def select_from_scores(scores_13: np.ndarray, use_13way: bool, margin_std: float = 0.0) -> int:
    s12 = scores_13[:12]
    best12 = int(np.argmax(s12))
    if not use_13way:
        return best12
    fifo_idx = 12
    spread = max(float(np.std(scores_13)), 1e-6)
    if (s12[best12] - scores_13[fifo_idx]) > margin_std * spread:
        return best12
    return fifo_idx


def summarize_binary_method(
    name: str,
    outcomes: np.ndarray,
    b0_outcomes: np.ndarray,
    b2_outcomes: np.ndarray,
    extra: Optional[dict] = None,
) -> dict:
    n = len(outcomes)
    ok = int(outcomes.sum())
    w_b0 = int(((outcomes == 1) & (b0_outcomes == 0)).sum())
    l_b0 = int(((outcomes == 0) & (b0_outcomes == 1)).sum())
    w_b2 = int(((outcomes == 1) & (b2_outcomes == 0)).sum())
    l_b2 = int(((outcomes == 0) & (b2_outcomes == 1)).sum())
    ci_lo, ci_hi = wilson_ci95(ok, n)
    out = {
        "method": name,
        "successes": ok,
        "n": n,
        "success_rate": round(ok / max(1, n), 4),
        "ci95_wilson": [ci_lo, ci_hi],
        "delta_vs_B0_pp": round(100.0 * (ok - int(b0_outcomes.sum())) / max(1, n), 2),
        "wins_losses_vs_B0": [w_b0, l_b0],
        "mcnemar_p_vs_B0": round(exact_mcnemar_p(w_b0, l_b0), 4),
        "delta_vs_B2_pp": round(100.0 * (ok - int(b2_outcomes.sum())) / max(1, n), 2),
        "wins_losses_vs_B2": [w_b2, l_b2],
        "mcnemar_p_vs_B2": round(exact_mcnemar_p(w_b2, l_b2), 4),
    }
    if extra:
        out.update(extra)
    return out


def evaluate_condition(
    rows: List[dict],
    clean_wm,
    ood_wm,
    bank: Dict[str, torch.Tensor],
    device: torch.device,
    k_nn: int = 5,
    primary_model: str = "clean_wm",
    mode_name: str = "slip",
    include_perturbed_subset: bool = True,
) -> dict:
    n = len(rows)
    forks = [r for r in rows if "y_div12" in r]
    is_clean = (mode_name == "clean")

    # Queue exactness & trigger/perturbation mechanism diagnostics
    q_zero = sum(int(r["queue"] == 0) for r in forks)
    q_full = sum(int(r["queue"] == 8) for r in forks)
    q_partial = sum(int(0 < r["queue"] < 8) for r in forks)
    ov_cnt = sum(int(r.get("override_remaining", 0) > 0) for r in forks)

    events = [observed_event(r) for r in rows]
    missing = [r["seed"] for r, e in zip(rows, events) if e is None]
    slipped_cnt = sum(e is not None and e >= 0 for e in events)
    # A scheduled override at t has not affected the observation at t yet.
    post_pert_forks = sum(
        e is not None and e >= 0 and r.get("intervention") is not None
        and int(r["intervention"]) > e for r, e in zip(rows, events)
    )
    false_triggers = len(forks) - post_pert_forks

    # Precompute deterministic outcomes for B0, B1, B2, UB1, UB2 and exact analytical B3
    b0 = np.array([r["baseline"] for r in rows], dtype=np.int64)
    b1 = np.array([int(r["y_dp12"][0]) if "y_dp12" in r else r["baseline"] for r in rows], dtype=np.int64)
    b2 = np.array([int(r["y_div12"][NOISY_S08_IDX]) if "y_div12" in r else r["baseline"] for r in rows], dtype=np.int64)
    b3_expected = float(sum(float(r["y_div12"].mean()) if "y_div12" in r else float(r["baseline"]) for r in rows))

    ub1_12 = np.array([int(r["y_dp12"].max()) if "y_dp12" in r else r["baseline"] for r in rows], dtype=np.int64)
    ub1_13 = np.array([max(int(r["y_dp12"].max()), r["baseline"]) if "y_dp12" in r else r["baseline"] for r in rows], dtype=np.int64)
    ub2_12 = np.array([int(r["y_div12"].max()) if "y_div12" in r else r["baseline"] for r in rows], dtype=np.int64)
    ub2_13 = np.array([max(int(r["y_div12"].max()), r["baseline"]) if "y_div12" in r else r["baseline"] for r in rows], dtype=np.int64)

    wm_models = [("clean_wm", clean_wm)]
    if ood_wm is not None:
        wm_models.append(("ood_wm", ood_wm))

    # Precompute realized k8 exo manifold distances on Diverse-12 for Spearman diagnostic
    exo_dim, prop_dim = clean_wm.exo_dim, clean_wm.prop_dim
    exo_mean, exo_std = clean_wm.exo_mean.cpu().numpy(), clean_wm.exo_std.cpu().numpy()
    real_div_exo8: Dict[int, Optional[np.ndarray]] = {}
    for r in forks:
        d = r["data"]
        origin = d["context"][exo_dim + prop_dim :]
        tgt = d["div12_target8"]
        valid = np.isfinite(tgt).all(axis=1)
        if valid.any():
            st = origin[None, :] + tgt[valid] * d["scale8"][None, :]
            e = (st[:, :exo_dim] - exo_mean) / exo_std
            arr = np.full((12,), np.nan, dtype=np.float64)
            arr[valid] = knn_distance(torch.from_numpy(e.astype(np.float32)).to(device), bank["exo"], k_nn=k_nn)
            real_div_exo8[id(r)] = arr
        else:
            real_div_exo8[id(r)] = None

    def run_wm_selectors(model) -> dict:
        keys = [
            "dp12_primary_12way", "dp12_primary_13way",
            "div12_primary_12way", "div12_primary_13way",
            "dp12_secondary_12way", "dp12_secondary_13way",
            "div12_secondary_12way", "div12_secondary_13way",
        ]
        outcomes = {k: b0.copy() for k in keys}
        switches = {k: 0 for k in keys}
        pair_accs = {k: [] for k in ("dp12_primary_12", "div12_primary_12", "div12_primary_13", "div12_secondary_12")}
        spearmans_exo8: List[float] = []
        mse_div8_fact, mse_div8_static = [], []
        fam_primary13: Dict[str, int] = {}

        for row_idx, r in enumerate(rows):
            if "y_div12" not in r:
                continue
            d = r["data"]
            ctx = d["context"]
            fifo_proxy = build_causal_fifo_proxy(d["pending"], r["queue"], d["dp12_actions"][0])[None, :, :]

            dp13_acts = np.concatenate([d["dp12_actions"], fifo_proxy], axis=0)
            div13_acts = np.concatenate([d["div12_actions"], fifo_proxy], axis=0)

            dp_d = score_pool_distances(model, bank, ctx, dp13_acts, device, k_nn=k_nn)
            div_d = score_pool_distances(model, bank, ctx, div13_acts, device, k_nn=k_nn)

            dp_s_prim = -dp_d[8]["exo"]
            div_s_prim = -div_d[8]["exo"]
            dp_s_sec = secondary_scores(dp_d, 13)
            div_s_sec = secondary_scores(div_d, 13)
            dp_s_sec12 = secondary_scores(dp_d, 12)
            div_s_sec12 = secondary_scores(div_d, 12)

            y_dp13 = np.concatenate([r["y_dp12"], [r["baseline"]]])
            y_div13 = np.concatenate([r["y_div12"], [r["baseline"]]])

            for pk, yy, ss in (
                ("dp12_primary_12", r["y_dp12"], dp_s_prim[:12]),
                ("div12_primary_12", r["y_div12"], div_s_prim[:12]),
                ("div12_primary_13", y_div13, div_s_prim),
                ("div12_secondary_12", r["y_div12"], div_s_sec12),
            ):
                c = concordance(yy, ss)
                if c is not None:
                    pair_accs[pk].append(c)

            if real_div_exo8[id(r)] is not None:
                rho = spearman_corr(div_d[8]["exo"][:12], real_div_exo8[id(r)])
                if rho is not None:
                    spearmans_exo8.append(rho)
            tgt8 = d["div12_target8"]
            valid8 = np.isfinite(tgt8).all(axis=1)
            if valid8.any():
                mse_div8_fact.append(float(np.mean((tgt8[valid8] - div_d[8]["mu"][:12][valid8]) ** 2)))
                mse_div8_static.append(float(np.mean(tgt8[valid8] ** 2)))

            specs = [
                ("dp12_primary_12way", dp_s_prim, y_dp13, False, 0.0),
                ("dp12_primary_13way", dp_s_prim, y_dp13, True, 0.0),
                ("div12_primary_12way", div_s_prim, y_div13, False, 0.0),
                ("div12_primary_13way", div_s_prim, y_div13, True, 0.0),
                ("dp12_secondary_12way", dp_s_sec12, y_dp13, False, 0.0),
                ("dp12_secondary_13way", dp_s_sec, y_dp13, True, 0.25),
                ("div12_secondary_12way", div_s_sec12, y_div13, False, 0.0),
                ("div12_secondary_13way", div_s_sec, y_div13, True, 0.25),
            ]
            for sk, sc_vec, y_vec, u13, marg in specs:
                idx = select_from_scores(sc_vec, u13, marg)
                outcomes[sk][row_idx] = int(y_vec[idx])
                if idx != 12:
                    switches[sk] += 1
                if sk == "div12_primary_13way":
                    fam = "commit_fifo" if idx == 12 else r["div12_candidates"][idx]["family"]
                    fam_primary13[fam] = fam_primary13.get(fam, 0) + 1

        return {
            "outcomes": outcomes,
            "switches": switches,
            "pair_accs": {k: (round(float(np.mean(v)), 4) if v else None) for k, v in pair_accs.items()},
            "spearman_div12_exo8": round(float(np.mean(spearmans_exo8)), 4) if spearmans_exo8 else None,
            "div12_k8_factual_mse": round(float(np.mean(mse_div8_fact)), 5) if mse_div8_fact else None,
            "div12_k8_static_mse": round(float(np.mean(mse_div8_static)), 5) if mse_div8_static else None,
            "primary13_chosen_families": fam_primary13,
        }

    wm_res = {name: run_wm_selectors(m) for name, m in wm_models}
    cw = wm_res["clean_wm"]
    ow = wm_res.get("ood_wm")

    n_forks = max(1, len(forks))
    sr_b0 = float(b0.mean()) if n > 0 else 0.0
    sr_ub2 = float(ub2_13.mean()) if n > 0 else 0.0
    sr_ub1 = float(ub1_13.mean()) if n > 0 else 0.0

    ood_primary = (primary_model == "ood_wm") and (ow is not None)
    clean_div13_name = "A1_Div12_FIFO_CleanWM_13way" if ood_primary else "Ours_Primary_Div12_FIFO_CleanWM_13way"
    clean_div12_name = "A1b_Div12_CleanWM_12way" if ood_primary else "B5_Diverse12_CleanWM_12way"
    ood_dp13_name = "B5_DP12_OODWM_13way" if ood_primary else "Ablation_DP12_OODWM_13way"
    ood_div12_name = "A2_Div12_OODWM_12way" if ood_primary else "Ablation_Div12_OODWM_12way"
    ood_div13_name = "Ours_Primary_Div12_FIFO_OODWM_13way" if ood_primary else "Ablation_Div12_FIFO_OODWM_13way"

    table_primary = [
        summarize_binary_method("B0_Vanilla_DP", b0, b0, b2),
        summarize_binary_method("B1_DP_WM_Abort", b1, b0, b2),
        summarize_binary_method("B2_DP_WM_Noise_s08", b2, b0, b2),
        {
            "method": "B3_DP_WM_Random_Exact",
            "successes": round(b3_expected, 3),
            "n": n,
            "success_rate": round(b3_expected / max(1, n), 4),
            "delta_vs_B0_pp": round(100.0 * (b3_expected - int(b0.sum())) / max(1, n), 2),
            "delta_vs_B2_pp": round(100.0 * (b3_expected - int(b2.sum())) / max(1, n), 2),
            "note": "Exact analytical uniform expectation across Diverse-12",
        },
        summarize_binary_method(
            "B4_DP12_CleanWM_12way", cw["outcomes"]["dp12_primary_12way"], b0, b2,
            {"pair_acc_12": cw["pair_accs"]["dp12_primary_12"], "switch_rate": 1.0 if forks else 0.0},
        ),
        summarize_binary_method(
            "B4_DP12_CleanWM_13way", cw["outcomes"]["dp12_primary_13way"], b0, b2,
            {"pair_acc_12": cw["pair_accs"]["dp12_primary_12"], "switch_rate": round(cw["switches"]["dp12_primary_13way"] / n_forks, 4)},
        ),
    ]
    if ow is not None and ood_primary:
        table_primary.append(
            summarize_binary_method(
                ood_dp13_name, ow["outcomes"]["dp12_primary_13way"], b0, b2,
                {"pair_acc_12": ow["pair_accs"]["dp12_primary_12"], "switch_rate": round(ow["switches"]["dp12_primary_13way"] / n_forks, 4)},
            )
        )
    table_primary.extend([
        summarize_binary_method(
            clean_div12_name, cw["outcomes"]["div12_primary_12way"], b0, b2,
            {"pair_acc_12": cw["pair_accs"]["div12_primary_12"], "switch_rate": 1.0 if forks else 0.0},
        ),
        summarize_binary_method(
            clean_div13_name, cw["outcomes"]["div12_primary_13way"], b0, b2,
            {
                "pair_acc_12": cw["pair_accs"]["div12_primary_12"],
                "pair_acc_13": cw["pair_accs"]["div12_primary_13"],
                "switch_rate": round(cw["switches"]["div12_primary_13way"] / n_forks, 4),
                "chosen_families": cw["primary13_chosen_families"],
                "recovery_utilization": compute_recovery_utilization(float(cw["outcomes"]["div12_primary_13way"].mean()) if n > 0 else 0.0, sr_b0, sr_ub2),
            },
        ),
    ])
    if ow is not None:
        if not ood_primary:
            table_primary.append(
                summarize_binary_method(
                    ood_dp13_name, ow["outcomes"]["dp12_primary_13way"], b0, b2,
                    {"pair_acc_12": ow["pair_accs"]["dp12_primary_12"], "switch_rate": round(ow["switches"]["dp12_primary_13way"] / n_forks, 4)},
                )
            )
        table_primary.extend([
            summarize_binary_method(
                ood_div12_name, ow["outcomes"]["div12_primary_12way"], b0, b2,
                {"pair_acc_12": ow["pair_accs"]["div12_primary_12"], "switch_rate": 1.0 if forks else 0.0},
            ),
            summarize_binary_method(
                ood_div13_name, ow["outcomes"]["div12_primary_13way"], b0, b2,
                {
                    "pair_acc_12": ow["pair_accs"]["div12_primary_12"],
                    "pair_acc_13": ow["pair_accs"]["div12_primary_13"],
                    "switch_rate": round(ow["switches"]["div12_primary_13way"] / n_forks, 4),
                    "chosen_families": ow["primary13_chosen_families"],
                    "recovery_utilization": compute_recovery_utilization(float(ow["outcomes"]["div12_primary_13way"].mean()) if n > 0 else 0.0, sr_b0, sr_ub2),
                },
            ),
        ])
    table_primary.extend([
        summarize_binary_method("UB1_DP12_Oracle_12way", ub1_12, b0, b2),
        summarize_binary_method("UB1_DP12_Oracle_13way", ub1_13, b0, b2),
        summarize_binary_method("UB2_Diverse12_Oracle_12way", ub2_12, b0, b2),
        summarize_binary_method("UB2_Diverse12_Oracle_13way", ub2_13, b0, b2),
    ])

    table_secondary = [
        summarize_binary_method("Sec_DP12_CleanWM_13way_m025", cw["outcomes"]["dp12_secondary_13way"], b0, b2),
        summarize_binary_method("Sec_Div12_CleanWM_12way", cw["outcomes"]["div12_secondary_12way"], b0, b2),
        summarize_binary_method("Sec_Div12_FIFO_CleanWM_13way_m025", cw["outcomes"]["div12_secondary_13way"], b0, b2),
    ]
    if ow is not None:
        table_secondary.extend([
            summarize_binary_method("Sec_DP12_OODWM_13way_m025", ow["outcomes"]["dp12_secondary_13way"], b0, b2),
            summarize_binary_method("Sec_Div12_OODWM_12way", ow["outcomes"]["div12_secondary_12way"], b0, b2),
            summarize_binary_method("Sec_Div12_FIFO_OODWM_13way_m025", ow["outcomes"]["div12_secondary_13way"], b0, b2),
        ])

    # Core paired ablation comparisons for Primary Ours
    ours_vec = ow["outcomes"]["div12_primary_13way"] if ood_primary else cw["outcomes"]["div12_primary_13way"]
    key_ablations = {
        "ours_vs_B0_vanilla": paired_comparison(ours_vec, b0),
        "ours_vs_B1_abort": paired_comparison(ours_vec, b1),
        "ours_vs_B2_noise": paired_comparison(ours_vec, b2),
        "ours_vs_B4_dp12_clean": paired_comparison(ours_vec, cw["outcomes"]["dp12_primary_13way"]),
    }
    if ow is not None:
        key_ablations.update({
            "ours_vs_B5_dp12_ood_heterogeneity": paired_comparison(ours_vec, ow["outcomes"]["dp12_primary_13way"]),
            "ours_vs_A1_clean_wm_ood_calibration": paired_comparison(ours_vec, cw["outcomes"]["div12_primary_13way"]),
            "ours_vs_A2_no_fifo_retention": paired_comparison(ours_vec, ow["outcomes"]["div12_primary_12way"]),
        })

    result = {
        "n_episodes": n,
        "n_forks": len(forks),
        "slipped_episodes": None if missing else slipped_cnt,
        "known_perturbed_episodes": slipped_cnt,
        "fifo_event_unknown_seeds": missing,
        "event_reference": "continued FIFO, first applied action; observation must follow it",
        "actual_perturbation_rate": None if missing else round(slipped_cnt / max(1, n), 4),
        "trigger_rate": round(len(forks) / max(1, n), 4),
        "post_pert_forks": post_pert_forks,
        "post_pert_trigger_recall": round(post_pert_forks / slipped_cnt, 4) if slipped_cnt > 0 and not missing else None,
        "false_triggers": false_triggers,
        "false_trigger_rate": round(false_triggers / max(1, n), 4),
        "forks_during_override": ov_cnt,
        "fork_during_override_rate": round(ov_cnt / len(forks), 4) if forks else None,
        "oracle_headroom_dp12_pp": round(100.0 * (sr_ub1 - sr_b0), 2),
        "oracle_headroom_diverse12_pp": round(100.0 * (sr_ub2 - sr_b0), 2),
        "recovery_utilization_primary": compute_recovery_utilization(float(ours_vec.mean()) if n > 0 else 0.0, sr_b0, sr_ub2),
        "recovery_utilization_clean_wm": compute_recovery_utilization(float(cw["outcomes"]["div12_primary_13way"].mean()) if n > 0 else 0.0, sr_b0, sr_ub2),
        "recovery_utilization_ood_wm": compute_recovery_utilization(float(ow["outcomes"]["div12_primary_13way"].mean()) if (ow is not None and n > 0) else 0.0, sr_b0, sr_ub2) if ow is not None else None,
        "fifo_proxy_audit": {
            "proxy_rule": "pending[:queue] + dp0[queue:8] (strictly causal at step t_r)",
            "queue_eq_0_exact": q_zero,
            "queue_eq_8_exact": q_full,
            "queue_1_to_7_causal_proxy": q_partial,
        },
        "wm_diagnostics": {
            name: {
                "spearman_div12_exo8": res["spearman_div12_exo8"],
                "div12_k8_factual_mse": res["div12_k8_factual_mse"],
                "div12_k8_static_mse": res["div12_k8_static_mse"],
                "pair_acc_div12_12way": res["pair_accs"]["div12_primary_12"],
                "pair_acc_div12_13way": res["pair_accs"]["div12_primary_13"],
                "pair_acc_dp12_12way": res["pair_accs"]["dp12_primary_12"],
            }
            for name, res in wm_res.items()
        },
        "key_paired_ablations": key_ablations,
        "primary_rule_exo_k8_table": table_primary,
        "secondary_rule_joint_k48_m025_table": table_secondary,
    }

    if include_perturbed_subset and (not is_clean):
        if missing:
            result["actually_perturbed_subset"] = None
            return result
        pert_rows = [r for r, e in zip(rows, events) if e >= 0]
        if 0 < len(pert_rows) < len(rows):
            result["actually_perturbed_subset"] = evaluate_condition(
                pert_rows,
                clean_wm,
                ood_wm,
                bank,
                device,
                k_nn=k_nn,
                primary_model=primary_model,
                mode_name=mode_name,
                include_perturbed_subset=False,
            )
        elif len(pert_rows) == len(rows):
            result["actually_perturbed_subset"] = "identical_to_full_cohort_100pct_perturbed"

    return result


def print_stage2_table(task: str, mode: str, cond: dict, label: str = "") -> None:
    hdr = f"{task} | mode={mode}" + (f" | {label}" if label else "")
    print(
        f"\n================ {hdr} (n={cond['n_episodes']}, slipped={cond['slipped_episodes']}, "
        f"forks={cond['n_forks']}, recall={cond['post_pert_trigger_recall']}, ov={cond['forks_during_override']}, "
        f"eta={cond['recovery_utilization_primary']}) ================",
        flush=True,
    )
    print(f"  FIFO proxy audit: {cond['fifo_proxy_audit']}", flush=True)
    print(f"  WM diagnostics  : {cond['wm_diagnostics']}", flush=True)
    print("  [PRIMARY FROZEN RULE: exo_k8_global_knn, k_nn=5, margin=0.0]", flush=True)
    for row in cond["primary_rule_exo_k8_table"]:
        p_b0 = f"p={row['mcnemar_p_vs_B0']:.3f}" if "mcnemar_p_vs_B0" in row else "       "
        wl0 = f"+{row['wins_losses_vs_B0'][0]}/-{row['wins_losses_vs_B0'][1]}" if "wins_losses_vs_B0" in row else "     "
        pa = f"pa12={row['pair_acc_12']:.3f}" if row.get("pair_acc_12") is not None else ""
        print(
            f"    {row['method']:38s} | {str(row['successes']):>6s}/{row['n']:<2d} ({100*row['success_rate']:5.1f}%) "
            f"| vsB0:{row['delta_vs_B0_pp']:+6.2f}pp ({wl0} {p_b0}) | vsB2:{row['delta_vs_B2_pp']:+6.2f}pp {pa}",
            flush=True,
        )
    print("  [KEY PAIRED ABLATIONS (Primary Ours)]", flush=True)
    for k, v in cond["key_paired_ablations"].items():
        print(f"    {k:38s}: {v['delta_pp']:+6.2f}pp (+{v['wins_losses'][0]}/-{v['wins_losses'][1]}, p={v['mcnemar_p']:.4f})", flush=True)


def get_perturbed_mode_key(conditions: dict) -> Optional[str]:
    for k in conditions:
        if k != "clean":
            return k
    return None


def build_stage3_checklist(conditions: dict, primary_model: str = "clean_wm") -> dict:
    """Evaluate pre-registered Stage 2B / Stage 3 decision criteria."""
    pkey = get_perturbed_mode_key(conditions)
    if pkey is None:
        return {}
    pert = conditions[pkey]
    clean = conditions.get("clean")
    by_name = {r["method"]: r for r in pert["primary_rule_exo_k8_table"]}

    ood_primary = (primary_model == "ood_wm") and ("Ours_Primary_Div12_FIFO_OODWM_13way" in by_name)
    ours_key = "Ours_Primary_Div12_FIFO_OODWM_13way" if ood_primary else "Ours_Primary_Div12_FIFO_CleanWM_13way"
    clean_key = "A1_Div12_FIFO_CleanWM_13way" if ood_primary else "Ours_Primary_Div12_FIFO_CleanWM_13way"
    dp12_ood_key = "B5_DP12_OODWM_13way" if ood_primary else "Ablation_DP12_OODWM_13way"
    no_fifo_key = "A2_Div12_OODWM_12way" if ood_primary else "Ablation_Div12_OODWM_12way"

    ours = by_name[ours_key]
    b0 = by_name["B0_Vanilla_DP"]
    b1 = by_name["B1_DP_WM_Abort"]
    b2 = by_name["B2_DP_WM_Noise_s08"]
    b3 = by_name["B3_DP_WM_Random_Exact"]
    b4 = by_name["B4_DP12_CleanWM_13way"]
    b5 = by_name.get(dp12_ood_key)
    a1 = by_name.get(clean_key)
    a2 = by_name.get(no_fifo_key)
    ub2 = by_name["UB2_Diverse12_Oracle_13way"]

    clean_ok = None
    clean_delta = None
    if clean is not None:
        cb = {r["method"]: r for r in clean["primary_rule_exo_k8_table"]}
        clean_delta = cb[ours_key]["delta_vs_B0_pp"]
        clean_ok = bool(clean_delta >= -2.0)

    pa_ood = pert["wm_diagnostics"].get("ood_wm", {}).get("pair_acc_div12_12way")
    pa_clean = pert["wm_diagnostics"].get("clean_wm", {}).get("pair_acc_div12_12way")
    eta = pert.get("recovery_utilization_primary")

    return {
        "primary_method": ours_key,
        "pair_accuracy_pool": "diverse12_without_fifo",
        "perturbed_mode": pkey,
        "ours_vs_B0_vanilla_pp": ours["delta_vs_B0_pp"],
        "ours_vs_B1_abort_pp": round(100.0 * (ours["successes"] - b1["successes"]) / max(1, ours["n"]), 2),
        "ours_vs_B2_noise_pp": ours["delta_vs_B2_pp"],
        "ours_vs_B3_random_pp": round(100.0 * (ours["successes"] - b3["successes"]) / max(1, ours["n"]), 2),
        "ours_vs_B4_dp12_clean_pp": round(100.0 * (ours["successes"] - b4["successes"]) / max(1, ours["n"]), 2),
        "ours_vs_B5_dp12_ood_pp": round(100.0 * (ours["successes"] - b5["successes"]) / max(1, ours["n"]), 2) if b5 else None,
        "ours_vs_A1_clean_wm_pp": round(100.0 * (ours["successes"] - a1["successes"]) / max(1, ours["n"]), 2) if a1 else None,
        "ours_vs_A2_no_fifo_pp": round(100.0 * (ours["successes"] - a2["successes"]) / max(1, ours["n"]), 2) if a2 else None,
        "c1_beats_fixed_noise_B2": bool(ours["successes"] > b2["successes"]),
        "c2_beats_random_B3_and_DP12": bool((ours["successes"] > b3["successes"]) and (ours["successes"] > (b5["successes"] if (ood_primary and b5) else b4["successes"]))),
        "c3_positive_gain_vs_vanilla_B0": bool(ours["successes"] > b0["successes"]),
        "c3b_gain_ge_10pp_vs_vanilla": bool(ours["delta_vs_B0_pp"] >= 10.0),
        "c4_remaining_oracle_headroom_pp": round(100.0 * (ub2["successes"] - ours["successes"]) / max(1, ours["n"]), 2),
        "c5_clean_no_degradation": clean_ok,
        "c5_clean_delta_vs_B0_pp": clean_delta,
        "mech_ood_pair_acc_ge_065": (bool(pa_ood >= 0.65) if pa_ood is not None else None),
        "mech_ood_improves_pair_acc_over_clean": (bool(pa_ood > pa_clean) if (pa_ood is not None and pa_clean is not None) else None),
        "mech_diverse_oracle_headroom_pp": pert["oracle_headroom_diverse12_pp"],
        "mech_diverse_oracle_headroom_ge_15pp": bool(pert["oracle_headroom_diverse12_pp"] >= 15.0),
        "mech_recovery_utilization": eta,
        "mech_recovery_utilization_ge_40pct": (bool(eta >= 0.40) if eta is not None else None),
    }


def parse_strata(raw_strata: Optional[List[str]], cfg: dict) -> List[Tuple[str, int, int]]:
    out: List[Tuple[str, int, int]] = []
    if raw_strata:
        for spec in raw_strata:
            label, lo, hi = spec.split(":")
            out.append((label, int(lo), int(hi)))
        return out
    # Auto-stratify LIBERO-4 cross-perturbation 25..49 per Stage 2B protocol
    s0 = int(cfg["start"])
    s1 = s0 + int(cfg["n"]) - 1
    if cfg.get("task") == "libero4" and cfg.get("cross_perturbation") and s0 <= 25 and s1 >= 49:
        out = [
            ("primary_25_40", 25, 40),
            ("secondary_41_49", 41, 49),
            ("extended_25_49", 25, 49),
        ]
    return out


def select_primary_cohort(report):
    report["primary_cohort"] = "full"
    if "primary_25_40" in report.get("strata", {}):
        label = "primary_25_40"
        primary = report["strata"][label]
        report["primary_cohort"] = label
        report["full_cohort_checklist"] = report["stage3_readiness_checklist"]
        report["stage3_readiness_checklist"] = primary["checklist"]
        print("Decision cohort: strata.primary_25_40 (16); full conditions are descriptive only.")


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2 / Stage 2B Paired Evaluation")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--audited", action="store_true", help="Write separate post-replay report")
    p.add_argument("--matched_dir", type=Path, help="Score both fixed-epoch arms separately from primary")
    p.add_argument("--ood_wm_ckpt", type=Path, default=None)
    p.add_argument("--primary_model", choices=("clean_wm", "ood_wm"), default=None)
    p.add_argument("--strata", nargs="*", default=None, help="Optional seed strata as label:start:end_inclusive")
    p.add_argument("--k_nn", type=int, default=5)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    if (args.audited and args.matched_dir) or (args.partial and (args.audited or args.matched_dir)):
        p.error("Choose one of --audited, --matched_dir or --partial")
    cfg, rows = load_stage2_records(args.run_dir, partial=args.partial)
    if args.audited and any(observed_event(row) is None for row in rows):
        raise ValueError("Complete FIFO event replay before audited scoring")
    task = cfg["task"]
    primary_model = args.primary_model or ("ood_wm" if str(cfg.get("protocol", "")).startswith("stage2b") else "clean_wm")

    clean_wm_path = resolve_wm_path(task, None)
    ood_wm_path = args.ood_wm_ckpt or (ROOT / f"checkpoints/world_model_{task}_ood_pilot/best.pt")

    if cfg.get("protocol", "").startswith("stage2b"):
        if primary_model != "ood_wm" or args.k_nn != 5 or args.strata or args.ood_wm_ckpt:
            raise ValueError("Do not override frozen Stage 2B settings")
    if args.matched_dir:
        if task not in ("libero2", "libero3") or not cfg.get("protocol","").startswith("stage2b"):
            raise ValueError("Matched training is restricted to E1/E2")
        clean_wm_path = args.matched_dir / "clean.pt"
        ood_wm_path = args.matched_dir / "ood.pt"
    clean_wm, clean_meta = load_world_model(str(clean_wm_path), device)
    ood_wm, ood_meta = load_world_model(str(ood_wm_path), device) if ood_wm_path.exists() else (None, {})
    if args.matched_dir:
        from recovery.stage2b_audit import validate_pair
        validate_pair(task, clean_meta, ood_meta)
        pair = json.loads((args.matched_dir / "pair.json").read_text())
        if pair["weights"] != {"clean": digest(clean_wm_path), "ood": digest(ood_wm_path)}:
            raise ValueError("Matched pair fingerprint mismatch")
    if not args.matched_dir and task == "libero4" and cfg.get("cross_perturbation"):
        if digest(ood_wm_path) != "9f5b9eb797b3163a25411fe7693bde9180f70819a7c44dc9ab44c662e3aa54cd":
            raise ValueError("Frozen L4 slip OOD checkpoint changed")
    train_ids = check_checkpoint(cfg, ood_meta, ROOT)
    if primary_model == "ood_wm" and ood_wm is None:
        raise FileNotFoundError(f"Primary model set to ood_wm but checkpoint missing: {ood_wm_path}")
    bank = build_expert_bank(task, clean_wm, device)

    report = {
        "config": cfg,
        "evaluator_sha256": digest(__file__),
        "protocol_helpers_sha256": digest(Path(__file__).with_name("stage2b_protocol.py")),
        "analysis": "matched_fixed_epoch" if args.matched_dir else "primary",
        "ood_development_ids": train_ids,
        "clean_sha256": digest(clean_wm_path),
        "ood_sha256": digest(ood_wm_path) if ood_wm is not None else None,
        "complete": len(rows) == cfg["n"] * len(cfg["modes"]),
        "clean_wm_ckpt": str(clean_wm_path),
        "ood_wm_ckpt": str(ood_wm_path) if ood_wm is not None else None,
        "cross_perturbation_audit": {
            "cross_perturbation": bool(cfg.get("cross_perturbation", False)),
            "perturbation": cfg.get("perturbation", "slip"),
            "weights_retrained": False if cfg.get("cross_perturbation") else None,
            "threshold_recalibrated": False,
        },
        "frozen_scoring": {
            "primary": {"space": "exo", "horizon": 8, "criterion": "global_knn", "k_nn": args.k_nn, "pool": 13, "margin": 0.0, "model": primary_model},
            "secondary": {"space": "joint", "horizon": [4, 8], "criterion": "global_knn", "k_nn": args.k_nn, "pool": 13, "margin": 0.25},
        },
        "conditions": {},
    }

    for mode in cfg["modes"]:
        sub = [r for r in rows if r["mode"] == mode]
        if not sub:
            continue
        cond = evaluate_condition(sub, clean_wm, ood_wm, bank, device, k_nn=args.k_nn, primary_model=primary_model, mode_name=mode)
        report["conditions"][mode] = cond
        print_stage2_table(task, mode, cond)

    report["stage3_readiness_checklist"] = build_stage3_checklist(report["conditions"], primary_model=primary_model)
    print("\n=== STAGE 2B / STAGE 3 CHECKLIST (FULL COHORT) ===")
    print(json.dumps(report["stage3_readiness_checklist"], indent=2), flush=True)

    # Stratified evaluation (e.g. LIBERO-4 eef_impulse: 25..40 Primary, 41..49 Secondary, 25..49 Extended)
    strata_specs = parse_strata(args.strata, cfg)
    if strata_specs:
        report["strata"] = {}
        for label, s_lo, s_hi in strata_specs:
            s_conds = {}
            for mode in cfg["modes"]:
                sub = [r for r in rows if r["mode"] == mode and s_lo <= int(r["seed"]) <= s_hi]
                if not sub:
                    continue
                c = evaluate_condition(sub, clean_wm, ood_wm, bank, device, k_nn=args.k_nn, primary_model=primary_model, mode_name=mode)
                s_conds[mode] = c
                if mode != "clean":
                    print_stage2_table(task, mode, c, label=f"STRATUM {label} ({s_lo}..{s_hi})")
            s_check = build_stage3_checklist(s_conds, primary_model=primary_model)
            report["strata"][label] = {
                "seed_range": [s_lo, s_hi],
                "conditions": s_conds,
                "checklist": s_check,
            }
            print(f"\n=== STRATUM CHECKLIST [{label}: {s_lo}..{s_hi}] ===")
            print(json.dumps(s_check, indent=2), flush=True)

    select_primary_cohort(report)
    out_name = "stage2_preview_report.json" if args.partial else "stage2_eval_report.json"
    if args.audited:
        out_name = out_name.replace("stage2_", "stage2_audited_")
    elif args.matched_dir:
        out_name = out_name.replace("stage2_", "stage2_matched_")
    save_json(args.run_dir / out_name, report)
    print(f"\n[Stage2-Eval] Saved -> {args.run_dir / out_name}", flush=True)


if __name__ == "__main__":
    main()
