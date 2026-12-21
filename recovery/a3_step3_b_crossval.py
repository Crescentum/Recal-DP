"""A3 Follow-Up Step 3: Frozen B0/B1/B2 Offline Cross-Validation on A3 (K8 vs Causal K16).

Pure offline evaluation (ZERO new simulation). Bridges the A3 K8/K16 format
(`LongHorizonWorldModel` + `div12_actions[0]` causal FIFO proxy) to the frozen
Phase 2 `ProgressAwareScorer` without re-scanning parameters or introducing B3.

Guarantees:
  - Uses the EXACT SAME A3 checkpoint's K8 head (`forward_horizon(8, ...)`) and
    strictly causal K16 head (`forward_k16_from_a8(...)`, reading ONLY `a_{0:7}`).
    Never mixes an old K8 checkpoint with a new K16 checkpoint.
  - Evaluates ONLY the 4 frozen rules:
      1. B0_global_knn                 (primary baseline)
      2. B1_local_stage_0p1            (main simplified local control)
      3. B1_history_segments_time      (direct alpha=0 window control for B2)
      4. B2_history_segments_time_a0.5 (exploratory ablation, fixed alpha=0.5)
  - Computes 2x2 Horizon x Scoring tables, exact 2-way vs 12/13-way flip counts
    between B2 (alpha=0.5) and B1_history (alpha=0), local fallback rates,
    Model x Scorer interaction checks (WM gain vs Real gain), and per-episode logs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from hs_dp.models.forward_world_model import load_world_model
from recovery.a3_step2_expand import DIV_FAMILIES, DIV_NAMES, REVERSE_IDX, merge_task_records
from recovery.gate2_manifold import concordance, resolve_wm_path, save_json
from recovery.phase1_a3_horizon import complete_diagnostics, load_k16_world_model
from recovery.phase2_progress_scoring import (
    ProgressAwareScorer,
    ScoreConfig,
    build_progress_stage_expert_bank,
    compute_objective_j,
)
from recovery.proposals import build_causal_fifo_proxy
from recovery.stage2_eval import (
    compute_recovery_utilization,
    paired_comparison,
    wilson_ci95,
)

from recovery.a3_step2_expand import checked_model, verify_pair

ROOT = Path(__file__).resolve().parents[1]


def frozen_step3_configs() -> List[ScoreConfig]:
    """Exact 4 frozen B0/B1/B2 rules (no parameter sweeps, no B3)."""
    return [
        ScoreConfig(name="B0_global_knn", locality="global", alpha=0.0, beta=0.0, scale_mode="raw"),
        ScoreConfig(
            name="B1_local_stage_0p1",
            locality="stage",
            progress_type="stage",
            stage_back=0,
            stage_fwd=1,
            alpha=0.0,
            beta=0.0,
            scale_mode="raw",
        ),
        ScoreConfig(name="B1_history_segments_time", locality="segments", progress_type="time"),
        ScoreConfig(
            name="B2_history_segments_time_a0.5",
            locality="segments",
            progress_type="time",
            alpha=0.5,
            scale_mode="zscore",
        ),
    ]


@torch.no_grad()
def predict_k8_or_causal_k16_bundle(
    model,
    context: np.ndarray,
    actions: np.ndarray,
    horizon: int,
    device: torch.device,
    reference,
) -> Dict[str, np.ndarray]:
    """Predict normalized state bundle for `LongHorizonWorldModel` at K8 or strictly causal K16.

    When `horizon == 16`, calls `model.forward_k16_from_a8` using ONLY `actions[:, :8]`,
    guaranteeing zero leakage of future actions `a_{8:15}`.
    """
    if horizon not in (8, 16):
        raise ValueError(f"Unsupported horizon={horizon}; expected 8 or 16")
    exo_dim, prop_dim = model.exo_dim, model.prop_dim
    if (exo_dim, prop_dim) != (reference.exo_dim, reference.prop_dim):
        raise ValueError("LongHorizonWorldModel and reference WM dimensions differ")

    exo_mean, exo_std = reference.exo_mean.cpu().numpy(), reference.exo_std.cpu().numpy()
    prop_mean, prop_std = reference.prop_mean.cpu().numpy(), reference.prop_std.cpu().numpy()

    ctx = torch.as_tensor(context, dtype=torch.float32, device=device)[None]
    v0, p0, v, p = torch.split(ctx, [exo_dim, prop_dim] * 2, dim=1)
    # Strictly slice ONLY the first 8 action steps for BOTH K8 and causal K16!
    acts8 = torch.as_tensor(actions[:, :8], dtype=torch.float32, device=device)
    n = acts8.shape[0]
    if horizon == 8:
        mu_e, lv_e, mu_p, lv_p = model.forward_horizon(
            8, v0.expand(n, -1), v.expand(n, -1), p0.expand(n, -1), p.expand(n, -1), acts8
        )
    else:
        mu_e, lv_e, mu_p, lv_p = model.forward_k16_from_a8(
            v0.expand(n, -1), v.expand(n, -1), p0.expand(n, -1), p.expand(n, -1), acts8
        )

    d_exo_std = getattr(model, f"d_exo_std_{horizon}")
    d_prop_std = getattr(model, f"d_prop_std_{horizon}")
    origin = context[exo_dim + prop_dim :]
    pred_e = origin[:exo_dim][None, :] + mu_e.cpu().numpy() * d_exo_std.cpu().numpy()[None, :]
    pred_p = origin[exo_dim : exo_dim + prop_dim][None, :] + mu_p.cpu().numpy() * d_prop_std.cpu().numpy()[None, :]

    e_norm = ((pred_e - exo_mean) / exo_std).astype(np.float32)
    p_norm = ((pred_p - prop_mean) / prop_std).astype(np.float32)
    j_norm = np.concatenate([e_norm, p_norm], axis=-1).astype(np.float32)

    var_e = (lv_e.exp() + 1e-3) * (d_exo_std / reference.exo_std).square()
    var_p = (lv_p.exp() + 1e-3) * (d_prop_std / reference.prop_std).square()
    u_exo = var_e.mean(dim=1).sqrt().cpu().numpy().astype(np.float64)
    u_joint = torch.cat([var_e, var_p], dim=1).mean(dim=1).sqrt().cpu().numpy().astype(np.float64)

    prev_e = ((context[:exo_dim] - exo_mean) / exo_std)[None, :].astype(np.float32)
    prev_p = ((context[exo_dim : exo_dim + prop_dim] - prop_mean) / prop_std)[None, :].astype(np.float32)
    curr_e = ((origin[:exo_dim] - exo_mean) / exo_std)[None, :].astype(np.float32)
    curr_p = ((origin[exo_dim : exo_dim + prop_dim] - prop_mean) / prop_std)[None, :].astype(np.float32)

    return {
        "prev_exo": prev_e,
        "prev_joint": np.concatenate([prev_e, prev_p], axis=-1).astype(np.float32),
        "curr_exo": curr_e,
        "curr_joint": np.concatenate([curr_e, curr_p], axis=-1).astype(np.float32),
        "next_exo": e_norm,
        "next_joint": j_norm,
        "unc_exo": u_exo,
        "unc_joint": u_joint,
    }


def extract_a3_realized_bundle(reference, data: dict, k: int) -> Optional[Dict[str, np.ndarray]]:
    """Extract factual realized s_{t+k} bundle (k in {8, 16}) from A3 npz for 12-way diagnostics."""
    tgt = data[f"div12_target{k}"]
    if not np.isfinite(tgt).all():
        return None
    exo_dim, prop_dim = reference.exo_dim, reference.prop_dim
    exo_mean, exo_std = reference.exo_mean.cpu().numpy(), reference.exo_std.cpu().numpy()
    prop_mean, prop_std = reference.prop_mean.cpu().numpy(), reference.prop_std.cpu().numpy()

    context = data["context"]
    origin = context[exo_dim + prop_dim :]
    states = origin[None, :] + tgt * data[f"scale{k}"][None, :]

    e_norm = ((states[:, :exo_dim] - exo_mean) / exo_std).astype(np.float32)
    p_norm = ((states[:, exo_dim : exo_dim + prop_dim] - prop_mean) / prop_std).astype(np.float32)
    j_norm = np.concatenate([e_norm, p_norm], axis=-1).astype(np.float32)

    prev_e = ((context[:exo_dim] - exo_mean) / exo_std)[None, :].astype(np.float32)
    prev_p = ((context[exo_dim : exo_dim + prop_dim] - prop_mean) / prop_std)[None, :].astype(np.float32)
    curr_e = ((origin[:exo_dim] - exo_mean) / exo_std)[None, :].astype(np.float32)
    curr_p = ((origin[exo_dim : exo_dim + prop_dim] - prop_mean) / prop_std)[None, :].astype(np.float32)
    n = e_norm.shape[0]
    return {
        "prev_exo": prev_e,
        "prev_joint": np.concatenate([prev_e, prev_p], axis=-1).astype(np.float32),
        "curr_exo": curr_e,
        "curr_joint": np.concatenate([curr_e, curr_p], axis=-1).astype(np.float32),
        "next_exo": e_norm,
        "next_joint": j_norm,
        "unc_exo": np.zeros(n, dtype=np.float64),
        "unc_joint": np.zeros(n, dtype=np.float64),
    }


def _true_two_way_choice(res13: dict, cfg: ScoreConfig) -> Tuple[int, np.ndarray]:
    """True 2-way choice over `{prim_reverse_cmd, FIFO}` where ONLY the 2 options contribute to z-score & margin.

    Matches `phase2_eval_scoring.py`: ids = [REVERSE_IDX, 12], chose Reverse iff cost[1] - cost[0] > margin.
    """
    ids = [REVERSE_IDX, 12]
    if res13["fell_back_global"]:
        cost = np.asarray(res13["d_local"][ids], dtype=np.float64)
        margin = 0.0
    else:
        cost = compute_objective_j(
            res13["d_local"][ids],
            res13["delta_p"][ids],
            res13["uncertainty"][ids],
            cfg,
        )
        margin = cfg.fifo_margin * max(float(np.std(cost)), 1e-6)
    chosen = REVERSE_IDX if (cost[1] - cost[0] > margin) else 12
    return int(chosen), cost


def _summarize_vec(
    out: np.ndarray,
    b0_fifo: np.ndarray,
    rev_fixed: np.ndarray,
    ub2_13: np.ndarray,
    b0_rule_vec: Optional[np.ndarray],
    pair_accs: List[float],
    fams: Dict[str, int],
    n_forks: int,
    fallback_cnt: int,
) -> dict:
    n = len(out)
    ok = int(out.sum())
    ci_lo, ci_hi = wilson_ci95(ok, n)
    return {
        "successes": ok,
        "n": n,
        "success_rate": round(ok / max(1, n), 4),
        "ci95_wilson": [ci_lo, ci_hi],
        "vs_fifo": paired_comparison(out, b0_fifo),
        "vs_fixed_reverse": paired_comparison(out, rev_fixed),
        "vs_B0_global_knn": paired_comparison(out, b0_rule_vec) if b0_rule_vec is not None else None,
        "recovery_utilization": compute_recovery_utilization(float(out.mean()), float(b0_fifo.mean()), float(ub2_13.mean())) if n else None,
        "pair_acc_12": round(float(np.mean(pair_accs)), 4) if pair_accs else None,
        "n_mixed_forks": len(pair_accs),
        "local_fallback_rate": round(fallback_cnt / max(1, n_forks), 4) if n_forks > 0 else 0.0,
        "chosen_families": fams,
    }


def evaluate_a3_track_with_b_rules(
    rows: List[dict],
    scorer: ProgressAwareScorer,
    configs: Sequence[ScoreConfig],
    reference_wm,
    device: torch.device,
    k16_model=None,
    horizon: int = 8,
) -> dict:
    """Evaluate frozen B0/B1/B2 rules on one A3 track (`k16_model=None` -> factual realized 12-way only)."""
    is_real = k16_model is None
    if is_real:
        # Real-state diagnostic uses ONLY forks with complete K8+K16 trajectories (common sample)
        excluded_seeds = [int(r["seed"]) for r in rows if "y_div12" in r and not complete_diagnostics(r)]
        eval_rows = [r for r in rows if int(r["seed"]) not in set(excluded_seeds)]
    else:
        excluded_seeds = []
        eval_rows = list(rows)

    n = len(eval_rows)
    b0_fifo = np.array([int(r["baseline"]) for r in eval_rows], dtype=np.int64)
    rev_fixed = np.array(
        [int(r["y_div12"][REVERSE_IDX]) if "y_div12" in r else int(r["baseline"]) for r in eval_rows], dtype=np.int64
    )
    ub2_13 = np.array(
        [max(int(r["y_div12"].max()), int(r["baseline"])) if "y_div12" in r else int(r["baseline"]) for r in eval_rows],
        dtype=np.int64,
    )

    # Precompute bundles once per fork
    bundles: Dict[int, Dict[str, np.ndarray]] = {}
    for idx, r in enumerate(eval_rows):
        if "y_div12" not in r:
            continue
        d = r["data"]
        if is_real:
            sb = extract_a3_realized_bundle(reference_wm, d, k=horizon)
            if sb is None:
                raise ValueError(f"Missing realized target{horizon} on seed={r['seed']} after filtering")
            bundles[idx] = sb
        else:
            fifo_a8 = build_causal_fifo_proxy(d["pending"], r["queue"], d["div12_actions"][0])[None, :, :]
            a13 = np.concatenate([d["div12_actions"], fifo_a8], axis=0)
            bundles[idx] = predict_k8_or_causal_k16_bundle(
                k16_model, d["context"], a13, horizon=horizon, device=device, reference=reference_wm
            )

    n_forks = len(bundles)
    ordered_cfgs = sorted(configs, key=lambda c: c.name != "B0_global_knn")
    rules_out: Dict[str, dict] = {}
    raw_vecs: Dict[str, Dict[str, np.ndarray]] = {}
    raw_choices: Dict[str, Dict[str, Dict[int, int]]] = {}
    b0_vecs: Dict[str, np.ndarray] = {}

    for cfg in ordered_cfgs:
        modes = ("12way",) if is_real else ("12way", "13way", "2way_fifo_vs_reverse")
        outcomes = {m: b0_fifo.copy() for m in modes}
        fams = {m: {} for m in modes}
        pas = {m: [] for m in modes}
        choices_by_mode: Dict[str, Dict[int, int]] = {m: {} for m in modes}
        fallback_cnt = 0
        per_episode: List[dict] = []

        for idx, r in enumerate(eval_rows):
            if idx not in bundles:
                continue
            sb = bundles[idx]
            y12 = r["y_div12"]
            y13 = np.concatenate([y12, [int(r["baseline"])]])

            res12 = scorer.score_states(sb, cfg, pool_size=12)
            c12 = int(res12["chosen_idx"])
            outcomes["12way"][idx] = int(y12[c12])
            choices_by_mode["12way"][int(r["seed"])] = c12
            f12 = DIV_FAMILIES[c12]
            fams["12way"][f12] = fams["12way"].get(f12, 0) + 1
            pa12 = concordance(y12, res12["scores"])
            if pa12 is not None:
                pas["12way"].append(pa12)

            ep_rec = {
                "seed": int(r["seed"]),
                "queue": int(r.get("queue", 0)),
                "override_remaining": int(r.get("override_remaining", 0)),
                "curr_stage": int(res12["curr_stage"]),
                "curr_prog": round(float(res12["curr_prog"]), 4),
                "fallback_global": bool(res12["fell_back_global"]),
                "local_bank_size": int(res12["local_bank_size"]),
                "chosen_12": DIV_NAMES[c12],
                "success_12": int(y12[c12]),
                "fifo_success": int(r["baseline"]),
                "reverse_success": int(y12[REVERSE_IDX]),
            }

            if not is_real:
                res13 = scorer.score_states(sb, cfg, pool_size=13)
                c13 = int(res13["chosen_idx"])
                outcomes["13way"][idx] = int(y13[c13])
                choices_by_mode["13way"][int(r["seed"])] = c13
                f13 = "commit_fifo" if c13 == 12 else DIV_FAMILIES[c13]
                fams["13way"][f13] = fams["13way"].get(f13, 0) + 1
                pa13 = concordance(y12, res13["scores"][:12])
                if pa13 is not None:
                    pas["13way"].append(pa13)

                c2, cost2 = _true_two_way_choice(res13, cfg)
                outcomes["2way_fifo_vs_reverse"][idx] = int(y13[c2])
                choices_by_mode["2way_fifo_vs_reverse"][int(r["seed"])] = c2
                f2 = "commit_fifo" if c2 == 12 else "prim_reverse_cmd"
                fams["2way_fifo_vs_reverse"][f2] = fams["2way_fifo_vs_reverse"].get(f2, 0) + 1

                fallback_cnt += int(res13["fell_back_global"])
                ep_rec.update({
                    "fallback_global": bool(res13["fell_back_global"]),
                    "chosen_13": "commit_fifo" if c13 == 12 else DIV_NAMES[c13],
                    "success_13": int(y13[c13]),
                    "chosen_2way": "commit_fifo" if c2 == 12 else "prim_reverse_cmd",
                    "success_2way": int(y13[c2]),
                    "cost2_rev_vs_fifo": [round(float(cost2[0]), 5), round(float(cost2[1]), 5)],
                })
            else:
                fallback_cnt += int(res12["fell_back_global"])

            per_episode.append(ep_rec)

        if cfg.name == "B0_global_knn":
            b0_vecs = {m: outcomes[m].copy() for m in modes}

        rules_out[cfg.name] = {
            "config": asdict(cfg),
            "metrics": {
                m: _summarize_vec(
                    outcomes[m], b0_fifo, rev_fixed, ub2_13,
                    None if cfg.name == "B0_global_knn" else b0_vecs[m],
                    pas[m], fams[m], n_forks, fallback_cnt,
                )
                for m in modes
            },
            "per_episode": per_episode,
        }
        raw_vecs[cfg.name] = outcomes
        raw_choices[cfg.name] = choices_by_mode

    # Explicit 2-way z-score invariance & flip audit: B2 (alpha=0.5) vs B1_history (alpha=0)
    flip_audit = {}
    if "B1_history_segments_time" in raw_choices and "B2_history_segments_time_a0.5" in raw_choices:
        for m in raw_choices["B1_history_segments_time"]:
            c_b1 = raw_choices["B1_history_segments_time"][m]
            c_b2 = raw_choices["B2_history_segments_time_a0.5"][m]
            flipped_seeds = [s for s in sorted(c_b1.keys()) if c_b1[s] != c_b2[s]]
            v_b1 = raw_vecs["B1_history_segments_time"][m]
            v_b2 = raw_vecs["B2_history_segments_time_a0.5"][m]
            flip_audit[m] = {
                "n_forks": len(c_b1),
                "n_flips": len(flipped_seeds),
                "flipped_seeds": flipped_seeds,
                "delta_success_b2_minus_b1_hist": int(v_b2.sum() - v_b1.sum()),
            }

    return {
        "episode_seeds": [int(x["seed"]) for x in eval_rows],
        "horizon": int(horizon),
        "is_real": is_real,
        "n_episodes": n,
        "n_forks": n_forks,
        "excluded_incomplete_k16": excluded_seeds,
        "baselines": {
            "FIFO": int(b0_fifo.sum()),
            "Fixed_Reverse": int(rev_fixed.sum()),
            "UB2_13way": int(ub2_13.sum()),
        },
        "rules": rules_out,
        "b2_vs_b1_hist_flip_audit": flip_audit,
        "_raw_vecs": raw_vecs,
    }


def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def build_2x2_and_interaction_tables(task_tracks: Dict[str, Dict[str, dict]]) -> Tuple[dict, List[str]]:
    """Build pooled 2x2 Horizon x Scoring summary and Model x Scorer interaction table."""
    tasks = sorted(task_tracks.keys())
    rule_names = [c.name for c in frozen_step3_configs()]
    pooled_2x2: Dict[str, Dict[str, dict]] = {}
    md = ["# Step 3: A3 × B 冻结规则离线交叉验证汇总", ""]

    for family in ("ood_final", "clean_final", "real"):
        pooled_2x2[family] = {}
        md.append(f"## Track: `{family}`")
        if family == "real":
            md.append("| Rule | K8 (12-way) | K16 (12-way) | K16−K8 | B1/B2−B0 @K8 | B1/B2−B0 @K16 |")
            md.append("|---|---:|---:|---:|---:|---:|")
            mode_key = "12way"
        else:
            md.append("| Rule | K8 (13w / 2w) | Causal K16 (13w / 2w) | K16−K8 (13w / 2w) | B2 vs B1_hist flips (2w/13w) |")
            md.append("|---|---:|---:|---:|---:|")
            mode_key = "13way"

        b0_k8 = sum(task_tracks[t][f"{family}_k8"]["rules"]["B0_global_knn"]["metrics"][mode_key]["successes"] for t in tasks)
        b0_k16 = sum(task_tracks[t][f"{family}_k16"]["rules"]["B0_global_knn"]["metrics"][mode_key]["successes"] for t in tasks)
        tot_n = sum(task_tracks[t][f"{family}_k8"]["n_episodes"] for t in tasks)

        for rn in rule_names:
            k8_13 = sum(task_tracks[t][f"{family}_k8"]["rules"][rn]["metrics"][mode_key]["successes"] for t in tasks)
            k16_13 = sum(task_tracks[t][f"{family}_k16"]["rules"][rn]["metrics"][mode_key]["successes"] for t in tasks)
            entry = {
                "n": tot_n,
                f"k8_{mode_key}": k8_13,
                f"k16_{mode_key}": k16_13,
                f"delta_horizon_{mode_key}": k16_13 - k8_13,
                f"delta_vs_b0_k8_{mode_key}": k8_13 - b0_k8,
                f"delta_vs_b0_k16_{mode_key}": k16_13 - b0_k16,
            }
            if family == "real":
                md.append(f"| {rn} | {k8_13}/{tot_n} | {k16_13}/{tot_n} | {k16_13 - k8_13:+d} | {k8_13 - b0_k8:+d} | {k16_13 - b0_k16:+d} |")
            else:
                k8_2 = sum(task_tracks[t][f"{family}_k8"]["rules"][rn]["metrics"]["2way_fifo_vs_reverse"]["successes"] for t in tasks)
                k16_2 = sum(task_tracks[t][f"{family}_k16"]["rules"][rn]["metrics"]["2way_fifo_vs_reverse"]["successes"] for t in tasks)
                entry.update({
                    "k8_2way": k8_2,
                    "k16_2way": k16_2,
                    "delta_horizon_2way": k16_2 - k8_2,
                })
                flip_str = "—"
                if rn == "B2_history_segments_time_a0.5":
                    f2_k8 = sum(task_tracks[t][f"{family}_k8"]["b2_vs_b1_hist_flip_audit"]["2way_fifo_vs_reverse"]["n_flips"] for t in tasks)
                    f13_k8 = sum(task_tracks[t][f"{family}_k8"]["b2_vs_b1_hist_flip_audit"]["13way"]["n_flips"] for t in tasks)
                    f2_k16 = sum(task_tracks[t][f"{family}_k16"]["b2_vs_b1_hist_flip_audit"]["2way_fifo_vs_reverse"]["n_flips"] for t in tasks)
                    f13_k16 = sum(task_tracks[t][f"{family}_k16"]["b2_vs_b1_hist_flip_audit"]["13way"]["n_flips"] for t in tasks)
                    flip_str = f"K8:{f2_k8}/{f13_k8}, K16:{f2_k16}/{f13_k16}"
                md.append(
                    f"| {rn} | {k8_13}/{tot_n} / {k8_2}/{tot_n} | {k16_13}/{tot_n} / {k16_2}/{tot_n} | "
                    f"{k16_13 - k8_13:+d} / {k16_2 - k8_2:+d} | {flip_str} |"
                )
            pooled_2x2[family][rn] = entry
        md.append("")

    # Model x Scorer interaction audit (12-way OOD WM gain vs Real gain)
    interaction = {}
    md.append("## Model × Scorer Interaction Audit (12-way, OOD Final vs Real)")
    md.append("| Horizon | Rule | OOD WM Δ vs B0 | Real Δ vs B0 | Interaction-Only Flag |")
    md.append("|---|---|---:|---:|:---:|")
    for h in ("k8", "k16"):
        interaction[h] = {}
        def paired_ood(rule):
            total = 0
            for task in tasks:
                pred = task_tracks[task][f"ood_final_{h}"]
                real = task_tracks[task][f"real_{h}"]
                by_seed = dict(zip(pred["episode_seeds"], pred["_raw_vecs"][rule]["12way"]))
                total += sum(int(by_seed[s]) for s in real["episode_seeds"])
            return total
        ood_b0 = paired_ood("B0_global_knn")
        real_b0 = sum(task_tracks[t][f"real_{h}"]["rules"]["B0_global_knn"]["metrics"]["12way"]["successes"] for t in tasks)
        for rn in rule_names[1:]:
            ood_v = paired_ood(rn)
            real_v = sum(task_tracks[t][f"real_{h}"]["rules"][rn]["metrics"]["12way"]["successes"] for t in tasks)
            d_ood = ood_v - ood_b0
            d_real = real_v - real_b0
            flag = bool(d_ood > 0 and d_real <= 0)
            interaction[h][rn] = {
                "n_paired": sum(task_tracks[t][f"real_{h}"]["n_episodes"] for t in tasks),
                "ood_delta_12way_vs_b0": d_ood,
                "real_delta_12way_vs_b0": d_real,
                "model_scorer_interaction_only": flag,
            }
            md.append(f"| {h.upper()} | {rn} | {d_ood:+d} | {d_real:+d} | {'YES' if flag else 'NO'} |")
    md.append("")

    return {"pooled_2x2": pooled_2x2, "model_scorer_interaction": interaction}, md


def run_step3(args) -> None:
    device = torch.device(args.device)
    torch.set_num_threads(1)
    configs = frozen_step3_configs()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    task_tracks: Dict[str, Dict[str, dict]] = {}
    clean_tracks: Dict[str, Dict[str, dict]] = {}

    for raw in args.task_spec:
        # Format: task=slip_dir1,slip_dir2|clean_dir1|ckpt_root
        tname, rest = raw.split("=", 1)
        parts = rest.split("|")
        slip_dirs = [Path(x) for x in parts[0].split(",") if x]
        clean_dirs = [Path(x) for x in parts[1].split(",") if x] if len(parts) > 1 and parts[1] else slip_dirs
        ckpt_root = Path(parts[2])

        det_wm, _ = load_world_model(str(resolve_wm_path(tname, None)), device)
        bank = build_progress_stage_expert_bank(tname, det_wm, device)
        scorer = ProgressAwareScorer(bank, device)

        if tname in task_tracks:
            raise ValueError(f"Duplicate task {tname}")
        ood_final = checked_model(ckpt_root / "ood_s42/final.pt", device, tname)
        clean_final = checked_model(ckpt_root / "clean_s42/final.pt", device, tname)

        slip_rows, _ = merge_task_records(tname, slip_dirs, "slip", args.start, args.n, allow_partial=args.allow_partial)

        tracks = {
            "real_k8": evaluate_a3_track_with_b_rules(slip_rows, scorer, configs, det_wm, device, k16_model=None, horizon=8),
            "real_k16": evaluate_a3_track_with_b_rules(slip_rows, scorer, configs, det_wm, device, k16_model=None, horizon=16),
            "ood_final_k8": evaluate_a3_track_with_b_rules(slip_rows, scorer, configs, det_wm, device, k16_model=ood_final, horizon=8),
            "ood_final_k16": evaluate_a3_track_with_b_rules(slip_rows, scorer, configs, det_wm, device, k16_model=ood_final, horizon=16),
            "clean_final_k8": evaluate_a3_track_with_b_rules(slip_rows, scorer, configs, det_wm, device, k16_model=clean_final, horizon=8),
            "clean_final_k16": evaluate_a3_track_with_b_rules(slip_rows, scorer, configs, det_wm, device, k16_model=clean_final, horizon=16),
        }

        if args.include_best:
            for mtag, rel in (("ood_best", "ood_s42/best.pt"), ("clean_best", "clean_s42/best.pt")):
                p = ckpt_root / rel
                m_best = checked_model(p, device, tname)
                tracks[f"{mtag}_k8"] = evaluate_a3_track_with_b_rules(slip_rows, scorer, configs, det_wm, device, k16_model=m_best, horizon=8)
                tracks[f"{mtag}_k16"] = evaluate_a3_track_with_b_rules(slip_rows, scorer, configs, det_wm, device, k16_model=m_best, horizon=16)

        task_tracks[tname] = tracks

        # Missing seeds only permitted with --allow_partial. Always validate existing records.
        clean_rows, _ = merge_task_records(tname, clean_dirs, "clean", args.start, args.n, allow_partial=args.allow_partial)
        verify_pair(slip_rows, clean_rows)
        if clean_rows:
            clean_tracks[tname] = {
                "ood_final_k8": evaluate_a3_track_with_b_rules(clean_rows, scorer, configs, det_wm, device, k16_model=ood_final, horizon=8),
                "ood_final_k16": evaluate_a3_track_with_b_rules(clean_rows, scorer, configs, det_wm, device, k16_model=ood_final, horizon=16),
                "clean_final_k8": evaluate_a3_track_with_b_rules(clean_rows, scorer, configs, det_wm, device, k16_model=clean_final, horizon=8),
                "clean_final_k16": evaluate_a3_track_with_b_rules(clean_rows, scorer, configs, det_wm, device, k16_model=clean_final, horizon=16),
            }

    summary, md_lines = build_2x2_and_interaction_tables(task_tracks)
    report = {
        "protocol": "a3_step3_b_crossval_v1",
        "seed_range": [args.start, args.start + args.n - 1],
        "frozen_rules": [c.name for c in configs],
        "summary": summary,
        "tasks_slip": strip_private(task_tracks),
        "tasks_clean": strip_private(clean_tracks),
    }

    json_path = out_dir / "a3_step3_b_crossval.json"
    md_path = out_dir / "a3_step3_b_crossval.md"
    save_json(json_path, report)
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[A3-Step3] Saved -> {json_path} and {md_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="A3 Follow-Up Step 3: Frozen B0/B1/B2 Offline Cross-Validation on A3")
    p.add_argument("--task_spec", nargs="+", required=True, help="task=slip_dir1,slip_dir2|clean_dir1|ckpt_root")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--start", type=int, default=25)
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--include_best", action="store_true", help="Also evaluate best.pt sensitivity tracks")
    p.add_argument("--allow_partial", action="store_true")
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run_step3(args)


if __name__ == "__main__":
    main()
