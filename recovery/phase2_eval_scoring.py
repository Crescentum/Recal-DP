"""Phase 2 Evaluation Driver: Progress-Aware Scoring (B0 / B1 / B2 / B3).

Pure offline evaluation (ZERO new simulation) on frozen shared-ForkState datasets
(Stage 2 and Stage 2B). Evaluates the exact objective:

    J(a) = d_local(s_hat_{t+k}) - alpha * Delta_P(s_hat_{t+k}) + beta * U(s_hat_{t+k})

across two complementary tracks:
  - Track 1 (`real_8`): Factual realized K8 features (isolates scoring objective
                        quality without world model prediction error).
  - Track 2 (`WM`)    : Online deployable predicted K8 features + predictive
                        uncertainty U from `clean`, `ood`, `matched_clean`,
                        `matched_ood`, or any `--extra_wm`.

Evaluates 12-way, 13-way (with causal FIFO proxy), Fixed `prim_reverse_cmd`, and
2-way (`FIFO vs prim_reverse_cmd`), under BOTH perturbed and clean conditions,
plus pooled cross-task summaries against Contribution 3 criteria.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from hs_dp.models.forward_world_model import load_world_model
from recovery.gate2_manifold import concordance, save_json
from recovery.phase1_a1_action_sensitivity import DEFAULT_RUNS, resolve_models_for_task
from recovery.phase2_progress_scoring import (
    ProgressAwareScorer,
    ScoreConfig,
    build_progress_stage_expert_bank,
    default_phase2_configs,
    compute_objective_j,
    extract_realized_states,
    predict_states_and_uncertainty,
)
from recovery.proposals import DIVERSE_SPECS, build_causal_fifo_proxy
from recovery.stage2_eval import (
    compute_recovery_utilization,
    load_stage2_records,
    paired_comparison,
    wilson_ci95,
)

ROOT = Path(__file__).resolve().parents[1]
REVERSE_IDX = next(i for i, (nm, _) in enumerate(DIVERSE_SPECS) if nm == "prim_reverse_cmd")
DIV_FAMILIES = [fm for _, fm in DIVERSE_SPECS]


def _summarize_rule_outcomes(
    out_vec: np.ndarray,
    b0_vanilla: np.ndarray,
    rev_fixed: np.ndarray,
    ub2_13: np.ndarray,
    b0_global_vec: Optional[np.ndarray],
    pair_accs: List[float],
    chosen_fams: Dict[str, int],
    n_forks: int,
    fallback_cnt: int,
) -> dict:
    n = len(out_vec)
    ok = int(out_vec.sum())
    vs_van = paired_comparison(out_vec, b0_vanilla)
    vs_rev = paired_comparison(out_vec, rev_fixed)
    vs_b0g = paired_comparison(out_vec, b0_global_vec) if b0_global_vec is not None else None
    eta = compute_recovery_utilization(float(out_vec.mean()), float(b0_vanilla.mean()), float(ub2_13.mean()))
    ci_lo, ci_hi = wilson_ci95(ok, n)
    return {
        "successes": ok,
        "n": n,
        "success_rate": round(ok / max(1, n), 4),
        "ci95_wilson": [ci_lo, ci_hi],
        "vs_vanilla": vs_van,
        "harm_losses_vs_vanilla": int(vs_van["wins_losses"][1]),
        "vs_fixed_reverse": vs_rev,
        "vs_B0_global_knn": vs_b0g,
        "_pair_sum": float(sum(pair_accs)),
        "n_mixed_forks": len(pair_accs),
        "pair_acc_12": round(float(np.mean(pair_accs)), 4) if pair_accs else None,
        "recovery_utilization": eta,
        "chosen_families": chosen_fams,
        "local_fallback_rate": round(fallback_cnt / max(1, n_forks), 4) if n_forks > 0 else 0.0,
    }


def evaluate_scoring_track(
    rows: List[dict],
    scorer: ProgressAwareScorer,
    configs: Sequence[ScoreConfig],
    clean_wm,
    device: torch.device,
    wm_model=None,
    k: int = 8,
    allow_13way: bool = True,
) -> dict:
    """Evaluate all B0–B3 `ScoreConfig` rules on one condition (`wm_model=None` -> factual real K8 track)."""
    if not rows or len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("A scoring condition needs unique, nonempty seed records")
    if len({cfg.name for cfg in configs}) != len(configs):
        raise ValueError("Duplicate scoring rule")
    configs = sorted(configs, key=lambda cfg: cfg.name != "B0_global_knn")
    missing = []
    if wm_model is None:
        missing = [r["seed"] for r in rows if "y_div12" in r and
                   not np.isfinite(r["data"][f"div12_target{k}"]).all()]
        rows = [r for r in rows if r["seed"] not in missing]
        if not rows:
            raise ValueError("No complete realized observations")
    n = len(rows)
    b0 = np.array([r["baseline"] for r in rows], dtype=np.int64)
    rev_fixed = np.array(
        [int(r["y_div12"][REVERSE_IDX]) if "y_div12" in r else r["baseline"] for r in rows], dtype=np.int64
    )
    ub2_13 = np.array(
        [max(int(r["y_div12"].max()), r["baseline"]) if "y_div12" in r else r["baseline"] for r in rows], dtype=np.int64
    )
    ub2_12 = np.array(
        [int(r["y_div12"].max()) if "y_div12" in r else r["baseline"] for r in rows], dtype=np.int64
    )

    forks = [r for r in rows if "y_div12" in r and "data" in r]
    # Precompute state bundles once per fork for speed
    bundles: Dict[int, Optional[Dict[str, np.ndarray]]] = {}
    for idx, r in enumerate(rows):
        if ("y_div12" in r) != ("data" in r):
            raise ValueError("Incomplete fork record")
        if "y_div12" not in r:
            continue
        d = r["data"]
        if wm_model is None:
            bundles[idx] = extract_realized_states(clean_wm, d, k=k, pool_key="div12")
        else:
            fifo_proxy = build_causal_fifo_proxy(d["pending"], r["queue"], d["dp12_actions"][0])[None, :, :]
            acts_13 = np.concatenate([d["div12_actions"], fifo_proxy], axis=0)
            bundles[idx] = predict_states_and_uncertainty(wm_model, d["context"], acts_13, k=k, device=device, reference=clean_wm)

    rule_results: Dict[str, dict] = {}
    global_refs = {}
    raw_outcomes = {}
    has_fifo = allow_13way and wm_model is not None
    skipped = {}
    for cfg in configs:
        if wm_model is None and cfg.beta != 0:
            skipped[cfg.name] = "Realized features have no WM uncertainty"
            continue
        fifo_only = cfg.uncertainty_mode == "excess_over_fifo" or cfg.fifo_margin != 0
        if fifo_only and not has_fifo:
            skipped[cfg.name] = "Requires a causal FIFO slot"
            continue
        modes = ([] if fifo_only else ["12way"]) + (["13way", "2way_fifo_vs_reverse"] if has_fifo else [])
        outcomes = {m: b0.copy() for m in modes}
        fams = {m: {} for m in modes}
        mixed = {m: [] for m in modes}
        stage_hist = {}
        decisions = []
        fallback = 0
        for idx, sb in bundles.items():
            if sb is None:
                raise ValueError("Unexpected absent scoring features")
            r = rows[idx]
            y = np.append(r["y_div12"], r["baseline"])
            choices = {}
            if "12way" in modes:
                res = scorer.score_states(sb, cfg, pool_size=12)
                choices["12way"] = res["chosen_idx"]
                pa = concordance(y[:12], res["scores"])
                if pa is not None:
                    mixed["12way"].append(pa)
            if has_fifo:
                res = scorer.score_states(sb, cfg, pool_size=13)
                choices["13way"] = res["chosen_idx"]
                pa = concordance(y[:12], res["scores"][:12])
                if pa is not None:
                    mixed["13way"].append(pa)
                # Only the two available options contribute to score normalization and margin.
                ids = [REVERSE_IDX, 12]
                if res["fell_back_global"]:
                    cost, margin = res["d_local"][ids], 0.
                else:
                    cost = compute_objective_j(res["d_local"][ids], res["delta_p"][ids],
                                               res["uncertainty"][ids], cfg)
                    margin = cfg.fifo_margin * max(float(np.std(cost)), 1e-6)
                choices["2way_fifo_vs_reverse"] = REVERSE_IDX if cost[1] - cost[0] > margin else 12
            for mode, choice in choices.items():
                outcomes[mode][idx] = y[choice]
                family = "commit_fifo" if choice == 12 else DIV_FAMILIES[choice]
                fams[mode][family] = fams[mode].get(family, 0) + 1
            fallback += int(res["fell_back_global"])
            key = f"stage_{res['curr_stage']}"
            stage_hist[key] = stage_hist.get(key, 0) + 1
            decisions.append({"seed": int(r["seed"]), "queue": int(r.get("queue", 0)),
                              "progress": res["curr_prog"], "stage": res["curr_stage"],
                              "anchors": res["anchors"], "fallback": res["fell_back_global"],
                              "choice": choices, "success": {m: int(y[i]) for m,i in choices.items()},
                              "fifo_success": int(r["baseline"]), "oracle12": int(y[:12].max())})
        if cfg.name == "B0_global_knn":
            global_refs.update(outcomes)
        entry = {"config": asdict(cfg), "decisions": decisions, "inferred_fork_stage_counts": stage_hist}
        for mode, vector in outcomes.items():
            metrics = _summarize_rule_outcomes(vector, b0, rev_fixed, ub2_13, global_refs.get(mode),
                                               mixed[mode], fams[mode], len(forks), fallback)
            metrics["queue_strata"] = {}
            for group, empty in (("empty", True), ("pending", False)):
                ids = [i for i in bundles if (rows[i].get("queue", 0) == 0) == empty]
                metrics["queue_strata"][group] = {"n": len(ids), "successes": int(vector[ids].sum()),
                        "vs_vanilla": paired_comparison(vector[ids], b0[ids]) if ids else None}
            entry[mode] = metrics
        raw_outcomes[cfg.name] = outcomes
        rule_results[cfg.name] = entry

    return {
        "n_input": n + len(missing),
        "excluded_incomplete_seeds": missing,
        "skipped_rules": skipped,
        "n_episodes": n,
        "n_forks": len(forks),
        "baselines": {
            "B0_Vanilla_FIFO": {"successes": int(b0.sum()), "n": n, "success_rate": round(float(b0.mean()), 4)},
            "Fixed_Reverse": {
                "successes": int(rev_fixed.sum()),
                "n": n,
                "success_rate": round(float(rev_fixed.mean()), 4),
                "vs_vanilla": paired_comparison(rev_fixed, b0),
            },
            "UB2_Diverse12_Oracle_12way": {"successes": int(ub2_12.sum()), "n": n, "success_rate": round(float(ub2_12.mean()), 4)},
            "UB2_Diverse12_Oracle_13way": {"successes": int(ub2_13.sum()), "n": n, "success_rate": round(float(ub2_13.mean()), 4)},
        },
        "rules": rule_results,
        "_raw_outcomes": raw_outcomes,
        "_raw_refs": {"b0": b0, "rev": rev_fixed, "ub2_13": ub2_13},
    }


def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def pool_track_reports(
    track_by_ds: Dict[str, dict],
    clean_by_ds: Optional[Dict[str, dict]],
    dataset_keys: Sequence[str],
    pool_mode: str = "13way",
) -> dict:
    """Pool raw binary vectors across datasets and evaluate Contribution 3 pass/fail criteria."""
    keys = [k for k in dataset_keys if k in track_by_ds]
    if not keys or len(keys) != len(dataset_keys):
        return {}
    b0 = np.concatenate([track_by_ds[k]["_raw_refs"]["b0"] for k in keys])
    rev = np.concatenate([track_by_ds[k]["_raw_refs"]["rev"] for k in keys])
    ub2 = np.concatenate([track_by_ds[k]["_raw_refs"]["ub2_13"] for k in keys])
    rule_names = list(track_by_ds[keys[0]]["_raw_outcomes"].keys())

    b0_g_vec = np.concatenate([track_by_ds[k]["_raw_outcomes"]["B0_global_knn"][pool_mode] for k in keys])
    b0_g_harm = int(paired_comparison(b0_g_vec, b0)["wins_losses"][1])

    pooled_rules = {}
    for rn in rule_names:
        if not all(pool_mode in track_by_ds[key]["_raw_outcomes"].get(rn, {}) for key in keys):
            continue
        v = np.concatenate([track_by_ds[k]["_raw_outcomes"][rn][pool_mode] for k in keys])
        vs_van = paired_comparison(v, b0)
        vs_rev = paired_comparison(v, rev)
        vs_g = paired_comparison(v, b0_g_vec)
        eta = compute_recovery_utilization(float(v.mean()), float(b0.mean()), float(ub2.mean()))
        harm = int(vs_van["wins_losses"][1])

        clean_delta = None
        if clean_by_ds is not None and all(k in clean_by_ds for k in keys):
            cb0 = np.concatenate([clean_by_ds[k]["_raw_refs"]["b0"] for k in keys])
            cv = np.concatenate([clean_by_ds[k]["_raw_outcomes"][rn][pool_mode] for k in keys])
            clean_delta = paired_comparison(cv, cb0)["delta_pp"]

        metrics = [track_by_ds[key]["rules"][rn][pool_mode] for key in keys]
        n_mixed = sum(m["n_mixed_forks"] for m in metrics)
        pair_sum = sum(m["_pair_sum"] for m in metrics)
        gains = [m["vs_B0_global_knn"]["delta_pp"] for m in metrics]
        reverse_gains = [m["vs_fixed_reverse"]["delta_pp"] for m in metrics]
        pooled_rules[rn] = {
            "successes": int(v.sum()),
            "n": len(v),
            "success_rate": round(float(v.mean()), 4),
            "vs_vanilla": vs_van,
            "vs_fixed_reverse": vs_rev,
            "vs_B0_global_knn": vs_g,
            "harm_losses_vs_vanilla": harm,
            "mean_pair_acc_12": round(pair_sum / n_mixed, 4) if n_mixed else None,
            "n_mixed_forks": n_mixed,
            "macro_vs_reverse_pp": round(float(np.mean(reverse_gains)),4),
            "no_task_drop_vs_reverse": bool(min(reverse_gains) >= 0),
            "b_gate_plus2_no_task_drop": bool(int(v.sum()-b0_g_vec.sum()) >= 2 and min(gains) >= 0)
                if tuple(keys) == ("L2", "L3") and pool_mode == "12way" else None,
            "recovery_utilization": eta,
            "clean_delta_pp": clean_delta,
            "c3_criteria_check": {
                "vs_vanilla_ge_10pp": bool(vs_van["delta_pp"] >= 10.0),
                "vs_fixed_reverse_ge_5pp": bool(vs_rev["delta_pp"] >= 5.0),
                "recovery_utilization_ge_50pct": (bool(eta >= 0.50) if eta is not None else None),
                "fewer_harm_losses_than_B0_global": bool(harm < b0_g_harm),
                "clean_drop_le_2pp": (bool(clean_delta >= -2.0) if clean_delta is not None else None),
            },
        }
    return {
        "datasets": list(keys),
        "interpretation": "Development only. Multiple L4 perturbations reuse initial states.",
        "pool_mode": pool_mode,
        "n_total": len(b0),
        "B0_Vanilla_FIFO": int(b0.sum()),
        "Fixed_Reverse": int(rev.sum()),
        "UB2_Oracle_13way": int(ub2.sum()),
        "B0_global_harm_losses": b0_g_harm,
        "rules": pooled_rules,
    }


def print_phase2_table(title: str, res: dict, pool_mode: str = "13way") -> None:
    bs = res["baselines"]
    print(
        f"\n================ Phase 2 | {title} [{pool_mode}] "
        f"(n={res['n_episodes']}, forks={res['n_forks']}, "
        f"Vanilla={bs['B0_Vanilla_FIFO']['successes']}, Rev={bs['Fixed_Reverse']['successes']}, "
        f"UB2={bs['UB2_Diverse12_Oracle_13way']['successes']}) ================",
        flush=True,
    )
    for rname, rdata in res["rules"].items():
        if pool_mode not in rdata:
            continue
        m = rdata[pool_mode]
        vv = m["vs_vanilla"]
        vr = m["vs_fixed_reverse"]
        pa = f"{m['pair_acc_12']:.3f}" if m["pair_acc_12"] is not None else "  -  "
        eta = f"{100*m['recovery_utilization']:5.1f}%" if m["recovery_utilization"] is not None else "   -  "
        print(
            f"  {rname:32s} | {m['successes']:2d}/{m['n']:<2d} ({100*m['success_rate']:5.1f}%) "
            f"| vsVan:{vv['delta_pp']:+6.2f}pp (+{vv['wins_losses'][0]}/-{vv['wins_losses'][1]} p={vv['mcnemar_p']:.3f}) "
            f"| vsRev:{vr['delta_pp']:+6.2f}pp | pa12={pa} | eta={eta}",
            flush=True,
        )


def verify_b0_parity(run_dir: Path, mode: str, model_name: str, eval_res: dict, seed_range: Optional[tuple] = None) -> Optional[str]:
    """Assert that B0_global_knn reproduces Stage 2/2B stage2_eval_report.json when evaluating clean/ood."""
    rep_path = run_dir / "stage2_eval_report.json"
    if model_name not in ("clean", "ood"):
        return "not_applicable"
    if not rep_path.exists():
        return "missing_reference"
    src = json.loads(rep_path.read_text())
    if seed_range is not None:
        if "strata" not in src:
            return "missing_stratum"
        skey = f"primary_{seed_range[0]}_{seed_range[1]}"
        if skey in src["strata"] and mode in src["strata"][skey]["conditions"]:
            tab = src["strata"][skey]["conditions"][mode]["primary_rule_exo_k8_table"]
        else:
            return
    elif mode in src.get("conditions", {}):
        tab = src["conditions"][mode]["primary_rule_exo_k8_table"]
    else:
        return

    suffix = "Div12_FIFO_CleanWM_13way" if model_name == "clean" else "Div12_FIFO_OODWM_13way"
    matches = [r for r in tab if r["method"].endswith(suffix)]
    if not matches:
        return
    ref = matches[0]
    got = eval_res["rules"]["B0_global_knn"]["13way"]
    if (ref["n"], ref["successes"], ref["wins_losses_vs_B0"]) != (got["n"], got["successes"], got["vs_vanilla"]["wins_losses"]):
        raise ValueError(
            f"B0_global_knn parity mismatch on {run_dir.name}/{mode}/{model_name}: "
            f"got ({got['successes']}, {got['vs_vanilla']['wins_losses']}) vs ref ({ref['successes']}, {ref['wins_losses_vs_B0']})"
        )


    return "verified"


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2 Offline Evaluation: Progress-Aware Scoring (B0-B3)")
    p.add_argument("--out", type=Path, default=ROOT / "results/phase2_scoring/phase2_b0_b3_report.json")
    p.add_argument("--datasets", nargs="+", default=list(DEFAULT_RUNS.keys()), help="Keys in DEFAULT_RUNS or label=relpath")
    p.add_argument("--matched_root", type=Path, default=ROOT / "checkpoints/stage2b_matched_1123329")
    p.add_argument("--extra_wm", nargs="*", default=[], help="Extra WMs as [task:]name=ckpt_path")
    p.add_argument("--real_only", action="store_true", help="Run ONLY Track 1 factual real_8 objective verification")
    p.add_argument("--space", choices=("exo", "joint"), default="exo")
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.set_num_threads(1)

    configs = [ScoreConfig(**{**asdict(c), "space": args.space}) for c in default_phase2_configs()]
    report: Dict[str, object] = {
        "protocol": "phase2_progress_aware_scoring_v2",
        "objective_formula": "J(a) = d_local(s_hat_{t+k}) - alpha * Delta_P(s_hat_{t+k}) + beta * U(s_hat_{t+k})",
        "space": args.space,
        "configs": [asdict(c) for c in configs],
        "datasets": {},
        "pooled": {},
    }

    bank_cache: Dict[str, Dict[str, torch.Tensor]] = {}
    real_pert_by_ds: Dict[str, dict] = {}
    wm_pert_by_model: Dict[str, Dict[str, dict]] = {}
    wm_clean_by_model: Dict[str, Dict[str, dict]] = {}

    for spec in args.datasets:
        if "=" in spec:
            label, rel = spec.split("=", 1)
            run_dir = Path(rel) if Path(rel).is_absolute() else ROOT / rel
        else:
            label = spec
            run_dir = ROOT / "results" / DEFAULT_RUNS[spec]

        if label in report["datasets"]:
            raise ValueError(f"Duplicate dataset label {label}")
        cfg, rows = load_stage2_records(run_dir)
        task = cfg["task"]
        pert_mode = next((m for m in cfg["modes"] if m != "clean"), cfg["modes"][0])

        # Use the registered L4 impulse primary cohort, including for custom dataset labels.
        seed_range = (25, 40) if task == "libero4" and pert_mode == "eef_impulse" else None
        if seed_range is not None:
            eval_rows = [r for r in rows if seed_range[0] <= int(r["seed"]) <= seed_range[1]]
        else:
            eval_rows = rows

        pert_rows = [r for r in eval_rows if r["mode"] == pert_mode]
        clean_rows = [r for r in eval_rows if r["mode"] == "clean"]

        model_paths = resolve_models_for_task(task, args.matched_root, args.extra_wm)
        clean_wm, _ = load_world_model(str(model_paths["clean"]), device)

        if task not in bank_cache:
            bank_cache[task] = build_progress_stage_expert_bank(task, clean_wm, device)
        scorer = ProgressAwareScorer(bank_cache[task], device)

        ds_entry: Dict[str, object] = {
            "task": task,
            "run_dir": str(run_dir),
            "perturbed_mode": pert_mode,
            "seed_range": list(seed_range) if seed_range else [cfg["start"], cfg["start"] + cfg["n"] - 1],
            "model_paths": {key: str(path) for key, path in model_paths.items()},
            "tracks": {},
        }

        # Track 1: Factual Real K8 Features (no WM error confound!)
        r_real = evaluate_scoring_track(pert_rows, scorer, configs, clean_wm, device, wm_model=None, k=8, allow_13way=False)
        real_pert_by_ds[label] = r_real
        ds_entry["tracks"]["real_8"] = {pert_mode: strip_private(r_real)}
        print_phase2_table(f"{label} | real_8 ({pert_mode})", r_real, pool_mode="12way")

        # Track 2: Deployable WM Tracks (clean, ood, matched_clean, matched_ood, extra_wm)
        if not args.real_only:
            for mname, mpath in model_paths.items():
                wm = clean_wm if mname == "clean" else load_world_model(str(mpath), device)[0]
                rp = evaluate_scoring_track(pert_rows, scorer, configs, clean_wm, device, wm_model=wm, k=8, allow_13way=True)
                rp["b0_parity"] = ((verify_b0_parity(run_dir, pert_mode, mname, rp, seed_range=seed_range)
                                    or "missing_reference") if args.space == "exo" else "not_applicable_joint")
                wm_pert_by_model.setdefault(mname, {})[label] = rp
                m_entry = {pert_mode: strip_private(rp)}
                print_phase2_table(f"{label} | {mname} ({pert_mode})", rp, pool_mode="13way")

                if clean_rows:
                    rc = evaluate_scoring_track(clean_rows, scorer, configs, clean_wm, device, wm_model=wm, k=8, allow_13way=True)
                    rc["b0_parity"] = ((verify_b0_parity(run_dir, "clean", mname, rc, seed_range=seed_range)
                                        or "missing_reference") if args.space == "exo" else "not_applicable_joint")
                    wm_clean_by_model.setdefault(mname, {})[label] = rc
                    m_entry["clean"] = strip_private(rc)
                ds_entry["tracks"][mname] = m_entry

        report["datasets"][label] = ds_entry

    # Pooled summaries across standard cohorts
    cohorts = {
        "L2_L3_cross_task": ("L2", "L3"),
        "all_libero_5": ("L2", "L3", "L4_impulse", "L4_slip", "L8"),
        "all_6_datasets": ("L2", "L3", "L4_impulse", "L4_slip", "L8", "ToolHang"),
    }
    report["pooled"]["real_8_12way"] = {
        cname: pool_track_reports(real_pert_by_ds, None, ckeys, pool_mode="12way")
        for cname, ckeys in cohorts.items() if all(k in real_pert_by_ds for k in ckeys)
    }
    if not args.real_only:
        for mname, by_ds in wm_pert_by_model.items():
            c_by_ds = wm_clean_by_model.get(mname)
            report["pooled"][f"{mname}_2way"] = {
                cname: pool_track_reports(by_ds, c_by_ds, ckeys, pool_mode="2way_fifo_vs_reverse")
                for cname, ckeys in cohorts.items() if all(k in by_ds for k in ckeys)
            }
            report["pooled"][f"{mname}_13way"] = {
                cname: pool_track_reports(by_ds, c_by_ds, ckeys, pool_mode="13way")
                for cname, ckeys in cohorts.items()
                if all(k in by_ds for k in ckeys)
            }
            report["pooled"][f"{mname}_12way"] = {
                cname: pool_track_reports(by_ds, c_by_ds, ckeys, pool_mode="12way")
                for cname, ckeys in cohorts.items()
                if all(k in by_ds for k in ckeys)
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out, report)
    print(f"\n[Phase2-Scoring] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
