#!/usr/bin/env python3
"""
Comprehensive Statistical & Causal Audit Aggregator for HS-DP Paper v3.
Computes exact paired two-sided McNemar p-values, Holm-Bonferroni multiplicity-adjusted
p-values on pre-specified primary hypotheses, Wilson 95% CIs, symmetric 3-seed per-seed
k/50 counts (zero n=3 mean±SD), nominal false-rollback & post-slip true-positive rates,
complete 7-benchmark offline + 3-seed online 5-way High-Level decomposition, late/multi-slip
rollback boundary comparisons, LIBERO counterfactuals (w=0 null-stage & 3-mask episode-equal
confusion matrices), and single-GPU mean/p50/p99 latencies.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results" / "reviewer_audit"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / d
    return round(100.0 * p, 2), round(max(0.0, 100.0 * (c - h)), 2), round(min(100.0, 100.0 * (c + h)), 2)


def exact_mcnemar_p(ep_a: List[bool], ep_b: List[bool]) -> Dict[str, Any]:
    assert len(ep_a) == len(ep_b), f"Unpaired lengths: {len(ep_a)} vs {len(ep_b)}"
    b = sum(1 for a, x in zip(ep_a, ep_b) if a and not x)      # A wins, B fails
    c = sum(1 for a, x in zip(ep_a, ep_b) if (not a) and x)    # A fails, B wins
    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
    else:
        k_min = min(b, c)
        tail = sum(math.comb(n_disc, i) for i in range(k_min + 1)) / (2 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {"a_only": b, "b_only": c, "discordant": n_disc, "p_raw": round(p_val, 6)}


def holm_bonferroni(p_dict: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p_raw) in enumerate(items):
        val = min(1.0, p_raw * (m - idx))
        running_max = max(running_max, val)
        adj[name] = round(running_max, 6)
    return adj


def load_eval(path: Path, max_eps: Optional[int] = None) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    eps = d.get("episodes", [])
    if eps and isinstance(eps[0], dict):
        if max_eps is not None:
            eps = eps[:max_eps]
        succ_vec = [bool(e.get("success")) for e in eps]
        k = sum(succ_vec)
        n = len(succ_vec)
    else:
        n = int(d.get("n_episodes", d.get("num_episodes", 0)))
        k = int(d.get("successes", round(float(d.get("overall_success_rate", d.get("success_rate", 0.0))) * n)))
        succ_vec = []
    pct, lo, hi = wilson_ci(k, n)

    # Trigger & false/true rollback diagnostics
    rb_per_ep = d.get("avg_rollbacks_per_ep")
    false_rb_eps = d.get("episodes_with_false_rollback")
    pre_false_rb = d.get("pre_slip_false_rollbacks")
    post_true_rb = d.get("post_slip_true_rollbacks")
    if false_rb_eps is None and eps and "retries" in eps[0]:
        if d.get("perturbation") == "none":
            false_rb_eps = sum(1 for e in eps if int(e.get("retries", 0)) > 0)
            pre_false_rb = sum(int(e.get("retries", 0)) for e in eps)
            post_true_rb = 0
    if false_rb_eps is None and eps and "rollbacks" in eps[0]:
        if d.get("perturbation") == "none":
            false_rb_eps = sum(1 for e in eps if int(e.get("rollbacks", 0)) > 0)
            pre_false_rb = sum(int(e.get("rollbacks", 0)) for e in eps)
            post_true_rb = 0

    return {
        "file": path.name,
        "k": k,
        "n": n,
        "pct": pct,
        "wilson_95": [lo, hi],
        "succ_vec": succ_vec,
        "avg_rollbacks_per_ep": rb_per_ep,
        "episodes_with_false_rollback": false_rb_eps,
        "pre_slip_false_rollbacks": pre_false_rb,
        "post_slip_true_rollbacks": post_true_rb,
        "trigger_counts": d.get("trigger_counts"),
        "raw": d,
    }


def collect_offline_7benchmark_hl() -> Dict[str, Any]:
    """Complete 7-benchmark offline fair lambda_prog=2.0 High-Level table."""
    out: Dict[str, Any] = {}
    hl5 = AUDIT / "hl_5way"
    for p in sorted(hl5.glob("*report*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[p.stem] = {
            k: {
                "val_stage_accuracy_pct": round(100.0 * v["val_stage_accuracy"], 2),
                "val_progress_mse": v["val_progress_mse"],
            }
            for k, v in d.items()
            if isinstance(v, dict) and "val_stage_accuracy" in v
        }
    # Check LIBERO fair HL checkpoints/reports if synced
    for p in sorted((ROOT / "results").rglob("*visual*high_level*report*.json")):
        if p.stem not in out:
            d = json.loads(p.read_text(encoding="utf-8"))
            out[p.stem] = d
    return out


def main() -> None:
    rc = AUDIT / "robomimic_controls"
    ms = AUDIT / "multiseed"
    msb1 = AUDIT / "multiseed_b1"
    hl3s = AUDIT / "hl_5way_3seed"
    lms = AUDIT / "late_multi_slip"
    lf = AUDIT / "libero_fair"
    lcf = AUDIT / "libero_counterfactuals"

    report: Dict[str, Any] = {
        "primary_hypotheses_holm": {},
        "robomimic_n100_paired": {},
        "multiseed_exact_counts_n150": {},
        "late_and_multi_slip_n100": {},
        "online_lagged_mask_parity": {},
        "hl_5way_offline_7tasks": collect_offline_7benchmark_hl(),
        "hl_5way_online_3seed": {},
        "libero_unified_w1": {},
        "libero_counterfactuals": {},
        "rollback_precision_audit": {},
        "same_gpu_latency": None,
    }

    # 1. Pre-specified Primary Hypotheses (m=3: ToolHang Std, ToolHang Slip, Square-PH Slip vs Vanilla DP)
    th_ours_std = load_eval(rc / "eval_tool_hang_ph_full_hsdp_nophys_none_w1.0_n100.json")
    th_dp_std = load_eval(rc / "peer_robomimic_tool_hang_ph_vanilla_dp_none_n100.json")
    th_ours_slp = load_eval(rc / "eval_tool_hang_ph_full_hsdp_nophys_slip_w1.0_n100.json")
    th_dp_slp = load_eval(rc / "peer_robomimic_tool_hang_ph_vanilla_dp_slip_n100.json")
    sq_ours_slp = load_eval(rc / "eval_square_ph_full_hsdp_nophys_slip_w1.0_n100.json")
    sq_dp_slp = load_eval(rc / "peer_robomimic_square_ph_vanilla_dp_slip_n100.json")

    if all([th_ours_std, th_dp_std, th_ours_slp, th_dp_slp, sq_ours_slp, sq_dp_slp]):
        m1 = exact_mcnemar_p(th_ours_std["succ_vec"], th_dp_std["succ_vec"])
        m2 = exact_mcnemar_p(th_ours_slp["succ_vec"], th_dp_slp["succ_vec"])
        m3 = exact_mcnemar_p(sq_ours_slp["succ_vec"], sq_dp_slp["succ_vec"])
        adj = holm_bonferroni({
            "H1_tool_hang_std_vs_dp": m1["p_raw"],
            "H2_tool_hang_slip_vs_dp": m2["p_raw"],
            "H3_square_ph_slip_vs_dp": m3["p_raw"],
        })
        report["primary_hypotheses_holm"] = {
            "H1_tool_hang_std_vs_dp": {**m1, "p_holm": adj["H1_tool_hang_std_vs_dp"], "ours": f"{th_ours_std['k']}/100", "dp": f"{th_dp_std['k']}/100"},
            "H2_tool_hang_slip_vs_dp": {**m2, "p_holm": adj["H2_tool_hang_slip_vs_dp"], "ours": f"{th_ours_slp['k']}/100", "dp": f"{th_dp_slp['k']}/100"},
            "H3_square_ph_slip_vs_dp": {**m3, "p_holm": adj["H3_square_ph_slip_vs_dp"], "ours": f"{sq_ours_slp['k']}/100", "dp": f"{sq_dp_slp['k']}/100"},
        }

    # 2. Symmetric 3-Seed Exact Per-Seed Counts (k_42/50, k_123/50, k_456/50 -> K/150)
    for task in ["tool_hang", "square"]:
        report["multiseed_exact_counts_n150"][f"{task}_ph"] = {}
        for pert in ["none", "slip"]:
            row: Dict[str, Any] = {}
            # Full HS-DP (w=1.0, Privileged-Free)
            s42 = load_eval(rc / f"eval_{task}_ph_full_hsdp_nophys_{pert}_w1.0_n100.json", max_eps=50)
            s123 = load_eval(ms / f"eval_{task}_ph_full_hsdp_nophys_{pert}_w1.0_seed123.json")
            s456 = load_eval(ms / f"eval_{task}_ph_full_hsdp_nophys_{pert}_w1.0_seed456.json")
            if all([s42, s123, s456]):
                ktot = s42["k"] + s123["k"] + s456["k"]
                row["full_hsdp_w1.0"] = {
                    "per_seed_50": [s42["k"], s123["k"], s456["k"]],
                    "pooled_150": f"{ktot}/150",
                    "pct_wilson": wilson_ci(ktot, 150),
                    "vec150": s42["succ_vec"] + s123["succ_vec"] + s456["succ_vec"],
                }
            # Full HS-DP (w=1.15, CFSG ablation)
            s42_115 = (
                load_eval(rc / f"eval_{task}_ph_full_hsdp_nophys_{pert}_w1.15_n100.json", max_eps=50)
                or load_eval(AUDIT / "hl_5way" / f"eval_{task}_ph_full_hsdp_nophys_{pert}_w1.15_5way.json")
            )
            s123_115 = load_eval(ms / f"eval_{task}_ph_full_hsdp_nophys_{pert}_w1.15_seed123.json")
            s456_115 = load_eval(ms / f"eval_{task}_ph_full_hsdp_nophys_{pert}_w1.15_seed456.json")
            if all([s42_115, s123_115, s456_115]):
                ktot = s42_115["k"] + s123_115["k"] + s456_115["k"]
                row["full_hsdp_w1.15"] = {
                    "per_seed_50": [s42_115["k"], s123_115["k"], s456_115["k"]],
                    "pooled_150": f"{ktot}/150",
                    "pct_wilson": wilson_ci(ktot, 150),
                }
            # w/o Rollback (w=1.0)
            nr42 = load_eval(rc / f"eval_{task}_ph_ablation3_no_rollback_nophys_{pert}_w1.0_n100.json", max_eps=50)
            nr123 = load_eval(hl3s / f"eval_{task}_ph_ablation3_no_rollback_nophys_{pert}_w1.0_seed123.json")
            nr456 = load_eval(hl3s / f"eval_{task}_ph_ablation3_no_rollback_nophys_{pert}_w1.0_seed456.json")
            if all([nr42, nr123, nr456]):
                ktot = nr42["k"] + nr123["k"] + nr456["k"]
                row["no_rollback_w1.0"] = {
                    "per_seed_50": [nr42["k"], nr123["k"], nr456["k"]],
                    "pooled_150": f"{ktot}/150",
                    "pct_wilson": wilson_ci(ktot, 150),
                }
            # Peer Baselines (3-seed Vanilla DP, dp_abort, TE, BID)
            for meth, ftag in [
                ("vanilla_dp", "vanilla_dp"),
                ("dp_abort", "dp_abort_nophys"),
                ("temporal_ensembling", "temporal_ensembling"),
                ("bid", "bid"),
            ]:
                b42 = load_eval(rc / f"peer_robomimic_{task}_ph_{ftag}_{pert}_n100.json", max_eps=50)
                b123 = load_eval(msb1 / f"peer_robomimic_{task}_ph_{ftag}_{pert}_seed123.json")
                b456 = load_eval(msb1 / f"peer_robomimic_{task}_ph_{ftag}_{pert}_seed456.json")
                if all([b42, b123, b456]):
                    ktot = b42["k"] + b123["k"] + b456["k"]
                    vec150 = b42["succ_vec"] + b123["succ_vec"] + b456["succ_vec"]
                    entry: Dict[str, Any] = {
                        "per_seed_50": [b42["k"], b123["k"], b456["k"]],
                        "pooled_150": f"{ktot}/150",
                        "pct_wilson": wilson_ci(ktot, 150),
                    }
                    if "full_hsdp_w1.0" in row:
                        entry["mcnemar_vs_hsdp_150"] = exact_mcnemar_p(row["full_hsdp_w1.0"]["vec150"], vec150)
                    row[meth] = entry
            if "full_hsdp_w1.0" in row:
                row["full_hsdp_w1.0"].pop("vec150", None)
            report["multiseed_exact_counts_n150"][f"{task}_ph"][pert] = row

    # 3. Late-Slip & Multi-Slip Boundary Results (N=100) + Online Lagged Mask Parity
    if lms.exists():
        for p in sorted(lms.glob("*.json")):
            ev = load_eval(p)
            if ev is None:
                continue
            ev_clean = {k: v for k, v in ev.items() if k not in ("succ_vec", "raw")}
            if "_lagm_" in p.name:
                report["online_lagged_mask_parity"][p.stem] = ev_clean
            else:
                report["late_and_multi_slip_n100"][p.stem] = ev_clean

    # 4. 3-Seed Online 5-Way High-Level Decomposition (w=1.0)
    if hl3s.exists():
        for task in ["tool_hang", "square"]:
            report["hl_5way_online_3seed"][f"{task}_ph"] = {}
            for var in ["ablation1_single_frame", "ablation_gru_only", "ablation_mask_only", "ablation_leaky_unlagged", "full_hsdp"]:
                for pert in ["none", "slip"]:
                    e42_100 = load_eval(hl3s / f"eval_{task}_ph_{var}_nophys_{pert}_w1.0_seed42_n100.json")
                    e42_50 = load_eval(hl3s / f"eval_{task}_ph_{var}_nophys_{pert}_w1.0_seed42_n100.json", max_eps=50)
                    e123 = load_eval(hl3s / f"eval_{task}_ph_{var}_nophys_{pert}_w1.0_seed123_n50.json")
                    e456 = load_eval(hl3s / f"eval_{task}_ph_{var}_nophys_{pert}_w1.0_seed456_n50.json")
                    if all([e42_100, e42_50, e123, e456]):
                        ktot = e42_50["k"] + e123["k"] + e456["k"]
                        report["hl_5way_online_3seed"][f"{task}_ph"][f"{var}_{pert}"] = {
                            "seed42_n100": f"{e42_100['k']}/100",
                            "per_seed_50": [e42_50["k"], e123["k"], e456["k"]],
                            "pooled_150": f"{ktot}/150",
                            "pct_wilson_150": wilson_ci(ktot, 150),
                        }

    # 5. LIBERO Counterfactuals (Null-Stage Post-Slip, 3-Mask Episode-Equal Confusion, Grip-Lost Ablation)
    if lcf.exists():
        for p in sorted(lcf.glob("*.json")):
            ev = load_eval(p)
            if ev is None:
                continue
            raw = ev["raw"]
            report["libero_counterfactuals"][p.stem] = {
                "k_n": f"{ev['k']}/{ev['n']}",
                "pct_wilson": [ev["pct"], *ev["wilson_95"]],
                "avg_rollbacks_per_ep": ev["avg_rollbacks_per_ep"],
                "trigger_counts": ev["trigger_counts"],
                "post_slip_confusion_matrix": raw.get("post_slip_confusion_matrix"),
                "post_slip_zero_mask_confusion_matrix": raw.get("post_slip_zero_mask_confusion_matrix"),
                "post_slip_oracle_mask_confusion_matrix": raw.get("post_slip_oracle_mask_confusion_matrix"),
                "post_slip_episode_equal_pct_fsm": raw.get("post_slip_episode_equal_pct_fsm"),
                "post_slip_episode_equal_pct_zero_mask": raw.get("post_slip_episode_equal_pct_zero_mask"),
                "post_slip_episode_equal_pct_oracle_mask": raw.get("post_slip_episode_equal_pct_oracle_mask"),
            }

    # 6. Rollback Precision Audit (Nominal False-Rollback Rate & Post-Slip True-Positive Rate)
    for label, path in [
        ("tool_hang_ph_std", rc / "eval_tool_hang_ph_full_hsdp_nophys_none_w1.0_n100.json"),
        ("tool_hang_ph_slip", rc / "eval_tool_hang_ph_full_hsdp_nophys_slip_w1.0_n100.json"),
        ("square_ph_std", rc / "eval_square_ph_full_hsdp_nophys_none_w1.0_n100.json"),
        ("square_ph_slip", rc / "eval_square_ph_full_hsdp_nophys_slip_w1.0_n100.json"),
        ("square_mh_std", rc / "eval_square_mh_full_hsdp_nophys_none_w1.0_n100.json"),
        ("square_mh_slip", rc / "eval_square_mh_full_hsdp_nophys_slip_w1.0_n100.json"),
        ("libero_t2_std", lf / "eval_libero_10_task2_visual_full_hsdp_none_w1.0.json"),
        ("libero_t2_slip", lf / "eval_libero_10_task2_visual_full_hsdp_slip_w1.0.json"),
        ("libero_t3_std", lf / "eval_libero_10_task3_visual_full_hsdp_none_w1.0.json"),
        ("libero_t3_slip", lf / "eval_libero_10_task3_visual_full_hsdp_slip_w1.0.json"),
        ("libero_t4_std", lf / "eval_libero_10_task4_visual_full_hsdp_none_w1.0.json"),
        ("libero_t4_slip", lf / "eval_libero_10_task4_visual_full_hsdp_slip_w1.0.json"),
        ("libero_t8_std", lf / "eval_libero_10_task8_visual_full_hsdp_none_w1.0.json"),
        ("libero_t8_slip", lf / "eval_libero_10_task8_visual_full_hsdp_slip_w1.0.json"),
    ]:
        ev = load_eval(path)
        if ev is not None:
            report["rollback_precision_audit"][label] = {
                "k_n": f"{ev['k']}/{ev['n']}",
                "avg_rollbacks_per_ep": ev["avg_rollbacks_per_ep"],
                "episodes_with_false_rollback": ev["episodes_with_false_rollback"],
                "pre_slip_false_rollbacks": ev["pre_slip_false_rollbacks"],
                "post_slip_true_rollbacks": ev["post_slip_true_rollbacks"],
                "trigger_counts": ev["trigger_counts"],
            }

    lat_p = AUDIT / "same_gpu_latency.json"
    if lat_p.exists():
        report["same_gpu_latency"] = json.loads(lat_p.read_text(encoding="utf-8"))

    out_f = AUDIT / "v3_paper_stats_report.json"
    out_f.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_f}")
    print("=== PRIMARY HYPOTHESES (HOLM-BONFERRONI) ===")
    print(json.dumps(report["primary_hypotheses_holm"], indent=2))
    print("=== 3-SEED EXACT PER-SEED COUNTS (CURRENTLY AVAILABLE) ===")
    print(json.dumps(report["multiseed_exact_counts_n150"], indent=2))


if __name__ == "__main__":
    main()
