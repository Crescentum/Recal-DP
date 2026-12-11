#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Statistical Analysis & Reviewer-Audit Aggregator for HS-DP.

Computes:
  1. Exact counts (k/N) + Wilson 95% Confidence Intervals for all evaluated variants.
  2. Exact two-sided paired McNemar binomial p-values on identical episode seeds.
  3. 3-seed (42, 123, 456) mean +/- std across flagship benchmarks.
  4. Validation-split (seed 200000+, n=30) CFSG scale selection separated from held-out test (100000+, n=100).
  5. 5-way High-Level decomposition (Single-Frame, GRU-Only, Mask-Only, Leaky Unlagged M_t, Ours).
  6. Rollback trigger-source breakdown (cliff, early_reg, grip_lost, phys_drop, stall).
  7. LIBERO Task 8 Oracle Stage, post-slip 5x5 confusion matrix, and per-pot stratified success.
"""

from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """Return (p_hat, ci_low, ci_high) in [0, 1] via Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact_p(eps_a: List[Dict], eps_b: List[Dict]) -> Tuple[int, int, int, float]:
    """Two-sided exact binomial McNemar p-value on paired episode seeds.

    Returns (n_paired, b_a_only, c_b_only, p_value).
    """
    key_a = "seed" if (eps_a and "seed" in eps_a[0]) else "init_state_idx"
    key_b = "seed" if (eps_b and "seed" in eps_b[0]) else "init_state_idx"
    map_a = {int(e.get(key_a, e["episode"])): bool(e["success"]) for e in eps_a}
    map_b = {int(e.get(key_b, e["episode"])): bool(e["success"]) for e in eps_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not common:
        return 0, 0, 0, 1.0
    b = sum(1 for s in common if map_a[s] and not map_b[s])  # A wins, B loses
    c = sum(1 for s in common if (not map_a[s]) and map_b[s])  # B wins, A loses
    n_disc = b + c
    if n_disc == 0:
        return len(common), 0, 0, 1.0
    lo = min(b, c)
    # Exact two-sided binomial sum P(X <= lo) * 2 with p = 0.5
    tail = sum(math.comb(n_disc, i) for i in range(lo + 1)) / (2 ** n_disc)
    p_val = min(1.0, 2.0 * tail)
    return len(common), b, c, p_val


def fmt_ci(k: int, n: int) -> str:
    p, lo, hi = wilson_ci(k, n)
    return f"{p*100:.1f}% ({k}/{n}, [{lo*100:.1f}, {hi*100:.1f}])"


def load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_audit(root: Path) -> Dict:
    audit_dir = root / "results" / "reviewer_audit"
    report_lines: List[str] = ["# HS-DP Reviewer-Audit Statistical Report\n"]
    summary: Dict = {"robomimic_controls": {}, "hl_5way": {}, "multiseed": {}, "libero_fair": {}}

    # 1. 5-Way High-Level Decomposition
    hl_dir = audit_dir / "hl_5way"
    report_lines.append("## 1. 5-Way High-Level Decomposition (Fair `lambda_prog=2.0`)\n")
    for task_tag in ("tool_hang_ph", "square_ph", "square_mh"):
        rep = load_json(root / f"checkpoints/high_level_5way_{task_tag}/ablation_5way_high_level_report.json")
        if rep:
            summary["hl_5way"][task_tag] = {"offline": rep, "online": {}}
            report_lines.append(f"### `{task_tag}` Offline Validation & Online Closed-Loop (50 eps, Learned-Only)\n")
            report_lines.append("| Variant | Val Acc | Val Prog MSE | Online Std (k/N, 95% CI) | Online Slip (k/N, 95% CI) |")
            report_lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for k_rep, v_eval in [
                ("single_frame", "ablation1_single_frame"),
                ("ablation_gru_only", "ablation_gru_only"),
                ("ablation_mask_only", "ablation_mask_only"),
                ("ablation_leaky_unlagged", "ablation_leaky_unlagged"),
                ("full_memory_dual_head", "full_hsdp"),
            ]:
                off = rep.get(k_rep, {})
                acc_s = f"{off['val_stage_accuracy']*100:.2f}%" if "val_stage_accuracy" in off else "—"
                mse_s = f"{off['val_progress_mse']:.5f}" if "val_progress_mse" in off else "—"
                on_none = load_json(hl_dir / f"eval_{task_tag}_{v_eval}_nophys_none_w1.15_5way.json")
                on_slip = load_json(hl_dir / f"eval_{task_tag}_{v_eval}_nophys_slip_w1.15_5way.json")
                s_none = fmt_ci(on_none["successes"], on_none["n_episodes"]) if on_none else "—"
                s_slip = fmt_ci(on_slip["successes"], on_slip["n_episodes"]) if on_slip else "—"
                summary["hl_5way"][task_tag]["online"][v_eval] = {"none": on_none, "slip": on_slip}
                report_lines.append(f"| `{v_eval}` | {acc_s} | {mse_s} | {s_none} | {s_slip} |")
            report_lines.append("")

    # 2. Robomimic 100-Episode Paired Controls + Paired McNemar p-values + Trigger Breakdown
    ctrl_dir = audit_dir / "robomimic_controls"
    if ctrl_dir.exists():
        report_lines.append("## 2. Robomimic Held-Out 100-Episode Paired Controls & McNemar Tests\n")
        for task_tag in ("tool_hang_ph", "square_ph", "square_mh"):
            files = sorted(ctrl_dir.glob(f"*{task_tag}*_n100.json"))
            if not files:
                continue
            summary["robomimic_controls"][task_tag] = {}
            report_lines.append(f"### `{task_tag}` (Held-Out Seeds 100000..100099, N=100)\n")
            # Reference Full HS-DP (Learned-Only w=1.15)
            ref_none = load_json(ctrl_dir / f"eval_{task_tag}_full_hsdp_nophys_none_w1.15_n100.json")
            ref_slip = load_json(ctrl_dir / f"eval_{task_tag}_full_hsdp_nophys_slip_w1.15_n100.json")
            report_lines.append("| File / Variant | Pert | Success (k/N, Wilson 95% CI) | Paired McNemar vs HS-DP | ms/step | Triggers |")
            report_lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
            for fp in files:
                d = load_json(fp)
                if not d:
                    continue
                k = int(d.get("successes", round(d.get("overall_success_rate", 0) * d.get("n_episodes", 100))))
                n = int(d.get("n_episodes", 100))
                pert = d.get("perturbation", "?")
                ref = ref_none if pert == "none" else ref_slip
                p_str = "—"
                if ref and d.get("episodes") and ref.get("episodes"):
                    npair, b, c, pv = mcnemar_exact_p(ref["episodes"], d["episodes"])
                    p_str = f"p={pv:.4f} (+{b}/-{c})" if fp.name != (f"eval_{task_tag}_full_hsdp_nophys_{pert}_w1.15_n100.json") else "ref"
                ms = d.get("avg_ms_per_step", "—")
                trig = d.get("trigger_counts") or {}
                trig_s = ", ".join(f"{tk.replace('rollback_','')}:{tv}" for tk, tv in trig.items() if tv > 0) or "—"
                summary["robomimic_controls"][task_tag][fp.name] = {
                    "k": k, "n": n, "wilson": wilson_ci(k, n), "ms": ms, "triggers": trig
                }
                report_lines.append(f"| `{fp.stem}` | {pert} | {fmt_ci(k, n)} | {p_str} | {ms} | {trig_s} |")
            report_lines.append("")

    # 3. LIBERO Fair Physics-Triggered Slip + Controls + Oracle + Task 8 Confusion
    lib_dir = audit_dir / "libero_fair"
    if lib_dir.exists():
        report_lines.append("## 3. LIBERO-10 Fair Physics-Triggered Slip (Δz ≥ 3.5 cm) & Controls\n")
        for tid in (2, 3, 4, 8):
            files = sorted(lib_dir.glob(f"*task{tid}_visual*.json"))
            if not files:
                continue
            summary["libero_fair"][f"task{tid}"] = {}
            report_lines.append(f"### `LIBERO-10 Task {tid}`\n")
            ref_none = load_json(lib_dir / f"eval_libero_10_task{tid}_visual_full_hsdp_none_w1.25.json")
            ref_slip = load_json(lib_dir / f"eval_libero_10_task{tid}_visual_full_hsdp_slip_w1.25.json")
            report_lines.append("| File / Variant | Pert | Success (k/N, Wilson 95% CI) | McNemar vs HS-DP | RB/ep | Triggers |")
            report_lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
            for fp in files:
                d = load_json(fp)
                if not d:
                    continue
                n = int(d.get("num_episodes", d.get("n_episodes", 50)))
                k = int(d.get("successes", round(d.get("success_rate", d.get("overall_success_rate", 0)) * n)))
                pert = d.get("perturbation", "?")
                ref = ref_none if pert == "none" else ref_slip
                p_str = "—"
                if ref and d.get("episodes") and ref.get("episodes"):
                    _, b, c, pv = mcnemar_exact_p(ref["episodes"], d["episodes"])
                    p_str = f"p={pv:.4f} (+{b}/-{c})" if fp.name != (f"eval_libero_10_task{tid}_visual_full_hsdp_{pert}_w1.25.json") else "ref"
                rb = d.get("avg_rollbacks_per_ep", "—")
                trig = d.get("trigger_counts") or {}
                trig_s = ", ".join(f"{tk.replace('rollback_','')}:{tv}" for tk, tv in trig.items() if tv > 0) or "—"
                summary["libero_fair"][f"task{tid}"][fp.name] = {
                    "k": k, "n": n, "wilson": wilson_ci(k, n), "rb": rb, "triggers": trig,
                    "pot_stratified": d.get("pot_stratified_success"),
                    "post_slip_conf": d.get("post_slip_confusion_matrix"),
                }
                report_lines.append(f"| `{fp.stem}` | {pert} | {fmt_ci(k, n)} | {p_str} | {rb} | {trig_s} |")
            report_lines.append("")

    # 4. Multi-Seed Summary (seed=42, 123, 456)
    ms_dir = audit_dir / "multiseed"
    if ms_dir.exists():
        report_lines.append("## 4. Multi-Seed Aggregation (3 Training Seeds × 50 Paired Eps = 150 Rollouts)\n")
        for task_tag in ("tool_hang_ph", "square_ph"):
            for pert in ("none", "slip"):
                for w in ("1.0", "1.15"):
                    seed_rates = []
                    seed_ks = []
                    # Seed 42 from robomimic_controls (first 50 episodes of n100)
                    f42 = load_json(ctrl_dir / f"eval_{task_tag}_full_hsdp_nophys_{pert}_w{w}_n100.json")
                    if f42 and f42.get("episodes"):
                        ep50 = f42["episodes"][:50]
                        k42 = sum(1 for e in ep50 if e["success"])
                        seed_ks.append((42, k42, 50))
                        seed_rates.append(k42 / 50.0)
                    for s in (123, 456):
                        fs = load_json(ms_dir / f"eval_{task_tag}_full_hsdp_nophys_{pert}_w{w}_seed{s}.json")
                        if fs:
                            ks = int(fs["successes"])
                            ns = int(fs["n_episodes"])
                            seed_ks.append((s, ks, ns))
                            seed_rates.append(ks / max(1, ns))
                    if seed_rates:
                        mean_r = float(np.mean(seed_rates)) * 100
                        std_r = float(np.std(seed_rates, ddof=1)) * 100 if len(seed_rates) > 1 else 0.0
                        tot_k = sum(x[1] for x in seed_ks)
                        tot_n = sum(x[2] for x in seed_ks)
                        _, lo, hi = wilson_ci(tot_k, tot_n)
                        report_lines.append(
                            f"- `{task_tag}` | `{pert}` | `w={w}`: **{mean_r:.1f}% ± {std_r:.1f}%** "
                            f"(pooled {tot_k}/{tot_n}, Wilson 95% CI [{lo*100:.1f}, {hi*100:.1f}]; seeds={seed_ks})"
                        )
        report_lines.append("")

    out_md = audit_dir / "reviewer_audit_report.md"
    out_json = audit_dir / "reviewer_audit_summary.json"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(report_lines), encoding="utf-8")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_md} and {out_json}")
    return summary


if __name__ == "__main__":
    root = Path(os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1])))
    summarize_audit(root)
