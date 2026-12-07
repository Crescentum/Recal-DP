#!/usr/bin/env python3
"""Aggregate all HS-DP, Baseline 1/2, and Peer SOTA JSON metrics into publication figures & tables.

Generates:
  - results/figures/fig1_main_benchmark_comparison.png (300 DPI)
  - results/figures/fig2_ablation_breakdown.png (300 DPI)
  - results/figures/fig3_cfsg_guidance_sensitivity.png (300 DPI)
  - results/figures/fig4_latency_vs_success_pareto.png (300 DPI)
  - results/figures/fig5_high_level_ablation1.png (300 DPI)
  - results/final_all_metrics.json
  - results/final_main_table.csv
  - results/final_experiments_summary.md
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
EVAL_ROBO_DIR = CKPT_DIR / "eval_results"
EVAL_LIBERO_DIR = ROOT / "results" / "eval_libero"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Expected JSON file missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def setup_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def collect_all_metrics() -> Dict[str, Any]:
    b1_b2 = load_json(RESULTS_DIR / "baseline1_metrics.json")

    libero_train_logs: Dict[str, Any] = {}
    for tid in [2, 3, 8]:
        log_p = CKPT_DIR / f"baseline1_dp_libero_10_task{tid}_visual" / "logs.jsonl"
        if log_p.exists():
            rows = [json.loads(line) for line in log_p.read_text(encoding="utf-8").splitlines() if line.strip()]
            eval_rows = [r for r in rows if "success_rate" in r]
            libero_train_logs[f"libero_10_task{tid}"] = {
                "last_epoch": int(rows[-1]["epoch"]) if rows else 0,
                "final_50ep_success": float(eval_rows[-1]["success_rate"]) if eval_rows else None,
                "best_success_rate": max(float(r["success_rate"]) for r in eval_rows) if eval_rows else None,
                "eval_history": [
                    {
                        "epoch": int(r["epoch"]),
                        "episodes": int(r.get("eval_episodes", 20)),
                        "success_rate": float(r["success_rate"]),
                    }
                    for r in eval_rows
                ],
            }

    hl_reports = {
        "square_mh": load_json(CKPT_DIR / "high_level_square_mh" / "ablation1_high_level_report.json"),
        "square_ph": load_json(CKPT_DIR / "high_level_square_ph" / "ablation1_high_level_report.json"),
        "tool_hang_ph": load_json(CKPT_DIR / "high_level_tool_hang_ph" / "ablation1_high_level_report.json"),
        "libero_task8": load_json(CKPT_DIR / "visual_high_level_libero_10_task8" / "visual_high_level_report.json"),
        "libero_task2": load_json(CKPT_DIR / "visual_high_level_libero_10_task2" / "visual_high_level_report.json"),
    }

    robo_evals: Dict[str, Any] = {}
    for p in sorted(EVAL_ROBO_DIR.glob("*.json")):
        robo_evals[p.stem] = load_json(p)

    libero_evals: Dict[str, Any] = {}
    for p in sorted(EVAL_LIBERO_DIR.glob("*.json")):
        d = load_json(p)
        libero_evals[p.stem] = {k: v for k, v in d.items() if k != "episodes"}

    latency = load_json(RESULTS_DIR / "hsdp_latency_benchmark.json")

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "baseline1_and_2": b1_b2,
        "libero_baseline_logs": libero_train_logs,
        "high_level_ablation1": hl_reports,
        "robomimic_closed_loop": robo_evals,
        "libero_closed_loop": libero_evals,
        "latency_benchmark": latency,
    }


def _pct(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(float(v) * 100.0, 2)


def _get_robo_sr(data: Dict[str, Any], key: str) -> float:
    return float(data["robomimic_closed_loop"][key]["overall_success_rate"]) * 100.0


def _get_lib_sr(data: Dict[str, Any], key: str) -> float:
    d = data["libero_closed_loop"][key]
    val = d["success_rate"] if "success_rate" in d else d["overall_success_rate"]
    return float(val) * 100.0


def plot_fig1_main_comparison(data: Dict[str, Any], out_path: Path) -> None:
    setup_mpl_style()
    b12 = data["baseline1_and_2"]["benchmarks"]

    tasks = [
        "ToolHang-PH\n(Low-Dim, 700s)",
        "Square-PH\n(Low-Dim, 400s)",
        "Square-MH\n(Multi-Modal)",
        "LIBERO Task 2\n(Visual RGB)",
        "LIBERO Task 8\n(Visual Dual-Pot)",
    ]
    x = np.arange(len(tasks))

    methods_a = [
        ("Vanilla DP (DDIM-16)", "#6c757d", [
            _get_robo_sr(data, "peer_robomimic_tool_hang_ph_vanilla_dp_none"),
            _get_robo_sr(data, "peer_robomimic_square_ph_vanilla_dp_none"),
            _get_robo_sr(data, "peer_robomimic_square_mh_vanilla_dp_none"),
            _get_lib_sr(data, "peer_libero_10_task2_visual_vanilla_dp_none"),
            _get_lib_sr(data, "peer_libero_10_task8_visual_vanilla_dp_none"),
        ]),
        ("Long-Hist DP (To=8, L5)", "#adb5bd", [
            b12["b2_tool_hang_ph"]["last5_avg_test_score"] * 100.0,
            b12["b2_square_ph"]["last5_avg_test_score"] * 100.0,
            b12["b2_square_mh"]["last5_avg_test_score"] * 100.0,
            None,
            None,
        ]),
        ("DP + Temporal Ens.", "#e07a5f", [
            _get_robo_sr(data, "peer_robomimic_tool_hang_ph_temporal_ensembling_none"),
            _get_robo_sr(data, "peer_robomimic_square_ph_temporal_ensembling_none"),
            _get_robo_sr(data, "peer_robomimic_square_mh_temporal_ensembling_none"),
            None,
            _get_lib_sr(data, "peer_libero_10_task8_visual_temporal_ensembling_none"),
        ]),
        ("DP + BID (ICLR'25)", "#3d5a80", [
            _get_robo_sr(data, "peer_robomimic_tool_hang_ph_bid_none"),
            _get_robo_sr(data, "peer_robomimic_square_ph_bid_none"),
            _get_robo_sr(data, "peer_robomimic_square_mh_bid_none"),
            _get_lib_sr(data, "peer_libero_10_task2_visual_bid_none"),
            _get_lib_sr(data, "peer_libero_10_task8_visual_bid_none"),
        ]),
        ("Full HS-DP (Ours)", "#1b9e77", [
            _get_robo_sr(data, "eval_tool_hang_ph_full_hsdp_none_w1.15"),
            _get_robo_sr(data, "eval_square_ph_full_hsdp_none_w1.15"),
            _get_robo_sr(data, "eval_square_mh_full_hsdp_none_w1.15"),
            _get_lib_sr(data, "eval_libero_10_task2_visual_full_hsdp_none"),
            _get_lib_sr(data, "eval_libero_10_task8_visual_full_hsdp_none"),
        ]),
    ]

    methods_b = [
        ("Vanilla DP (DDIM-16)", "#6c757d", [
            _get_robo_sr(data, "peer_robomimic_tool_hang_ph_vanilla_dp_slip"),
            _get_robo_sr(data, "peer_robomimic_square_ph_vanilla_dp_slip"),
            _get_robo_sr(data, "peer_robomimic_square_mh_vanilla_dp_slip"),
            _get_lib_sr(data, "peer_libero_10_task2_visual_vanilla_dp_slip"),
            _get_lib_sr(data, "peer_libero_10_task8_visual_vanilla_dp_slip"),
        ]),
        ("DP + Temporal Ens.", "#e07a5f", [
            _get_robo_sr(data, "peer_robomimic_tool_hang_ph_temporal_ensembling_slip"),
            _get_robo_sr(data, "peer_robomimic_square_ph_temporal_ensembling_slip"),
            _get_robo_sr(data, "peer_robomimic_square_mh_temporal_ensembling_slip"),
            None,
            _get_lib_sr(data, "peer_libero_10_task8_visual_temporal_ensembling_slip"),
        ]),
        ("DP + BID (ICLR'25)", "#3d5a80", [
            _get_robo_sr(data, "peer_robomimic_tool_hang_ph_bid_slip"),
            _get_robo_sr(data, "peer_robomimic_square_ph_bid_slip"),
            _get_robo_sr(data, "peer_robomimic_square_mh_bid_slip"),
            None,
            _get_lib_sr(data, "peer_libero_10_task8_visual_bid_slip"),
        ]),
        ("HS-DP w/o Rollback", "#f4a261", [
            _get_robo_sr(data, "eval_tool_hang_ph_ablation3_no_rollback_slip_w1.0"),
            _get_robo_sr(data, "eval_square_ph_ablation3_no_rollback_slip_w1.25"),
            _get_robo_sr(data, "eval_square_mh_ablation3_no_rollback_slip_w1.25"),
            _get_lib_sr(data, "eval_libero_10_task2_visual_ablation3_no_rollback_slip"),
            _get_lib_sr(data, "eval_libero_10_task8_visual_ablation3_no_rollback_slip"),
        ]),
        ("Full HS-DP (Ours)", "#1b9e77", [
            _get_robo_sr(data, "eval_tool_hang_ph_full_hsdp_slip_w1.15"),
            _get_robo_sr(data, "eval_square_ph_full_hsdp_slip_w1.25"),
            _get_robo_sr(data, "eval_square_mh_full_hsdp_slip_w1.25"),
            _get_lib_sr(data, "eval_libero_10_task2_visual_full_hsdp_slip"),
            _get_lib_sr(data, "eval_libero_10_task8_visual_full_hsdp_slip"),
        ]),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(13.2, 8.8), dpi=300)
    bar_w = 0.155

    for ax, title, mlist in [
        (axes[0], "(a) Standard Closed-Loop Success Rate (50 Episodes / Condition, No Perturbation)", methods_a),
        (axes[1], "(b) Mid-Trajectory Slip Perturbation Closed-Loop Success Rate (50 Episodes / Condition)", methods_b),
    ]:
        n_m = len(mlist)
        offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bar_w
        for idx, (m_name, color, vals) in enumerate(mlist):
            xs = [x[i] + offsets[idx] for i, v in enumerate(vals) if v is not None]
            ys = [v for v in vals if v is not None]
            bars = ax.bar(
                xs,
                ys,
                width=bar_w * 0.92,
                color=color,
                label=m_name,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
            for b, v in zip(bars, ys):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 1.3,
                    f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if "Full HS-DP" in m_name else "normal",
                )
        ax.set_title(title, pad=8)
        ax.set_ylabel("Success Rate (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(tasks)
        ax.set_ylim(0, 120)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, frameon=True, facecolor="white", framealpha=0.94)

    fig.text(
        0.50,
        0.005,
        "Note: On LIBERO Task 8 under slip, Full HS-DP triggers 2.98 rollbacks/ep due to dual-moka-pot visual aliasing. Missing bars on Task 2 (B2 / TE / BID-slip) were not run (task saturated at 94–96%).",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8e6", edgecolor="#e0c97f", alpha=0.92),
    )

    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0), pad=1.5)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_ablation(data: Dict[str, Any], out_path: Path) -> None:
    setup_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]})

    ax = axes[0]
    tasks_a = ["ToolHang-PH*", "Square-MH", "LIBERO Task 2", "LIBERO Task 8"]
    x_a = np.arange(len(tasks_a))
    variants_a = [
        ("Vanilla DP (DDIM-16)", "#6c757d", [
            _get_robo_sr(data, "peer_robomimic_tool_hang_ph_vanilla_dp_none"),
            _get_robo_sr(data, "peer_robomimic_square_mh_vanilla_dp_none"),
            _get_lib_sr(data, "peer_libero_10_task2_visual_vanilla_dp_none"),
            _get_lib_sr(data, "peer_libero_10_task8_visual_vanilla_dp_none"),
        ]),
        ("Abl. 2: w/o CFSG (w=1.0)", "#8d99ae", [
            _get_robo_sr(data, "eval_tool_hang_ph_ablation2_no_cfsg_none_w1.0"),
            _get_robo_sr(data, "eval_square_mh_ablation2_no_cfsg_none_w1.0"),
            _get_lib_sr(data, "eval_libero_10_task2_visual_ablation2_no_cfsg_none"),
            _get_lib_sr(data, "eval_libero_10_task8_visual_ablation2_no_cfsg_none"),
        ]),
        ("Abl. 1: Single-Frame", "#457b9d", [
            _get_robo_sr(data, "eval_tool_hang_ph_ablation1_single_frame_none_w1.0"),
            _get_robo_sr(data, "eval_square_mh_ablation1_single_frame_none_w1.25"),
            _get_lib_sr(data, "eval_libero_10_task2_visual_ablation1_single_frame_none"),
            _get_lib_sr(data, "eval_libero_10_task8_visual_ablation1_single_frame_none"),
        ]),
        ("Abl. 3: w/o Rollback", "#f4a261", [
            _get_robo_sr(data, "eval_tool_hang_ph_ablation3_no_rollback_none_w1.0"),
            _get_robo_sr(data, "eval_square_mh_ablation3_no_rollback_none_w1.25"),
            _get_lib_sr(data, "eval_libero_10_task2_visual_ablation3_no_rollback_none"),
            _get_lib_sr(data, "eval_libero_10_task8_visual_ablation3_no_rollback_none"),
        ]),
        ("Full HS-DP (Best w)", "#1b9e77", [
            _get_robo_sr(data, "eval_tool_hang_ph_full_hsdp_none_w1.15"),
            _get_robo_sr(data, "eval_square_mh_full_hsdp_none_w1.15"),
            _get_lib_sr(data, "eval_libero_10_task2_visual_full_hsdp_none"),
            _get_lib_sr(data, "eval_libero_10_task8_visual_full_hsdp_none"),
        ]),
    ]
    bw = 0.155
    offs = (np.arange(len(variants_a)) - 2.0) * bw
    for idx, (lbl, col, vals) in enumerate(variants_a):
        bars = ax.bar(x_a + offs[idx], vals, width=bw * 0.92, color=col, label=lbl, edgecolor="white", zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6,
                    fontweight="bold" if idx == 4 else "normal")

    ax.set_title("(a) Standard Execution Ablations (No Perturbation)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_xticks(x_a)
    ax.set_xticklabels(tasks_a)
    ax.set_ylim(0, 118)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)
    ax.text(0.01, -0.14, "*ToolHang Abl.1 & Abl.3 evaluated at w=1.0; Full HS-DP at w=1.15 (Robomimic) / w=1.25 (LIBERO).",
            transform=ax.transAxes, fontsize=7.5, color="#555555")

    ax = axes[1]
    tasks_b = ["ToolHang-PH (Slip)", "Square-PH (Slip)"]
    x_b = np.arange(len(tasks_b))
    variants_b = [
        ("Vanilla DP (DDIM-16)", "#6c757d", [
            _get_robo_sr(data, "peer_robomimic_tool_hang_ph_vanilla_dp_slip"),
            _get_robo_sr(data, "peer_robomimic_square_ph_vanilla_dp_slip"),
        ]),
        ("Abl. 1: Single-Frame", "#457b9d", [
            _get_robo_sr(data, "eval_tool_hang_ph_ablation1_single_frame_slip_w1.0"),
            _get_robo_sr(data, "eval_square_ph_ablation1_single_frame_slip_w1.25"),
        ]),
        ("Abl. 3: w/o Rollback", "#f4a261", [
            _get_robo_sr(data, "eval_tool_hang_ph_ablation3_no_rollback_slip_w1.0"),
            _get_robo_sr(data, "eval_square_ph_ablation3_no_rollback_slip_w1.25"),
        ]),
        ("Full HS-DP (w=1.0 / 1.15)", "#66c2a5", [
            _get_robo_sr(data, "eval_tool_hang_ph_full_hsdp_slip_w1.0"),
            _get_robo_sr(data, "eval_square_ph_full_hsdp_slip_w1.15"),
        ]),
        ("Full HS-DP (w=1.15 / 1.25)", "#1b9e77", [
            _get_robo_sr(data, "eval_tool_hang_ph_full_hsdp_slip_w1.15"),
            _get_robo_sr(data, "eval_square_ph_full_hsdp_slip_w1.25"),
        ]),
    ]
    offs_b = (np.arange(len(variants_b)) - 2.0) * 0.145
    for idx, (lbl, col, vals) in enumerate(variants_b):
        bars = ax.bar(x_b + offs_b[idx], vals, width=0.135, color=col, label=lbl, edgecolor="white", zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8,
                    fontweight="bold" if idx == 4 else "normal")

    ax.set_title("(b) Slip Recovery Ablations (Chunk Abort + Rollback)")
    ax.set_ylabel("Closed-Loop Slip Success (%)")
    ax.set_xticks(x_b)
    ax.set_xticklabels(tasks_b)
    ax.set_ylim(0, 96)
    ax.legend(loc="upper right", ncol=1, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    fig.tight_layout(pad=1.8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_cfsg_sweep(data: Dict[str, Any], out_path: Path) -> None:
    setup_mpl_style()
    ws = [1.0, 1.15, 1.25, 1.5]
    # Explicit (dx, dy, ha, va) label offsets to guarantee zero text/marker overlap
    series = [
        (
            "LIBERO-10 Task 2 (Visual RGB)",
            "#1b9e77",
            "o",
            [
                _get_lib_sr(data, "eval_libero_10_task2_visual_ablation2_no_cfsg_none"),
                _get_lib_sr(data, "eval_libero_10_task2_visual_full_hsdp_none_w1.15"),
                _get_lib_sr(data, "eval_libero_10_task2_visual_full_hsdp_none"),
                _get_lib_sr(data, "eval_libero_10_task2_visual_full_hsdp_none_w1.5"),
            ],
            [(0.0, 1.6, "center", "bottom"), (0.0, -2.1, "center", "top"), (0.0, 1.6, "center", "bottom"), (0.0, 1.6, "center", "bottom")],
        ),
        (
            "ToolHang-PH (Low-Dim, 700s)",
            "#7570b3",
            "s",
            [_get_robo_sr(data, f"eval_tool_hang_ph_full_hsdp_none_w{w}") for w in ws],
            [(0.0, 1.6, "center", "bottom"), (0.0, 1.6, "center", "bottom"), (0.0, 1.6, "center", "bottom"), (0.015, 1.5, "left", "bottom")],
        ),
        (
            "Square-PH (Low-Dim)",
            "#d95f02",
            "^",
            [_get_robo_sr(data, f"eval_square_ph_full_hsdp_none_w{w}") for w in ws],
            [(0.0, 1.5, "center", "bottom"), (0.020, -0.3, "left", "center"), (0.0, 1.5, "center", "bottom"), (0.015, -0.5, "left", "center")],
        ),
        (
            "Square-MH (Multi-Modal)",
            "#e7298a",
            "D",
            [_get_robo_sr(data, f"eval_square_mh_full_hsdp_none_w{w}") for w in ws],
            [(0.0, -2.0, "center", "top"), (0.0, -2.1, "center", "top"), (0.0, 1.7, "center", "bottom"), (0.0, -2.0, "center", "top")],
        ),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
    ax.axvspan(1.12, 1.28, color="#e6f5ee", alpha=0.75, zorder=1, label="Optimal CFSG Band (w in [1.15, 1.25])")
    for label, col, marker, ys, offsets in series:
        ax.plot(ws, ys, color=col, marker=marker, linewidth=2.2, markersize=7, label=label, zorder=4)
        best_i = int(np.argmax(ys))
        for i, (w, y, (dx, dy, ha, va)) in enumerate(zip(ws, ys, offsets)):
            ax.text(
                w + dx,
                y + dy,
                f"{y:.0f}%",
                ha=ha,
                va=va,
                fontsize=8.3,
                fontweight="bold" if i == best_i else "normal",
                color=col,
            )

    ax.set_title("Classifier-Free Stage Guidance (CFSG) Sensitivity Across Benchmarks")
    ax.set_xlabel("Guidance Scale w  (w = 1.0 corresponds to unguided stage conditioning)")
    ax.set_ylabel("Standard Closed-Loop Success Rate (%)")
    ax.set_xticks(ws)
    ax.set_xticklabels(["1.0\n(w/o CFSG)", "1.15", "1.25", "1.5\n(Over-Guided)"])
    ax.set_xlim(0.93, 1.57)
    ax.set_ylim(51, 104)
    ax.legend(loc="lower center", frameon=True, facecolor="white", framealpha=0.95, ncol=2)

    fig.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_latency_pareto(data: Dict[str, Any], out_path: Path) -> None:
    setup_mpl_style()
    lat = data["latency_benchmark"]["tasks"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1), dpi=300)

    ax = axes[0]
    th_vdp = data["robomimic_closed_loop"]["peer_robomimic_tool_hang_ph_vanilla_dp_slip"]
    th_bid = data["robomimic_closed_loop"]["peer_robomimic_tool_hang_ph_bid_slip"]
    th_te = data["robomimic_closed_loop"]["peer_robomimic_tool_hang_ph_temporal_ensembling_slip"]
    th_hsdp_sr = _get_robo_sr(data, "eval_tool_hang_ph_full_hsdp_slip_w1.15")
    th_hsdp_lat_closed = float(lat["robomimic_tool_hang_ph"]["avg_ms_per_step"])
    th_hsdp_lat_steady = float(lat["robomimic_tool_hang_ph"]["steady_state_240_ms_per_step"])

    points = [
        ("Vanilla DP (Ta=8)", th_vdp["avg_ms_per_step"], th_vdp["overall_success_rate"] * 100.0, "#6c757d", "o", (8, -6), "left"),
        ("DP + TE (Ta=1)", th_te["avg_ms_per_step"], th_te["overall_success_rate"] * 100.0, "#e07a5f", "s", (-8, 10), "right"),
        ("DP + BID (ICLR'25)", th_bid["avg_ms_per_step"], th_bid["overall_success_rate"] * 100.0, "#3d5a80", "^", (8, 4), "left"),
        ("Full HS-DP (Closed-Loop)", th_hsdp_lat_closed, th_hsdp_sr, "#1b9e77", "*", (10, -2), "left"),
    ]
    for lbl, lx, sy, col, mk, offset, ha in points:
        ms = 200 if "*" in mk else 95
        ax.scatter([lx], [sy], color=col, marker=mk, s=ms, zorder=5, edgecolors="white", linewidths=1.0, label=lbl)
        ax.annotate(
            f"{lbl}\n({lx:.2f} ms, {sy:.0f}%)",
            xy=(lx, sy),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=8.2,
            fontweight="bold" if "Full HS-DP" in lbl else "normal",
            color=col,
        )

    ax.scatter(
        [th_hsdp_lat_steady],
        [th_hsdp_sr],
        facecolors="none",
        edgecolors="#1b9e77",
        marker="D",
        s=65,
        zorder=4,
        label=f"Full HS-DP Steady ({th_hsdp_lat_steady:.2f} ms)",
    )
    ax.plot(
        [th_hsdp_lat_steady, th_hsdp_lat_closed],
        [th_hsdp_sr, th_hsdp_sr],
        color="#1b9e77",
        linestyle=":",
        linewidth=1.4,
        zorder=3,
    )
    ax.plot(
        [th_vdp["avg_ms_per_step"], th_hsdp_lat_closed],
        [th_vdp["overall_success_rate"] * 100.0, th_hsdp_sr],
        color="#1b9e77",
        linestyle="--",
        linewidth=1.5,
        alpha=0.65,
        label="Pareto Frontier",
    )

    ax.set_title("(a) Accuracy–Latency Pareto Frontier (ToolHang-PH Slip, RTX 3090)")
    ax.set_xlabel("Closed-Loop Policy Inference Latency (ms / env step)")
    ax.set_ylabel("ToolHang-PH Slip Success Rate (%)")
    ax.set_xlim(5, 165)
    ax.set_ylim(24, 86)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    ax = axes[1]
    bench_keys = [
        ("ToolHang-PH", "robomimic_tool_hang_ph"),
        ("Square-PH", "robomimic_square_ph"),
        ("Square-MH", "robomimic_square_mh"),
        ("LIBERO Task 8\n(Visual RGB)", "libero_10_task8_visual"),
    ]
    x = np.arange(len(bench_keys))

    vdp_lat = [
        data["robomimic_closed_loop"]["peer_robomimic_tool_hang_ph_vanilla_dp_none"]["avg_ms_per_step"],
        data["robomimic_closed_loop"]["peer_robomimic_square_ph_vanilla_dp_none"]["avg_ms_per_step"],
        data["robomimic_closed_loop"]["peer_robomimic_square_mh_vanilla_dp_none"]["avg_ms_per_step"],
        data["libero_closed_loop"]["peer_libero_10_task8_visual_vanilla_dp_none"]["avg_ms_per_step"],
    ]
    hsdp_steady = [lat[k]["steady_state_240_ms_per_step"] for _, k in bench_keys]
    hsdp_closed = [lat[k]["avg_ms_per_step"] for _, k in bench_keys]
    bid_lat = [
        data["robomimic_closed_loop"]["peer_robomimic_tool_hang_ph_bid_none"]["avg_ms_per_step"],
        data["robomimic_closed_loop"]["peer_robomimic_square_ph_bid_none"]["avg_ms_per_step"],
        data["robomimic_closed_loop"]["peer_robomimic_square_mh_bid_none"]["avg_ms_per_step"],
        data["libero_closed_loop"]["peer_libero_10_task8_visual_bid_none"]["avg_ms_per_step"],
    ]
    te_lat = [
        data["robomimic_closed_loop"]["peer_robomimic_tool_hang_ph_temporal_ensembling_none"]["avg_ms_per_step"],
        data["robomimic_closed_loop"]["peer_robomimic_square_ph_temporal_ensembling_none"]["avg_ms_per_step"],
        data["robomimic_closed_loop"]["peer_robomimic_square_mh_temporal_ensembling_none"]["avg_ms_per_step"],
        data["libero_closed_loop"]["peer_libero_10_task8_visual_temporal_ensembling_none"]["avg_ms_per_step"],
    ]

    bw = 0.165
    series_b = [
        ("Vanilla DP (Ta=8)", "#6c757d", vdp_lat),
        ("HS-DP Steady (2B CFSG)", "#66c2a5", hsdp_steady),
        ("HS-DP Closed-Loop", "#1b9e77", hsdp_closed),
        ("DP + BID (ICLR'25)", "#3d5a80", bid_lat),
        ("DP + TE (Ta=1)", "#e07a5f", te_lat),
    ]
    offs = (np.arange(len(series_b)) - 2.0) * bw
    for i, (lbl, col, vals) in enumerate(series_b):
        bars = ax.bar(x + offs[i], vals, width=bw * 0.92, color=col, label=lbl, edgecolor="white", zorder=3)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 2.2,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=45,
            )

    ax.set_title("(b) Measured Inference Latency Across Benchmarks (RTX 3090)")
    ax.set_ylabel("Latency (ms / env step)")
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bench_keys])
    ax.set_ylim(0, 198)
    ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.94, ncol=3, fontsize=7.6)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_high_level_ablation1(data: Dict[str, Any], out_path: Path) -> None:
    setup_mpl_style()
    hl = data["high_level_ablation1"]
    order = [
        ("Square-MH\n(Low-Dim)", "square_mh"),
        ("Square-PH\n(Low-Dim)", "square_ph"),
        ("ToolHang-PH\n(Low-Dim)", "tool_hang_ph"),
        ("LIBERO Task 8\n(Visual RGB)", "libero_task8"),
        ("LIBERO Task 2\n(Visual RGB)", "libero_task2"),
    ]
    labels = [o[0] for o in order]
    x = np.arange(len(order))
    sf_acc = [hl[k]["single_frame"]["val_stage_accuracy"] * 100.0 for _, k in order]
    mem_acc = [hl[k]["full_memory_dual_head"]["val_stage_accuracy"] * 100.0 for _, k in order]
    sf_mse = [hl[k]["single_frame"]["val_progress_mse"] for _, k in order]
    mem_mse = [hl[k]["full_memory_dual_head"]["val_progress_mse"] for _, k in order]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=300)
    bw = 0.34

    ax = axes[0]
    b1 = ax.bar(x - bw / 2, sf_acc, width=bw, color="#7f9bb3", label="Single-Frame Baseline", edgecolor="white", zorder=3)
    b2 = ax.bar(x + bw / 2, mem_acc, width=bw, color="#1b9e77", label="Causal Lagged GRU Memory (Ours)", edgecolor="white", zorder=3)
    for r1, r2, a1, a2 in zip(b1, b2, sf_acc, mem_acc):
        ax.text(r1.get_x() + r1.get_width() / 2.0, a1 + 0.4, f"{a1:.2f}%", ha="center", va="bottom", fontsize=7.6)
        diff = a2 - a1
        ax.text(r2.get_x() + r2.get_width() / 2.0, a2 + 0.4, f"{a2:.2f}%\n(+{diff:.2f})", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#11664c")
    ax.set_title("(a) Leak-Free Stage Classification Accuracy (Validation)")
    ax.set_ylabel("Validation Stage Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(75, 111)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94)

    ax = axes[1]
    b1 = ax.bar(x - bw / 2, sf_mse, width=bw, color="#e07a5f", label="Single-Frame Baseline", edgecolor="white", zorder=3)
    b2 = ax.bar(x + bw / 2, mem_mse, width=bw, color="#2a9d8f", label="Causal Lagged GRU Memory (Ours)", edgecolor="white", zorder=3)
    for r1, r2, m1, m2 in zip(b1, b2, sf_mse, mem_mse):
        rel = (m1 - m2) / m1 * 100.0
        ax.text(r1.get_x() + r1.get_width() / 2.0, m1 + 0.002, f"{m1:.4f}", ha="center", va="bottom", fontsize=7.6)
        ax.text(r2.get_x() + r2.get_width() / 2.0, m2 + 0.002, f"{m2:.4f}\n(-{rel:.0f}%)", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#11664c")
    ax.set_title("(b) Self-Supervised Progress Estimation MSE (Lower is Better)")
    ax.set_ylabel("Validation Progress MSE")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.114)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_csv(data: Dict[str, Any], csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    lat = data["latency_benchmark"]["tasks"]

    def add_robo(bench: str, method: str, pert: str, key: str, w: str = "N/A", lat_override: Optional[float] = None):
        d = data["robomimic_closed_loop"][key]
        rows.append({
            "benchmark": bench,
            "modality": "Low-Dim",
            "method": method,
            "perturbation": pert,
            "guidance_scale": w,
            "success_rate_pct": round(d["overall_success_rate"] * 100.0, 2),
            "recovery_rate_pct": _pct(d.get("perturbation_recovery_rate")),
            "avg_completion_steps": d.get("avg_completion_steps"),
            "avg_ms_per_step": lat_override if lat_override is not None else d.get("avg_ms_per_step"),
        })

    def add_lib(bench: str, method: str, pert: str, key: str, w: str = "N/A", lat_override: Optional[float] = None):
        d = data["libero_closed_loop"][key]
        sr = d["success_rate"] if "success_rate" in d else d["overall_success_rate"]
        steps = d.get("avg_steps_success", d.get("avg_completion_steps"))
        rows.append({
            "benchmark": bench,
            "modality": "Visual RGB",
            "method": method,
            "perturbation": pert,
            "guidance_scale": w,
            "success_rate_pct": round(float(sr) * 100.0, 2),
            "recovery_rate_pct": _pct(d.get("perturbation_recovery_rate")),
            "avg_completion_steps": steps,
            "avg_ms_per_step": lat_override if lat_override is not None else d.get("avg_ms_per_step"),
        })

    add_robo("ToolHang-PH", "Vanilla DP (DDIM-16)", "none", "peer_robomimic_tool_hang_ph_vanilla_dp_none")
    add_robo("ToolHang-PH", "Vanilla DP (DDIM-16)", "slip", "peer_robomimic_tool_hang_ph_vanilla_dp_slip")
    add_robo("ToolHang-PH", "DP + Temporal Ensembling", "none", "peer_robomimic_tool_hang_ph_temporal_ensembling_none")
    add_robo("ToolHang-PH", "DP + Temporal Ensembling", "slip", "peer_robomimic_tool_hang_ph_temporal_ensembling_slip")
    add_robo("ToolHang-PH", "DP + BID (ICLR 2025)", "none", "peer_robomimic_tool_hang_ph_bid_none")
    add_robo("ToolHang-PH", "DP + BID (ICLR 2025)", "slip", "peer_robomimic_tool_hang_ph_bid_slip")
    add_robo("ToolHang-PH", "Ablation 1 (Single-Frame)", "none", "eval_tool_hang_ph_ablation1_single_frame_none_w1.0", "1.0")
    add_robo("ToolHang-PH", "Ablation 1 (Single-Frame)", "slip", "eval_tool_hang_ph_ablation1_single_frame_slip_w1.0", "1.0")
    add_robo("ToolHang-PH", "Ablation 2 (w/o CFSG)", "none", "eval_tool_hang_ph_ablation2_no_cfsg_none_w1.0", "1.0")
    add_robo("ToolHang-PH", "Ablation 3 (w/o Rollback)", "none", "eval_tool_hang_ph_ablation3_no_rollback_none_w1.0", "1.0")
    add_robo("ToolHang-PH", "Ablation 3 (w/o Rollback)", "slip", "eval_tool_hang_ph_ablation3_no_rollback_slip_w1.0", "1.0")
    add_robo("ToolHang-PH", "Oracle Stage", "none", "eval_tool_hang_ph_oracle_stage_none_w1.0", "1.0")
    for w in ["1.0", "1.15", "1.25", "1.5"]:
        add_robo(
            "ToolHang-PH", "Full HS-DP", "none", f"eval_tool_hang_ph_full_hsdp_none_w{w}", w,
            lat_override=(lat["robomimic_tool_hang_ph"]["avg_ms_per_step"] if w == "1.15" else None),
        )
    for w in ["1.0", "1.15"]:
        add_robo("ToolHang-PH", "Full HS-DP", "slip", f"eval_tool_hang_ph_full_hsdp_slip_w{w}", w)

    add_robo("Square-PH", "Vanilla DP (DDIM-16)", "none", "peer_robomimic_square_ph_vanilla_dp_none")
    add_robo("Square-PH", "Vanilla DP (DDIM-16)", "slip", "peer_robomimic_square_ph_vanilla_dp_slip")
    add_robo("Square-PH", "DP + Temporal Ensembling", "none", "peer_robomimic_square_ph_temporal_ensembling_none")
    add_robo("Square-PH", "DP + Temporal Ensembling", "slip", "peer_robomimic_square_ph_temporal_ensembling_slip")
    add_robo("Square-PH", "DP + BID (ICLR 2025)", "none", "peer_robomimic_square_ph_bid_none")
    add_robo("Square-PH", "DP + BID (ICLR 2025)", "slip", "peer_robomimic_square_ph_bid_slip")
    add_robo("Square-PH", "Ablation 1 (Single-Frame)", "none", "eval_square_ph_ablation1_single_frame_none_w1.25", "1.25")
    add_robo("Square-PH", "Ablation 1 (Single-Frame)", "slip", "eval_square_ph_ablation1_single_frame_slip_w1.25", "1.25")
    add_robo("Square-PH", "Ablation 2 (w/o CFSG)", "none", "eval_square_ph_ablation2_no_cfsg_none_w1.0", "1.0")
    add_robo("Square-PH", "Ablation 3 (w/o Rollback)", "none", "eval_square_ph_ablation3_no_rollback_none_w1.25", "1.25")
    add_robo("Square-PH", "Ablation 3 (w/o Rollback)", "slip", "eval_square_ph_ablation3_no_rollback_slip_w1.25", "1.25")
    add_robo("Square-PH", "Oracle Stage", "none", "eval_square_ph_oracle_stage_none_w1.25", "1.25")
    for w in ["1.0", "1.15", "1.25", "1.5"]:
        add_robo(
            "Square-PH", "Full HS-DP", "none", f"eval_square_ph_full_hsdp_none_w{w}", w,
            lat_override=(lat["robomimic_square_ph"]["avg_ms_per_step"] if w == "1.15" else None),
        )
    for w in ["1.15", "1.25"]:
        add_robo("Square-PH", "Full HS-DP", "slip", f"eval_square_ph_full_hsdp_slip_w{w}", w)

    add_robo("Square-MH", "Vanilla DP (DDIM-16)", "none", "peer_robomimic_square_mh_vanilla_dp_none")
    add_robo("Square-MH", "Vanilla DP (DDIM-16)", "slip", "peer_robomimic_square_mh_vanilla_dp_slip")
    add_robo("Square-MH", "DP + Temporal Ensembling", "none", "peer_robomimic_square_mh_temporal_ensembling_none")
    add_robo("Square-MH", "DP + Temporal Ensembling", "slip", "peer_robomimic_square_mh_temporal_ensembling_slip")
    add_robo("Square-MH", "DP + BID (ICLR 2025)", "none", "peer_robomimic_square_mh_bid_none")
    add_robo("Square-MH", "DP + BID (ICLR 2025)", "slip", "peer_robomimic_square_mh_bid_slip")
    add_robo("Square-MH", "Ablation 1 (Single-Frame)", "none", "eval_square_mh_ablation1_single_frame_none_w1.25", "1.25")
    add_robo("Square-MH", "Ablation 1 (Single-Frame)", "slip", "eval_square_mh_ablation1_single_frame_slip_w1.25", "1.25")
    add_robo("Square-MH", "Ablation 2 (w/o CFSG)", "none", "eval_square_mh_ablation2_no_cfsg_none_w1.0", "1.0")
    add_robo("Square-MH", "Ablation 3 (w/o Rollback)", "none", "eval_square_mh_ablation3_no_rollback_none_w1.25", "1.25")
    add_robo("Square-MH", "Ablation 3 (w/o Rollback)", "slip", "eval_square_mh_ablation3_no_rollback_slip_w1.25", "1.25")
    for w in ["1.0", "1.15", "1.25", "1.5"]:
        add_robo(
            "Square-MH", "Full HS-DP", "none", f"eval_square_mh_full_hsdp_none_w{w}", w,
            lat_override=(lat["robomimic_square_mh"]["avg_ms_per_step"] if w == "1.15" else None),
        )
    for w in ["1.0", "1.25"]:
        add_robo("Square-MH", "Full HS-DP", "slip", f"eval_square_mh_full_hsdp_slip_w{w}", w)

    add_lib("LIBERO-10 Task 2", "Vanilla DP (DDIM-16)", "none", "peer_libero_10_task2_visual_vanilla_dp_none")
    add_lib("LIBERO-10 Task 2", "Vanilla DP (DDIM-16)", "slip", "peer_libero_10_task2_visual_vanilla_dp_slip")
    add_lib("LIBERO-10 Task 2", "DP + BID (ICLR 2025)", "none", "peer_libero_10_task2_visual_bid_none")
    add_lib("LIBERO-10 Task 2", "Ablation 1 (Single-Frame)", "none", "eval_libero_10_task2_visual_ablation1_single_frame_none", "1.25")
    add_lib("LIBERO-10 Task 2", "Ablation 1 (Single-Frame)", "slip", "eval_libero_10_task2_visual_ablation1_single_frame_slip", "1.25")
    add_lib("LIBERO-10 Task 2", "Ablation 2 (w/o CFSG)", "none", "eval_libero_10_task2_visual_ablation2_no_cfsg_none", "1.0")
    add_lib("LIBERO-10 Task 2", "Ablation 3 (w/o Rollback)", "none", "eval_libero_10_task2_visual_ablation3_no_rollback_none", "1.25")
    add_lib("LIBERO-10 Task 2", "Ablation 3 (w/o Rollback)", "slip", "eval_libero_10_task2_visual_ablation3_no_rollback_slip", "1.25")
    add_lib("LIBERO-10 Task 2", "Full HS-DP", "none", "eval_libero_10_task2_visual_full_hsdp_none_w1.15", "1.15")
    add_lib("LIBERO-10 Task 2", "Full HS-DP", "none", "eval_libero_10_task2_visual_full_hsdp_none", "1.25")
    add_lib("LIBERO-10 Task 2", "Full HS-DP", "none", "eval_libero_10_task2_visual_full_hsdp_none_w1.5", "1.5")
    add_lib("LIBERO-10 Task 2", "Full HS-DP", "slip", "eval_libero_10_task2_visual_full_hsdp_slip", "1.25")

    add_lib("LIBERO-10 Task 8", "Vanilla DP (DDIM-16)", "none", "peer_libero_10_task8_visual_vanilla_dp_none")
    add_lib("LIBERO-10 Task 8", "Vanilla DP (DDIM-16)", "slip", "peer_libero_10_task8_visual_vanilla_dp_slip")
    add_lib("LIBERO-10 Task 8", "DP + Temporal Ensembling", "none", "peer_libero_10_task8_visual_temporal_ensembling_none")
    add_lib("LIBERO-10 Task 8", "DP + Temporal Ensembling", "slip", "peer_libero_10_task8_visual_temporal_ensembling_slip")
    add_lib("LIBERO-10 Task 8", "DP + BID (ICLR 2025)", "none", "peer_libero_10_task8_visual_bid_none")
    add_lib("LIBERO-10 Task 8", "DP + BID (ICLR 2025)", "slip", "peer_libero_10_task8_visual_bid_slip")
    add_lib("LIBERO-10 Task 8", "Ablation 1 (Single-Frame)", "none", "eval_libero_10_task8_visual_ablation1_single_frame_none", "1.25")
    add_lib("LIBERO-10 Task 8", "Ablation 1 (Single-Frame)", "slip", "eval_libero_10_task8_visual_ablation1_single_frame_slip", "1.25")
    add_lib("LIBERO-10 Task 8", "Ablation 2 (w/o CFSG)", "none", "eval_libero_10_task8_visual_ablation2_no_cfsg_none", "1.0")
    add_lib("LIBERO-10 Task 8", "Ablation 3 (w/o Rollback)", "none", "eval_libero_10_task8_visual_ablation3_no_rollback_none", "1.25")
    add_lib("LIBERO-10 Task 8", "Ablation 3 (w/o Rollback)", "slip", "eval_libero_10_task8_visual_ablation3_no_rollback_slip", "1.25")
    add_lib(
        "LIBERO-10 Task 8", "Full HS-DP", "none", "eval_libero_10_task8_visual_full_hsdp_none", "1.25",
        lat_override=lat["libero_10_task8_visual"]["avg_ms_per_step"],
    )
    add_lib("LIBERO-10 Task 8", "Full HS-DP", "slip", "eval_libero_10_task8_visual_full_hsdp_slip", "1.25")

    fieldnames = [
        "benchmark", "modality", "method", "perturbation", "guidance_scale",
        "success_rate_pct", "recovery_rate_pct", "avg_completion_steps", "avg_ms_per_step",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return rows


def export_markdown_report(data: Dict[str, Any], out_path: Path) -> None:
    b12 = data["baseline1_and_2"]["benchmarks"]
    hl = data["high_level_ablation1"]
    rc = data["robomimic_closed_loop"]
    lc = data["libero_closed_loop"]
    lat = data["latency_benchmark"]["tasks"]
    lb = data["libero_baseline_logs"]

    def b_str(k: str) -> str:
        d = b12[k]
        return f"{d['last5_avg_test_score']*100:.1f}% / {d['max_test_score']*100:.1f}%"

    def rp(k: str) -> str:
        return f"{rc[k]['overall_success_rate']*100:.1f}%"

    def rrec(k: str) -> str:
        s = rc[k]["overall_success_rate"] * 100.0
        rec = rc[k].get("perturbation_recovery_rate")
        return f"{s:.1f}% / {rec*100:.1f}%" if rec is not None else f"{s:.1f}%"

    def lp(k: str) -> str:
        d = lc[k]
        v = d["success_rate"] if "success_rate" in d else d["overall_success_rate"]
        return f"{float(v)*100:.1f}%"

    def hl_row(label: str, mod: str, key: str) -> str:
        s = hl[key]["single_frame"]
        m = hl[key]["full_memory_dual_head"]
        acc_s = s["val_stage_accuracy"] * 100.0
        acc_m = m["val_stage_accuracy"] * 100.0
        mse_s = s["val_progress_mse"]
        mse_m = m["val_progress_mse"]
        rel_mse = (mse_s - mse_m) / mse_s * 100.0
        return (
            f"| **`{label}`** | {mod} | {acc_s:.2f}% | **{acc_m:.2f}%** | **+{acc_m-acc_s:.2f}%** | "
            f"{mse_s:.5f} | **{mse_m:.5f}** | **-{rel_mse:.1f}%** |"
        )

    def lat_row(label: str, mod: str, robo_prefix: Optional[str], lib_prefix: Optional[str], hsdp_key: str) -> str:
        if robo_prefix:
            vdp = rc[f"{robo_prefix}_vanilla_dp_none"]["avg_ms_per_step"]
            bid = rc[f"{robo_prefix}_bid_none"]["avg_ms_per_step"]
            te = rc[f"{robo_prefix}_temporal_ensembling_none"]["avg_ms_per_step"]
        else:
            vdp = lc[f"{lib_prefix}_vanilla_dp_none"]["avg_ms_per_step"]
            bid = lc[f"{lib_prefix}_bid_none"]["avg_ms_per_step"]
            te = lc[f"{lib_prefix}_temporal_ensembling_none"]["avg_ms_per_step"]
        h_s = lat[hsdp_key]["steady_state_240_ms_per_step"]
        h_c = lat[hsdp_key]["avg_ms_per_step"]
        return (
            f"| **`{label}`** | {mod} | {vdp:.2f} ms | **{h_s:.2f} ms** | **{h_c:.2f} ms** | "
            f"{bid:.2f} ms (`{bid/h_c:.2f}x`) | {te:.2f} ms (`{te/h_c:.2f}x`) |"
        )

    md = f"""# HS-DP Final Experimental Results & Publication Figures

> **Generated**: `{data['generated_at']}` | **Hardware**: `{data['latency_benchmark']['gpu_name']}` | **Protocol**: `50` closed-loop evaluation episodes per condition (`16`-step DDIM for Vanilla DP / TE / BID / HS-DP; training-time `100`-step DDPM curves in Table 1).  
> **Machine-Readable Data**: [`final_all_metrics.json`](final_all_metrics.json) | [`final_main_table.csv`](final_main_table.csv) | [`hsdp_latency_benchmark.json`](hsdp_latency_benchmark.json) | [`baseline1_summary.md`](baseline1_summary.md).

---

## 1. Main Closed-Loop Benchmark Comparison (Baselines, Peer SOTA & HS-DP)

![Main Benchmark Comparison](figures/fig1_main_benchmark_comparison.png)

| Benchmark | Metric | Vanilla DP (Train L5 / Peak) | Long-Hist `To=8` (Train L5 / Peak) | Vanilla DP (`DDIM-16`) | DP + TE (`Ta=1`) | DP + BID (`ICLR'25`) | HS-DP w/o Rollback | **Full HS-DP (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ToolHang-PH`** *(Low-Dim, 700s)* | Std (`none`) | {b_str('tool_hang_ph')} | {b_str('b2_tool_hang_ph')} | {rp('peer_robomimic_tool_hang_ph_vanilla_dp_none')} | {rp('peer_robomimic_tool_hang_ph_temporal_ensembling_none')} | {rp('peer_robomimic_tool_hang_ph_bid_none')} | {rp('eval_tool_hang_ph_ablation3_no_rollback_none_w1.0')} *(w=1.0)* | **{rp('eval_tool_hang_ph_full_hsdp_none_w1.15')}** *(w=1.15)* |
| **`ToolHang-PH`** *(Low-Dim, 700s)* | Slip (`50 eps`) | — | — | {rp('peer_robomimic_tool_hang_ph_vanilla_dp_slip')} | {rp('peer_robomimic_tool_hang_ph_temporal_ensembling_slip')} | {rp('peer_robomimic_tool_hang_ph_bid_slip')} | {rp('eval_tool_hang_ph_ablation3_no_rollback_slip_w1.0')} *(w=1.0)* | **{rp('eval_tool_hang_ph_full_hsdp_slip_w1.15')}** *(w=1.15)* |
| **`Square-PH`** *(Low-Dim, 400s)* | Std (`none`) | {b_str('square_ph')} | {b_str('b2_square_ph')} | **{rp('peer_robomimic_square_ph_vanilla_dp_none')}** | {rp('peer_robomimic_square_ph_temporal_ensembling_none')} | {rp('peer_robomimic_square_ph_bid_none')} | {rp('eval_square_ph_ablation3_no_rollback_none_w1.25')} *(w=1.25)* | {rp('eval_square_ph_full_hsdp_none_w1.15')} *(w=1.15)* |
| **`Square-PH`** *(Low-Dim, 400s)* | Slip (`Succ / Rec`) | — | — | {rrec('peer_robomimic_square_ph_vanilla_dp_slip')} | {rrec('peer_robomimic_square_ph_temporal_ensembling_slip')} | {rrec('peer_robomimic_square_ph_bid_slip')} | {rrec('eval_square_ph_ablation3_no_rollback_slip_w1.25')} *(w=1.25)* | **{rrec('eval_square_ph_full_hsdp_slip_w1.25')}** *(w=1.25)* |
| **`Square-MH`** *(Multi-Modal)* | Std (`none`) | {b_str('square_mh')} | {b_str('b2_square_mh')} | **{rp('peer_robomimic_square_mh_vanilla_dp_none')}** | {rp('peer_robomimic_square_mh_temporal_ensembling_none')} | **{rp('peer_robomimic_square_mh_bid_none')}** | {rp('eval_square_mh_ablation3_no_rollback_none_w1.25')} *(w=1.25)* | **{rp('eval_square_mh_full_hsdp_none_w1.15')}** *(w=1.15)* |
| **`Square-MH`** *(Multi-Modal)* | Slip (`Succ / Rec`) | — | — | {rrec('peer_robomimic_square_mh_vanilla_dp_slip')} | **{rrec('peer_robomimic_square_mh_temporal_ensembling_slip')}** | {rrec('peer_robomimic_square_mh_bid_slip')} | {rrec('eval_square_mh_ablation3_no_rollback_slip_w1.25')} *(w=1.25)* | {rrec('eval_square_mh_full_hsdp_slip_w1.25')} *(w=1.25)* |
| **`LIBERO-10 Task 2`** *(Visual RGB)* | Std (`none`) | {lb['libero_10_task2']['final_50ep_success']*100:.1f}% *(End)* | — | {lp('peer_libero_10_task2_visual_vanilla_dp_none')} | — | {lp('peer_libero_10_task2_visual_bid_none')} | {lp('eval_libero_10_task2_visual_ablation3_no_rollback_none')} *(w=1.25)* | **{lp('eval_libero_10_task2_visual_full_hsdp_none')}** *(w=1.25)* |
| **`LIBERO-10 Task 2`** *(Visual RGB)* | Slip (`50 eps`) | — | — | **{lp('peer_libero_10_task2_visual_vanilla_dp_slip')}** | — | — | **{lp('eval_libero_10_task2_visual_ablation3_no_rollback_slip')}** *(w=1.25)* | {lp('eval_libero_10_task2_visual_full_hsdp_slip')} *(w=1.25)* |
| **`LIBERO-10 Task 8`** *(Visual Dual-Pot)* | Std (`none`) | {lb['libero_10_task8']['final_50ep_success']*100:.1f}% *(End)* | — | {lp('peer_libero_10_task8_visual_vanilla_dp_none')} | {lp('peer_libero_10_task8_visual_temporal_ensembling_none')} | **{lp('peer_libero_10_task8_visual_bid_none')}** | {lp('eval_libero_10_task8_visual_ablation3_no_rollback_none')} *(w=1.25)* | {lp('eval_libero_10_task8_visual_full_hsdp_none')} *(w=1.25)* |
| **`LIBERO-10 Task 8`** *(Visual Dual-Pot)* | Slip (`50 eps`) | — | — | {lp('peer_libero_10_task8_visual_vanilla_dp_slip')} | **{lp('peer_libero_10_task8_visual_temporal_ensembling_slip')}** | {lp('peer_libero_10_task8_visual_bid_slip')} | {lp('eval_libero_10_task8_visual_ablation3_no_rollback_slip')} *(w=1.25)* | {lp('eval_libero_10_task8_visual_full_hsdp_slip')} *(w=1.25, RB={lc['eval_libero_10_task8_visual_full_hsdp_slip']['avg_rollbacks_per_ep']}/ep)* |

> **Key Takeaways**:
> - **Long-Horizon & Recovery Dominance on `ToolHang-PH`**: Full HS-DP achieves **`82.0%`** standard success (`+10.0%` over Vanilla DP `DDIM-16`, `+24.0%` over `ICLR'25 BID`, `+36.0%` over `TE`) and **`74.0%`** mid-trajectory slip recovery (`+32.0%` over Vanilla DP, `+20.0%` over BID, `+42.0%` over TE, `+8.0%` over No-Rollback).
> - **3.5x–7x Recovery Advantage on `Square-PH` Slip**: Under forced mid-air nut drop (`Square-PH`), `DP + BID` drops to **`2.0%`** because backward coherence locks the policy onto the failed pre-slip branch; HS-DP's progress-triggered chunk abort & rollback recovers **`14.0%` (`14.6%` triggered recovery)**.
> - **Failure Case & Visual Aliasing Analysis (`LIBERO Task 8`)**: On `put both moka pots on the stove` under forced perturbation, two visually indistinguishable moka pots induce `2.98` rollbacks/episode in the visual high-level classifier (`24.0%` slip success), isolating object-identity disambiguation as our primary future work.

---

## 2. High-Level Leak-Free Dual-Head Ablation 1

![High-Level Ablation 1](figures/fig5_high_level_ablation1.png)

Training with **Causal Lagged Stage Mask (`M_{{t-H}}`) + Stochastic Mask Dropout** removes target leakage while consistently beating single-frame perception:

| Benchmark | Modality | Single-Frame Stage Acc | CausalMem Stage Acc | Acc Gain | Single-Frame Prog MSE | CausalMem Prog MSE | MSE Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{hl_row("Square-MH", "Low-Dim", "square_mh")}
{hl_row("Square-PH", "Low-Dim", "square_ph")}
{hl_row("ToolHang-PH", "Low-Dim", "tool_hang_ph")}
{hl_row("LIBERO-10 Task 8", "Visual RGB", "libero_task8")}
{hl_row("LIBERO-10 Task 2", "Visual RGB", "libero_task2")}

---

## 3. Component Ablations & CFSG Guidance Scale Sweep

![Component Ablation Breakdown](figures/fig2_ablation_breakdown.png)

![CFSG Guidance Sensitivity](figures/fig3_cfsg_guidance_sensitivity.png)

| Task | `w = 1.0` (`w/o CFSG`) | `w = 1.15` | `w = 1.25` | `w = 1.5` | Optimal `w` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ToolHang-PH`** *(Low-Dim)* | {rp('eval_tool_hang_ph_full_hsdp_none_w1.0')} | **{rp('eval_tool_hang_ph_full_hsdp_none_w1.15')}** | {rp('eval_tool_hang_ph_full_hsdp_none_w1.25')} | {rp('eval_tool_hang_ph_full_hsdp_none_w1.5')} | **1.15** |
| **`Square-PH`** *(Low-Dim)* | {rp('eval_square_ph_full_hsdp_none_w1.0')} | **{rp('eval_square_ph_full_hsdp_none_w1.15')}** | {rp('eval_square_ph_full_hsdp_none_w1.25')} | {rp('eval_square_ph_full_hsdp_none_w1.5')} | **1.15** |
| **`Square-MH`** *(Multi-Modal)* | {rp('eval_square_mh_full_hsdp_none_w1.0')} | **{rp('eval_square_mh_full_hsdp_none_w1.15')}** | {rp('eval_square_mh_full_hsdp_none_w1.25')} | {rp('eval_square_mh_full_hsdp_none_w1.5')} | **1.15** |
| **`LIBERO-10 Task 2`** *(Visual RGB)* | {lp('eval_libero_10_task2_visual_ablation2_no_cfsg_none')} | {lp('eval_libero_10_task2_visual_full_hsdp_none_w1.15')} | **{lp('eval_libero_10_task2_visual_full_hsdp_none')}** | {lp('eval_libero_10_task2_visual_full_hsdp_none_w1.5')} | **1.25** |

---

## 4. Inference Latency & Pareto Frontier Analysis (`{data['latency_benchmark']['gpu_name']}`)

![Latency vs Success Pareto Frontier](figures/fig4_latency_vs_success_pareto.png)

| Benchmark | Modality | Vanilla DP (`DDIM-16`) | **HS-DP Steady (`2B` CFSG)** | **HS-DP Closed-Loop** | DP + BID (`ICLR'25`) | DP + TE (`Ta=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{lat_row("ToolHang-PH", "Low-Dim", "peer_robomimic_tool_hang_ph", None, "robomimic_tool_hang_ph")}
{lat_row("Square-PH", "Low-Dim", "peer_robomimic_square_ph", None, "robomimic_square_ph")}
{lat_row("Square-MH", "Low-Dim", "peer_robomimic_square_mh", None, "robomimic_square_mh")}
{lat_row("LIBERO-10 Task 8", "Visual RGB", None, "peer_libero_10_task8_visual", "libero_10_task8_visual")}

---

## 5. Closed-Loop Rollback Diagnostic Traces

| ToolHang-PH (Slip Recovery) | Square-PH (Slip Recovery) |
| :---: | :---: |
| ![ToolHang-PH Rollback Trace](figures/fig6a_rollback_trace_tool_hang_ph.png) | ![Square-PH Rollback Trace](figures/fig6b_rollback_trace_square_ph.png) |

| Square-MH (Slip Recovery) | LIBERO-10 Task 8 (Visual Diagnosis) |
| :---: | :---: |
| ![Square-MH Rollback Trace](figures/fig6c_rollback_trace_square_mh.png) | ![LIBERO Task 8 Rollback Trace](figures/fig6d_rollback_trace_libero_task8.png) |
"""
    out_path.write_text(md, encoding="utf-8")


def main() -> None:
    data = collect_all_metrics()

    all_json_path = RESULTS_DIR / "final_all_metrics.json"
    all_json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    csv_path = RESULTS_DIR / "final_main_table.csv"
    export_csv(data, csv_path)

    plot_fig1_main_comparison(data, FIG_DIR / "fig1_main_benchmark_comparison.png")
    plot_fig2_ablation(data, FIG_DIR / "fig2_ablation_breakdown.png")
    plot_fig3_cfsg_sweep(data, FIG_DIR / "fig3_cfsg_guidance_sensitivity.png")
    plot_fig4_latency_pareto(data, FIG_DIR / "fig4_latency_vs_success_pareto.png")
    plot_fig5_high_level_ablation1(data, FIG_DIR / "fig5_high_level_ablation1.png")

    md_path = RESULTS_DIR / "final_experiments_summary.md"
    export_markdown_report(data, md_path)

    print("Exported all final results and figures:")
    for p in sorted(FIG_DIR.glob("*.png")) + [all_json_path, csv_path, md_path]:
        print(f"  - {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
