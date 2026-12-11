#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
[Member D - Task D5]
Plots the Dual-Y-Axis Failure Recovery Trajectory Figure:
  - Left Y-axis : Predicted Intra-Stage Progress \hat{g}_t in [0, 1]
  - Right Y-axis: Active Task Stage s_t in {0, 1, 2, 3, 4}
  - Red dashed vertical markers at Slip Perturbation & Chunk Abort / Stage Rollback events.
"""
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np


def plot_episode_trace(trace_list, out_png: str, title: str = "HS-DP Progress-Triggered Chunk Abort & Stage Rollback"):
    steps = [d["step"] for d in trace_list]
    stages = [d["stage"] for d in trace_list]
    prog = [d["ema_progress"] for d in trace_list]
    events = [d["event"] for d in trace_list]

    fig, ax1 = plt.subplots(figsize=(10.5, 4.5), dpi=300)
    ax2 = ax1.twinx()

    l1, = ax1.plot(steps, prog, color="#2563EB", lw=2.2, label="Predicted Intra-Stage Progress $\\hat{g}_t \\in [0,1]$")
    l2, = ax2.step(steps, stages, where="post", color="#0D9488", lw=2.2, linestyle="-", label="Active Stage $s_t \\in \\{0..4\\}$")

    for d in trace_list:
        if d["event"].startswith("rollback"):
            ax1.axvline(d["step"], color="#DC2626", linestyle="--", lw=1.8, alpha=0.85)
            ax1.text(
                d["step"] + 1.5, 0.88,
                "Chunk Abort &\nStage Rollback\n($s \\to s-1$)",
                color="#B91C1C", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEE2E2", edgecolor="#DC2626", lw=1.0)
            )

    ax1.set_xlabel("Environment Step $t$", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Intra-Stage Progress $\\hat{g}_t$", color="#1D4ED8", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Task Stage $s_t$", color="#0F766E", fontsize=11, fontweight="bold")
    ax1.set_ylim(-0.05, 1.08)
    ax2.set_ylim(-0.3, 4.5)
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.set_yticklabels(["S0: Approach", "S1: Grasp", "S2: Transport", "S3: Insert", "S4: Release"])
    ax1.grid(True, linestyle=":", alpha=0.5)

    lines = [l1, l2]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", frameon=True, fontsize=9.5)
    plt.title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved rollback diagnostic plot to: {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace_json", required=True)
    parser.add_argument("--out_png", required=True)
    args = parser.parse_args()
    with open(args.trace_json) as f:
        data = json.load(f)
    plot_episode_trace(data, args.out_png)
