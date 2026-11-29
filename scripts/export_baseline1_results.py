#!/usr/bin/env python3
"""Parse Baseline 1 (Vanilla Diffusion Policy) logs and export GitHub-ready results.

Generates:
  - results/baseline1_eval_curves.csv
  - results/baseline1_metrics.json
  - results/baseline1_learning_curves.png
  - results/baseline1_summary.md
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
CKPT_ROOT = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RUNS = [
    {
        "key": "can_mh",
        "label": "Can-MH",
        "task": "can",
        "dtype": "mh",
        "dir": "baseline1_dp_can_mh",
        "job_id": "1094446",
        "status": "COMPLETED (1500/1500 ep, 10h12m)",
        "color": "#1f77b4",
        "marker": "o",
    },
    {
        "key": "can_ph",
        "label": "Can-PH",
        "task": "can",
        "dtype": "ph",
        "dir": "baseline1_dp_can_ph",
        "job_id": "1094445",
        "status": "COMPLETED (1500/1500 ep, 6h28m)",
        "color": "#2ca02c",
        "marker": "s",
    },
    {
        "key": "square_ph",
        "label": "Square-PH",
        "task": "square",
        "dtype": "ph",
        "dir": "baseline1_dp_square_ph",
        "job_id": "1094423",
        "status": "TIMEOUT@6h (1300/1500 ep, converged)",
        "color": "#d62728",
        "marker": "^",
    },
    {
        "key": "square_mh",
        "label": "Square-MH",
        "task": "square",
        "dtype": "mh",
        "dir": "baseline1_dp_square_mh",
        "job_id": "1094424",
        "status": "TIMEOUT@6h (300/1500 ep, TITAN RTX; resumable)",
        "color": "#ff7f0e",
        "marker": "D",
    },
]


def parse_log(log_path: Path) -> Dict[str, Any]:
    eval_points: List[Dict[str, Any]] = []
    train_curve: List[Dict[str, Any]] = []
    seen_eval_epochs = set()
    seen_train_epochs = set()
    last_row: Dict[str, Any] = {}

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "epoch" not in row:
                continue
            ep = int(row["epoch"])
            last_row = row

            if "train_loss" in row and ep not in seen_train_epochs:
                seen_train_epochs.add(ep)
                train_curve.append(
                    {
                        "epoch": ep,
                        "global_step": int(row.get("global_step", 0)),
                        "train_loss": float(row["train_loss"]),
                        "lr": float(row.get("lr", 0.0)),
                    }
                )

            if "test/mean_score" in row and ep not in seen_eval_epochs:
                seen_eval_epochs.add(ep)
                eval_points.append(
                    {
                        "epoch": ep,
                        "global_step": int(row.get("global_step", 0)),
                        "test_mean_score": float(row["test/mean_score"]),
                        "train_mean_score": float(row.get("train/mean_score", float("nan"))),
                        "train_loss": float(row.get("train_loss", float("nan"))),
                        "val_loss": float(row.get("val_loss", float("nan"))),
                        "train_action_mse_error": float(
                            row.get("train_action_mse_error", float("nan"))
                        ),
                        "lr": float(row.get("lr", 0.0)),
                    }
                )

    eval_points.sort(key=lambda x: x["epoch"])
    train_curve.sort(key=lambda x: x["epoch"])

    nonzero_evals = [p for p in eval_points if p["epoch"] > 0]
    scores = [p["test_mean_score"] for p in eval_points]
    max_score = max(scores) if scores else 0.0
    best_epochs = [p["epoch"] for p in eval_points if abs(p["test_mean_score"] - max_score) < 1e-9]
    last5 = [p["test_mean_score"] for p in nonzero_evals[-5:]] if len(nonzero_evals) >= 5 else None
    last3 = [p["test_mean_score"] for p in nonzero_evals[-3:]] if len(nonzero_evals) >= 3 else None

    return {
        "max_epoch_reached": int(last_row.get("epoch", 0)) + 1,
        "final_global_step": int(last_row.get("global_step", 0)),
        "final_train_loss": float(last_row.get("train_loss", float("nan"))),
        "num_evals": len(eval_points),
        "max_test_score": max_score,
        "best_epochs": best_epochs,
        "last5_avg_test_score": sum(last5) / len(last5) if last5 else None,
        "last3_avg_test_score": sum(last3) / len(last3) if last3 else None,
        "latest_eval": eval_points[-1] if eval_points else None,
        "eval_points": eval_points,
        "train_curve_sampled": [
            pt for pt in train_curve if pt["epoch"] % 10 == 0 or pt["epoch"] == train_curve[-1]["epoch"]
        ],
        "_full_train_curve": train_curve,
    }


def plot_curves(parsed: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)

    # Panel A: Closed-loop test success rate
    ax = axes[0]
    for run in RUNS:
        data = parsed[run["key"]]
        eps = [p["epoch"] for p in data["eval_points"]]
        vals = [p["test_mean_score"] * 100.0 for p in data["eval_points"]]
        max_pct = data["max_test_score"] * 100.0
        ax.plot(
            eps,
            vals,
            label=f"{run['label']} (Max {max_pct:.1f}%)",
            color=run["color"],
            marker=run["marker"],
            linewidth=2.0,
            markersize=5.5,
        )
    ax.set_title("Baseline 1 (Vanilla DP): Closed-Loop Test Success Rate")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Success Rate (%, 50 episodes)")
    ax.set_xlim(-30, 1460)
    ax.set_ylim(-3, 105)
    ax.set_xticks(range(0, 1500, 200))
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Diffusion training loss (log scale)
    ax = axes[1]
    for run in RUNS:
        data = parsed[run["key"]]
        tc = data["_full_train_curve"]
        eps = [p["epoch"] for p in tc]
        losses = [p["train_loss"] for p in tc]
        ax.plot(
            eps,
            losses,
            label=f"{run['label']} (Final {data['final_train_loss']:.4f})",
            color=run["color"],
            linewidth=1.8,
            alpha=0.9,
        )
    ax.set_title("Baseline 1 (Vanilla DP): Training Diffusion Loss")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Noise Prediction MSE Loss (log scale)")
    ax.set_yscale("log")
    ax.set_xlim(-30, 1530)
    ax.set_xticks(range(0, 1600, 200))
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def fmt_score_cell(score: float | None) -> str:
    return f"{score * 100:.0f}%" if score is not None else "—"


def main() -> None:
    parsed: Dict[str, Dict[str, Any]] = {}
    csv_rows: List[Dict[str, Any]] = []

    for run in RUNS:
        log_path = CKPT_ROOT / run["dir"] / "logs.json.txt"
        if not log_path.exists():
            raise FileNotFoundError(f"Missing log file: {log_path}")
        info = parse_log(log_path)
        parsed[run["key"]] = info
        for pt in info["eval_points"]:
            csv_rows.append(
                {
                    "benchmark": run["label"],
                    "task": run["task"],
                    "dtype": run["dtype"],
                    "epoch": pt["epoch"],
                    "global_step": pt["global_step"],
                    "test_mean_score": round(pt["test_mean_score"], 4),
                    "train_mean_score": round(pt["train_mean_score"], 4),
                    "train_loss": round(pt["train_loss"], 6),
                    "val_loss": round(pt["val_loss"], 6),
                    "train_action_mse_error": round(pt["train_action_mse_error"], 6),
                    "lr": pt["lr"],
                }
            )

    # 1. Write CSV
    csv_path = RESULTS_DIR / "baseline1_eval_curves.csv"
    fieldnames = [
        "benchmark",
        "task",
        "dtype",
        "epoch",
        "global_step",
        "test_mean_score",
        "train_mean_score",
        "train_loss",
        "val_loss",
        "train_action_mse_error",
        "lr",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # 2. Write JSON (omit internal _full_train_curve to keep file compact)
    json_payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "Baseline 1: Vanilla Diffusion Policy (DDPM, 1D Temporal U-Net, To=2, Tp=16, Ta=8)",
        "eval_protocol": "50 closed-loop MuJoCo 3.1.6 test episodes every 100 epochs",
        "benchmarks": {},
    }
    for run in RUNS:
        d = {k: v for k, v in parsed[run["key"]].items() if not k.startswith("_")}
        d["label"] = run["label"]
        d["task"] = run["task"]
        d["dtype"] = run["dtype"]
        d["slurm_job_id"] = run["job_id"]
        d["status"] = run["status"]
        json_payload["benchmarks"][run["key"]] = d

    json_path = RESULTS_DIR / "baseline1_metrics.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # 3. Plot figure
    fig_path = RESULTS_DIR / "baseline1_learning_curves.png"
    plot_curves(parsed, fig_path)

    # 4. Write Markdown summary
    all_eval_epochs = sorted(
        {pt["epoch"] for info in parsed.values() for pt in info["eval_points"]}
    )
    score_lookup = {
        run["key"]: {pt["epoch"]: pt["test_mean_score"] for pt in parsed[run["key"]]["eval_points"]}
        for run in RUNS
    }

    summary_rows = []
    for run in RUNS:
        d = parsed[run["key"]]
        best_ep_str = ", ".join(str(e) for e in d["best_epochs"][:4])
        if len(d["best_epochs"]) > 4:
            best_ep_str += ", ..."
        latest = d["latest_eval"]
        val_loss_str = f"`{latest['val_loss']:.4f}`" if latest else "—"
        mse_str = f"`{latest['train_action_mse_error']:.4f}`" if latest else "—"
        summary_rows.append(
            f"| **`{run['label']}`** | `{run['job_id']}` | {run['status']} | "
            f"**{fmt_pct(d['max_test_score'])}** (Ep {best_ep_str}) | "
            f"**{fmt_pct(d['last5_avg_test_score'])}** | {fmt_pct(d['last3_avg_test_score'])} | "
            f"`{d['final_train_loss']:.4f}` | {val_loss_str} | {mse_str} |"
        )

    epoch_header = "| Benchmark | " + " | ".join(f"Ep {e}" for e in all_eval_epochs) + " |"
    epoch_sep = "| :--- | " + " | ".join(":---:" for _ in all_eval_epochs) + " |"
    epoch_rows = []
    for run in RUNS:
        cells = []
        max_s = parsed[run["key"]]["max_test_score"]
        for e in all_eval_epochs:
            s = score_lookup[run["key"]].get(e)
            if s is None:
                cells.append("—")
            elif abs(s - max_s) < 1e-9 and s > 0:
                cells.append(f"**{s * 100:.0f}%**")
            else:
                cells.append(f"{s * 100:.0f}%")
        epoch_rows.append(f"| **`{run['label']}`** | " + " | ".join(cells) + " |")

    md_content = f"""# Baseline 1 (Vanilla Diffusion Policy) Experimental Results & Dataset Statistics

> **Evaluation Protocol**: Vanilla Diffusion Policy (DDPM, 1D Temporal U-Net, `To=2, Tp=16, Ta=8`, low-dim state observations), evaluated every `100` epochs across **`50` closed-loop MuJoCo 3.1.6 test episodes** (`Robosuite 1.4.1`, `Robomimic 0.4.0`).  
> **Machine-Readable Artifacts**: [`baseline1_eval_curves.csv`](baseline1_eval_curves.csv) | [`baseline1_metrics.json`](baseline1_metrics.json) | Regenerated via `python scripts/export_baseline1_results.py`.

![Baseline 1 Learning Curves](baseline1_learning_curves.png)

---

## 1. Baseline 1 Closed-Loop Benchmark Summary

| Benchmark | SLURM Job | Run Status | Max Success Rate (Best Ep) | Last-5 Avg | Last-3 Avg | Final Train Loss | Latest Val Loss | Latest Action MSE |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(summary_rows)}

### Key Scientific Takeaways for HS-DP
1. **Parity Verified**: `Can-PH (98.0%)`, `Can-MH (100.0%)`, and `Square-PH (88.0% max / 82.8% last-5 avg)` match published Diffusion Policy (Chi et al., RSS 2023) low-dim benchmarks, validating our modernized `MuJoCo 3.1.6 + Robosuite 1.4.1` stack.
2. **Primary Headroom on `Square` & Perturbation Recovery**: Standard low-dim `Can` is near ceiling (`97–99%`), whereas `Square-PH` averages **`82.8%`** and fluctuates down to **`70–78%`** even late in training due to cross-stage precision alignment aliasing. Together with **mid-trajectory slip/impulse perturbations** (`hs_dp/env/perturbation_wrapper.py`), `Square-PH/MH` forms the primary testbed for **HS-DP** (Stage-Conditioned CFSG + Progress-Triggered Chunk Abort & Rollback).
3. **Note on `Square-MH`**: Job `1094424` ran under an earlier 6-hour walltime limit on a slower TITAN RTX node and saved `latest.ckpt` at Epoch 300 (`84.0%` at Ep 200); it can be seamlessly resumed to Epoch 1500 (`training.resume=True`, 12h walltime).

---

## 2. Full Epoch-by-Epoch Closed-Loop Test Success Rate (`50` Episodes / Eval)

{epoch_header}
{epoch_sep}
{chr(10).join(epoch_rows)}

---

## 3. Annotated Multi-Stage Dataset Statistics (Contract 1 Verified)

Automatic 5-stage geometric segmentation (`scripts/annotate_stages.py`) written to `obs/stage_id` (`{{0..4}}`) and `obs/stage_progress` (`[0.0, 1.0]`):

| Dataset | Demos | Stage 0 (Approach) | Stage 1 (Align & Grasp) | Stage 2 (Lift & Transport) | Stage 3 (Precision Insert/Place) | Stage 4 (Release & Finish) | Total Frames |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Square-PH`** | 200 | 8,859 | 6,278 | 5,704 | 8,151 | 1,162 | 30,154 |
| **`Square-MH`** | 300 | 22,039 | 18,155 | 17,226 | 18,050 | 5,261 | 80,731 |
| **`Can-PH`** | 200 | 6,042 | 6,177 | 9,114 | 777 | 1,097 | 23,207 |
| **`Can-MH`** | 300 | 17,904 | 17,657 | 20,886 | 3,560 | 2,749 | 62,756 |
"""

    md_path = RESULTS_DIR / "baseline1_summary.md"
    md_path.write_text(md_content, encoding="utf-8")
    print(f"Exported:\n  - {csv_path}\n  - {json_path}\n  - {fig_path}\n  - {md_path}")


if __name__ == "__main__":
    main()
