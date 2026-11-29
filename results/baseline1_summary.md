# Baseline 1 (Vanilla Diffusion Policy) Experimental Results & Dataset Statistics

> **Evaluation Protocol**: Vanilla Diffusion Policy (DDPM, 1D Temporal U-Net, `To=2, Tp=16, Ta=8`, low-dim state observations), evaluated every `100` epochs across **`50` closed-loop MuJoCo 3.1.6 test episodes** (`Robosuite 1.4.1`, `Robomimic 0.4.0`).  
> **Machine-Readable Artifacts**: [`baseline1_eval_curves.csv`](baseline1_eval_curves.csv) | [`baseline1_metrics.json`](baseline1_metrics.json) | Regenerated via `python scripts/export_baseline1_results.py`.

![Baseline 1 Learning Curves](baseline1_learning_curves.png)

---

## 1. Baseline 1 Closed-Loop Benchmark Summary

| Benchmark | SLURM Job | Run Status | Max Success Rate (Best Ep) | Last-5 Avg | Last-3 Avg | Final Train Loss | Latest Val Loss | Latest Action MSE |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Can-MH`** | `1094446` | COMPLETED (1500/1500 ep, 10h12m) | **100.0%** (Ep 200, 300, 700, 800, ...) | **98.8%** | 98.0% | `0.0009` | `0.3501` | `0.0006` |
| **`Can-PH`** | `1094445` | COMPLETED (1500/1500 ep, 6h28m) | **98.0%** (Ep 100, 700, 1100, 1300, ...) | **97.2%** | 97.3% | `0.0006` | `0.3226` | `0.0000` |
| **`Square-PH`** | `1094423` | TIMEOUT@6h (1300/1500 ep, converged) | **88.0%** (Ep 1100) | **82.8%** | 83.3% | `0.0017` | `0.2623` | `0.0006` |
| **`Square-MH`** | `1094424` | TIMEOUT@6h (300/1500 ep, TITAN RTX; resumable) | **84.0%** (Ep 200) | **—** | — | `0.0106` | `0.1143` | `0.0237` |

### Key Scientific Takeaways for HS-DP
1. **Parity Verified**: `Can-PH (98.0%)`, `Can-MH (100.0%)`, and `Square-PH (88.0% max / 82.8% last-5 avg)` match published Diffusion Policy (Chi et al., RSS 2023) low-dim benchmarks, validating our modernized `MuJoCo 3.1.6 + Robosuite 1.4.1` stack.
2. **Primary Headroom on `Square` & Perturbation Recovery**: Standard low-dim `Can` is near ceiling (`97–99%`), whereas `Square-PH` averages **`82.8%`** and fluctuates down to **`70–78%`** even late in training due to cross-stage precision alignment aliasing. Together with **mid-trajectory slip/impulse perturbations** (`hs_dp/env/perturbation_wrapper.py`), `Square-PH/MH` forms the primary testbed for **HS-DP** (Stage-Conditioned CFSG + Progress-Triggered Chunk Abort & Rollback).
3. **Note on `Square-MH`**: Job `1094424` ran under an earlier 6-hour walltime limit on a slower TITAN RTX node and saved `latest.ckpt` at Epoch 300 (`84.0%` at Ep 200); it can be seamlessly resumed to Epoch 1500 (`training.resume=True`, 12h walltime).

---

## 2. Full Epoch-by-Epoch Closed-Loop Test Success Rate (`50` Episodes / Eval)

| Benchmark | Ep 0 | Ep 100 | Ep 200 | Ep 300 | Ep 400 | Ep 500 | Ep 600 | Ep 700 | Ep 800 | Ep 900 | Ep 1000 | Ep 1100 | Ep 1200 | Ep 1300 | Ep 1400 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Can-MH`** | 0% | 94% | **100%** | **100%** | 98% | 96% | 92% | **100%** | **100%** | 96% | **100%** | **100%** | 96% | **100%** | 98% |
| **`Can-PH`** | 0% | **98%** | 94% | 96% | 96% | 96% | 94% | **98%** | 94% | 94% | 96% | **98%** | 96% | **98%** | **98%** |
| **`Square-PH`** | 0% | 82% | 70% | 78% | 74% | 80% | 70% | 82% | 82% | 82% | 84% | **88%** | 78% | — | — |
| **`Square-MH`** | 0% | 76% | **84%** | — | — | — | — | — | — | — | — | — | — | — | — |

---

## 3. Annotated Multi-Stage Dataset Statistics (Contract 1 Verified)

Automatic 5-stage geometric segmentation (`scripts/annotate_stages.py`) written to `obs/stage_id` (`{0..4}`) and `obs/stage_progress` (`[0.0, 1.0]`):

| Dataset | Demos | Stage 0 (Approach) | Stage 1 (Align & Grasp) | Stage 2 (Lift & Transport) | Stage 3 (Precision Insert/Place) | Stage 4 (Release & Finish) | Total Frames |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Square-PH`** | 200 | 8,859 | 6,278 | 5,704 | 8,151 | 1,162 | 30,154 |
| **`Square-MH`** | 300 | 22,039 | 18,155 | 17,226 | 18,050 | 5,261 | 80,731 |
| **`Can-PH`** | 200 | 6,042 | 6,177 | 9,114 | 777 | 1,097 | 23,207 |
| **`Can-MH`** | 300 | 17,904 | 17,657 | 20,886 | 3,560 | 2,749 | 62,756 |
