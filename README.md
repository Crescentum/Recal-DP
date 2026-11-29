# HS-DP: Hierarchical Stage-Conditioned Diffusion Policy for Long-Horizon Robot Manipulation

CS290U Final Project — A hierarchical diffusion imitation learning framework combining:
1. **High-Level Memory-Augmented Stage & Self-Supervised Progress Predictor** (`hs_dp/models/high_level_stage_progress_net.py`)
2. **Low-Level Stage-Conditioned Diffusion Policy with Classifier-Free Stage Guidance (CFSG)** (`hs_dp/models/stage_conditioned_unet1d.py`, `hs_dp/policy/stage_dp_lowdim_policy.py`)
3. **Closed-Loop Progress-Triggered Action-Chunk Abort & Stage Rollback** (`hs_dp/controller/hierarchical_controller.py`, `hs_dp/env/perturbation_wrapper.py`)

![HS-DP Architecture](docs/HS-DP_Architecture_Diagram.png)

---

## Repository Structure (4-Member Modular Layout)

```text
.
├── activate_hsdp.sh                          # Portable environment & headless rendering activation script
├── requirements.txt                          # Verified Python 3.10 + MuJoCo 3.1.6 + Robosuite 1.4.1 deps
├── patches/
│   └── diffusion_policy_mujoco3_compat.patch # Clean patch adapting Diffusion Policy to MuJoCo 3.1 & Gym 0.23
├── hs_dp/
│   ├── models/
│   │   ├── stage_conditioned_unet1d.py       # [Member B] Stage Embedding (incl. null token) + FiLM 1D U-Net
│   │   └── high_level_stage_progress_net.py  # [Member C] H=10 Temporal GRU + Stage Mask + Progress Head
│   ├── policy/
│   │   └── stage_dp_lowdim_policy.py         # [Member B] Stage Dropout (p=0.1) + Batched DDIM CFSG Sampling
│   ├── env/
│   │   └── perturbation_wrapper.py           # [Member D] Mid-trajectory Slip & Impulse Perturbation Wrapper
│   ├── controller/
│   │   └── hierarchical_controller.py        # [Member D] Constrained FSM {s-1,s,s+1} + Chunk Abort & Rollback
│   ├── train_stage_dp.py                     # [Member B] Low-level Stage-DP training entry point
│   ├── train_high_level.py                   # [Member C] High-level & Ablation-1 Single-Frame trainer
│   ├── eval_hsdp_closed_loop.py              # [Member D] Unified closed-loop & perturbation evaluator
│   └── plot_rollback_diagnosis.py            # [Member D] Dual-Y-axis failure recovery visualization
├── scripts/
│   ├── setup_third_party.sh                  # Clones & patches diffusion_policy + robomimic v0.4.0
│   ├── download_datasets.py                  # Resumable hf-mirror Robomimic Square/Can downloader
│   ├── annotate_stages.py                    # [Member A] Zero-cost 5-stage & progress [0,1] HDF5 annotator
│   ├── export_baseline1_results.py           # Parses training logs into CSV, JSON, PNG & Markdown summary
│   ├── run_baseline1_single.sh               # [Member A] SLURM launcher for Vanilla DP baseline
│   └── sbatch_hsdp_template.sh               # SLURM job template
├── results/
│   ├── baseline1_summary.md                  # Full Baseline 1 benchmark tables & analysis
│   ├── baseline1_learning_curves.png         # Closed-loop success rate & training loss curves
│   ├── baseline1_eval_curves.csv             # Machine-readable epoch-by-epoch evaluation CSV
│   └── baseline1_metrics.json                # Structured benchmark summary & curves JSON
└── docs/                                     # Project blueprint (.docx), proposal (.pptx), and figures
```

---

## Quick Start

### 1. Environment Setup
```bash
conda create -n hsdp python=3.10 -y && conda activate hsdp
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
bash scripts/setup_third_party.sh
```
On the SIST SLURM cluster (`10.15.88.104`), simply run:
```bash
source activate_hsdp.sh
```

### 2. Download & Auto-Annotate Datasets (Robomimic `Square` & `Can`, PH/MH)
```bash
python scripts/download_datasets.py --tasks square can --dtypes ph mh
python scripts/annotate_stages.py --input data/robomimic/datasets/square/ph/low_dim.hdf5 --task square
python scripts/annotate_stages.py --input data/robomimic/datasets/square/mh/low_dim.hdf5 --task square
python scripts/annotate_stages.py --input data/robomimic/datasets/can/ph/low_dim.hdf5 --task can
python scripts/annotate_stages.py --input data/robomimic/datasets/can/mh/low_dim.hdf5 --task can
```

### 3. Training & Closed-Loop Evaluation
```bash
# Baseline 1: Vanilla Diffusion Policy (SLURM)
sbatch --job-name=b1_sq_ph scripts/run_baseline1_single.sh square ph

# High-Level Dual-Head Network + Ablation 1 (Single-Frame Classifier)
python hs_dp/train_high_level.py --task square --dtype ph

# Low-Level Stage-Conditioned Diffusion Policy (with CFSG Dropout)
python hs_dp/train_stage_dp.py --task square --dtype ph

# Closed-Loop Evaluation under Standard or Slip Perturbation
python hs_dp/eval_hsdp_closed_loop.py --task square --dtype ph --variant full_hsdp --perturbation slip --guidance_scale 1.5
```

---

## Baseline 1 Results (Vanilla Diffusion Policy)

Full epoch-by-epoch logs, CSV/JSON metrics, and analysis are in [`results/baseline1_summary.md`](results/baseline1_summary.md).

![Baseline 1 Learning Curves](results/baseline1_learning_curves.png)

| Benchmark | Progress | Max Success Rate (50-Ep) | Last-5 Eval Avg | Status |
| :--- | :---: | :---: | :---: | :--- |
| **`Can-MH`** | 1500 / 1500 ep | **100.0%** | **98.8%** | Completed |
| **`Can-PH`** | 1500 / 1500 ep | **98.0%** | **97.2%** | Completed |
| **`Square-PH`** | 1300 / 1500 ep | **88.0%** (Ep 1100) | **82.8%** | Converged (6h walltime) |
| **`Square-MH`** | 300 / 1500 ep | **84.0%** (Ep 200) | — | Partial (6h on TITAN RTX; resumable) |
