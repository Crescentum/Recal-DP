# HS-DP: Stage-Conditioned Diffusion Policy and Closed-Loop Execution Audit for Long-Horizon Manipulation

CS290U Course Project — A hierarchical stage-conditioned diffusion policy and controlled closed-loop execution audit across **Robomimic** (low-dim `Can`, `Square-PH/MH`, `ToolHang-PH`) and **LIBERO-10** (dual-view $128\times 128$ RGB `Tasks 2, 3, 4, 8`).

1. **Multi-View Visual & State Encoder** (`hs_dp/models/visual_encoder.py`): Dual-camera `ResNet-18` (`BatchNorm2d -> GroupNorm`) + `SpatialSoftmax` + `CropRandomizer` + proprioception MLP.
2. **Causal High-Level Stage & Progress Predictor** (`hs_dp/models/high_level_stage_progress_net.py`, `hs_dp/models/high_level_visual_net.py`): `H=10` 2-layer causal GRU + **Causal Lagged Stage Mask ($M_{t-H}$) with Stochastic Mask Dropout** + 15% synthetic slip negatives ($\lambda_{\text{prog}}=2.0$).
3. **Stage-Conditioned Low-Level Diffusion Policy** (`hs_dp/models/stage_conditioned_unet1d.py`, `hs_dp/policy/stage_dp_lowdim_policy.py`, `hs_dp/policy/stage_dp_visual_policy.py`): Learnable stage embeddings (with null token $\varnothing$, 10% dropout) + FiLM 1D Temporal U-Net (`T_a=8`, default single-pass 16-step DDIM at `w=1.0`; optional CFSG ablation `w>1.0`).
4. **Optional Privileged-Free Closed-Loop Chunk-Abort & Rollback FSM** (`hs_dp/controller/hierarchical_controller.py`, `hs_dp/env/perturbation_wrapper.py`, `hs_dp/env/libero_adapter.py`): Subgoal-monotonic floor $s_{\text{floor}}$, floor-masked early regression, debounced progress cliff, and adaptive stall timer ($t_{\text{stall}}=\lfloor 0.45\,T_{\text{nom}}\rfloor$).
5. **Causal Attribution & Normalization Audit Suite** (`hs_dp/train_fair_vanilla_dp.py`, `hs_dp/train_progress_dp.py`, `scripts/diagnose_gate_auroc.py`, `scripts/bench_same_gpu_latency.py`): Fair matched-normalizer (`per_dim` vs. `global_scalar`) unconditional Vanilla DP, continuous `Progress-DP` / `Wall-Time-DP` controls, test-time stage-token overrides (`null` / `random`), validation AUROC gate diagnostics, and unified single-GPU RTX 2080 Ti latency benchmarks.

### Figure 1: Problem Motivation, Closed-Loop Architecture & Low-Dim Results
![HS-DP Teaser](docs/HS-DP_Teaser_Fig1.png)
> Editable sources: [`HS-DP_Teaser_Fig1.svg`](docs/HS-DP_Teaser_Fig1.svg) | [`HS-DP_Teaser_Fig1.pdf`](docs/HS-DP_Teaser_Fig1.pdf) | [`HS-DP_Teaser_Fig1.pptx`](docs/HS-DP_Teaser_Fig1.pptx)

### Figure 2: HS-DP Hierarchical Architecture & Optional Closed-Loop FSM (`w = 1.0`)
![HS-DP Architecture](docs/HS-DP_Architecture_Diagram.png)
> Editable sources: [`HS-DP_Architecture_Diagram.svg`](docs/HS-DP_Architecture_Diagram.svg) | [`HS-DP_Architecture_Diagram.pdf`](docs/HS-DP_Architecture_Diagram.pdf) | [`HS-DP_Architecture_Diagram.pptx`](docs/HS-DP_Architecture_Diagram.pptx)

---

## Repository Structure

```text
.
├── activate_hsdp.sh                          # Portable env, headless rendering & self-contained LIBERO config
├── requirements.txt                          # Verified Python 3.10 + MuJoCo 3.1.6 + Robosuite 1.4.1 + LIBERO deps
├── patches/
│   ├── diffusion_policy_mujoco3_compat.patch # Adapts Diffusion Policy to MuJoCo 3.1 & Gym 0.23
│   └── libero_torch26_compat.patch           # Adapts LIBERO init-state loading to PyTorch 2.6+
├── hs_dp/
│   ├── models/
│   │   ├── visual_encoder.py                 # ResNet-18 (GroupNorm) + SpatialSoftmax + CropRandomizer
│   │   ├── stage_conditioned_unet1d.py       # Discrete Stage Embedding + FiLM 1D Temporal U-Net
│   │   ├── progress_conditioned_unet1d.py    # Continuous Progress / Wall-Time FiLM 1D U-Net (param-matched)
│   │   ├── high_level_stage_progress_net.py  # Low-Dim H=10 GRU + Causal Lagged Mask + Progress Head
│   │   └── high_level_visual_net.py          # Multi-View RGB H=10 GRU + Causal Lagged Mask + Progress Head
│   ├── policy/
│   │   ├── stage_dp_lowdim_policy.py         # Low-Dim Stage-DP (default w=1.0, optional CFSG w>1)
│   │   └── stage_dp_visual_policy.py         # Multi-View RGB Stage-DP (default w=1.0, optional CFSG w>1)
│   ├── env/
│   │   ├── perturbation_wrapper.py           # Robomimic Early-Slip / Late-Slip / Multi-Slip Wrapper
│   │   └── libero_adapter.py                 # LIBERO-10 Datasets & Unified Physics-Slip Wrapper
│   ├── controller/
│   │   └── hierarchical_controller.py        # Privileged-Free FSM, Floor-Mask Prediction & Stage-Override Hooks
│   ├── train_high_level.py                   # Low-Dim 5-Way High-Level Monitor Trainer
│   ├── train_stage_dp.py                     # Low-Dim Stage-DP Trainer (per-dim obs normalizer)
│   ├── train_fair_vanilla_dp.py              # Unconditional Vanilla DP Control (per_dim vs. global_scalar)
│   ├── train_progress_dp.py                  # Continuous Progress-DP & Wall-Time-DP Control Trainer
│   ├── train_visual_high_level.py            # Multi-View RGB High-Level Trainer
│   ├── train_visual_stage_dp.py              # Multi-View RGB Stage-DP Trainer (AMP + EMA)
│   ├── train_libero_baseline_dp.py           # LIBERO-10 Visual Vanilla DP Baseline Trainer
│   ├── eval_hsdp_closed_loop.py              # Robomimic Closed-Loop Evaluator (Full / w/o RB / Oracle / Override)
│   ├── eval_fair_vanilla_dp.py               # Closed-Loop Evaluator for Fair Vanilla DP (per_dim / global_scalar)
│   ├── eval_progress_dp.py                   # Closed-Loop Evaluator for Progress-DP & Wall-Time-DP
│   ├── eval_libero_closed_loop.py            # LIBERO-10 Closed-Loop Evaluator (incl. post-slip null & 3-mask diag)
│   ├── eval_peer_baselines.py                # Peer Baselines (Vanilla DP Ta=1/2/4/8, dp_abort, TE, BID, BID-Reset)
│   ├── eval_gated_decoding.py                # Risk-Gated Decoding Diagnostic Harness
│   └── plot_rollback_diagnosis.py            # Progress-Drop & Rollback Trace Visualization
├── scripts/
│   ├── setup_third_party.sh                  # Clones & patches diffusion_policy, robomimic v0.4.0, and LIBERO
│   ├── download_datasets.py                  # Robomimic (Can/Square/ToolHang) downloader
│   ├── download_libero.py                    # LIBERO-10 dataset downloader
│   ├── annotate_stages.py                    # Automatic 5-stage annotation for Robomimic HDF5s
│   ├── annotate_libero_stages.py             # Automatic BDDL subgoal + gripper annotation for LIBERO-10
│   ├── bench_same_gpu_latency.py             # Unified single-GPU (RTX 2080 Ti) Mean / p50 / p99 latency benchmark
│   ├── diagnose_gate_auroc.py                # Validation-set AUROC / FPR / duty-cycle diagnostic for monitor signals
│   ├── compute_v3_paper_stats.py             # Exact paired McNemar, Holm-Bonferroni, Wilson CI & 3-seed aggregator
│   ├── generate_v3_paper_figures.py          # Generates all 300-DPI publication figures from audited JSONs
│   ├── run_*.sh & round3_slurm/              # Portable SLURM training & evaluation launchers
│   └── sbatch_hsdp_template.sh               # Generic SLURM GPU template
├── results/
│   ├── reviewer_audit/                       # All verified N=100, 3-seed, LIBERO, counterfactual & 2x2 JSON logs
│   ├── final_figures_v3/                     # Publication-grade 300-DPI v3 paper figures
│   └── baseline1_*                           # Baseline parity (To=2 vs. To=8) curves and metrics
└── docs/
    ├── HS-DP_Teaser_Fig1.{png,svg,pdf,pptx}          # Paper Fig. 1 (Teaser)
    └── HS-DP_Architecture_Diagram.{png,svg,pdf,pptx} # Paper Fig. 2 (Architecture)
```

---

## Quick Start

### 1. Environment Setup
```bash
conda create -n hsdp python=3.10 -y && conda activate hsdp
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
bash scripts/setup_third_party.sh
source activate_hsdp.sh
```

### 2. Download & Auto-Annotate Datasets
```bash
# Robomimic (Can, Square, ToolHang)
python scripts/download_datasets.py --tasks square can tool_hang --dtypes ph mh
python scripts/annotate_stages.py --input data/robomimic/datasets/square/ph/low_dim.hdf5 --task square
python scripts/annotate_stages.py --input data/robomimic/datasets/square/mh/low_dim.hdf5 --task square
python scripts/annotate_stages.py --input data/robomimic/datasets/tool_hang/ph/low_dim.hdf5 --task tool_hang

# LIBERO-10 (dual-view 128x128 RGB)
python scripts/download_libero.py --suite libero_10
python scripts/annotate_libero_stages.py --suite libero_10
```

### 3. Main Training, Closed-Loop Evaluation & Causal Audits
```bash
# 1) Train High-Level Monitor + Stage-DP (Low-Dim, default w=1.0)
python hs_dp/train_high_level.py --task tool_hang --dtype ph --epochs 40 --seed 42
python hs_dp/train_stage_dp.py --task tool_hang --dtype ph --epochs 800 --seed 42

# 2) Paired Closed-Loop Evaluation (N=100, privileged-free, unified w=1.0)
python hs_dp/eval_hsdp_closed_loop.py \
  --task tool_hang --dtype ph --mode full_hsdp --perturbation slip \
  --guidance_scale 1.0 --disable_phys_drop --n_episodes 100 --seed_offset 100000

# 3) Test-Time Stage-Token Counterfactuals (null / random override on identical weights)
python hs_dp/eval_hsdp_closed_loop.py \
  --task tool_hang --dtype ph --mode ablation3_no_rollback --perturbation none \
  --stage_override null --guidance_scale 1.0 --disable_phys_drop --n_episodes 100 --seed_offset 100000

# 4) Fair Matched-Normalizer Vanilla DP Control (per_dim vs. global_scalar)
python hs_dp/train_fair_vanilla_dp.py --task square --dtype ph --obs_norm per_dim --epochs 800 --seed 42
python hs_dp/eval_fair_vanilla_dp.py --task square --dtype ph --obs_norm per_dim --perturbation slip --n_episodes 100

# 5) Continuous Progress-DP & Wall-Time-DP Controls
python hs_dp/train_progress_dp.py --task tool_hang --dtype ph --cond_mode progress_gru --epochs 800 --seed 42
python hs_dp/eval_progress_dp.py --task tool_hang --dtype ph --cond_mode progress_gru --perturbation slip --n_episodes 100

# 6) LIBERO-10 Dual-View RGB Evaluation (unified w=1.0)
python hs_dp/eval_libero_closed_loop.py \
  --task_id 8 --mode full_hsdp --perturbation slip --guidance_scale 1.0 --n_episodes 50

# 7) Recompute Exact Paired McNemar / Holm-Bonferroni Stats & Regenerate All Figures
python scripts/compute_v3_paper_stats.py
python scripts/generate_v3_paper_figures.py
```

---

## Verified Experimental Summary (Unified `w = 1.0`, Privileged-Free)

### 1. Robomimic Held-Out Paired Controls (`N=100`, Seeds `100000-100099`) & Symmetric 3-Seed (`N=150`)

![Robomimic Paired Controls](results/final_figures_v3/fig1_toolhang_square_controls.png)

| Task | Regime | DP (`Ta=8`) | DP+Abort | DP+TE (`Ta=1`) | DP+BID | BID-Reset | Stage-DP `w/o RB` | **Full HS-DP (`w=1.0`)** | Oracle Stage |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ToolHang-PH`** | Standard (`N=100`) | 63/100 | 56/100 | 52/100 | 61/100 | 59/100 | 81/100 | **87/100** *(p_Holm=0.0006)* | 82/100 |
| **`ToolHang-PH`** | Early Slip (`N=100`) | 46/100 | 61/100 | 36/100 | 58/100 | 45/100 | **69/100** | 61/100 *(p_Holm=0.0430)* | 63/100 |
| **`ToolHang-PH`** | Late Slip (`N=100`) | 47/100 | 39/100 | 22/100 | 34/100 | — | 53/100 | **63/100** *(p=0.040 vs DP)* | 61/100 |
| **`ToolHang-PH`** | Multi-Slip (`N=100`) | 18/100 | 29/100 | 15/100 | 30/100 | — | **54/100** | 43/100 | 50/100 |
| **`Square-PH`** | Standard (`N=100`) | 83/100 | 81/100 | 80/100 | 82/100 | 82/100 | **85/100** | 79/100 | 83/100 |
| **`Square-PH`** | Early Slip (`N=100`) | 3/100 | 2/100 | 2/100 | 1/100 | 1/100 | 10/100 | **11/100** *(p_Holm=0.0430)* | — |
| **`Square-MH`** | Standard (`N=100`) | 76/100 | **81/100** | 67/100 | 77/100 | 76/100 | 77/100 | 76/100 | **81/100** |
| **`Square-MH`** | Early Slip (`N=100`) | **49/100** | 44/100 | 38/100 | 42/100 | 43/100 | 36/100 | 34/100 | — |
| **`ToolHang-PH`** | 3-Seed Std (`K/150`) | 106 *(31,36,39)* | 92 *(28,32,32)* | 78 *(30,27,21)* | 93 *(29,30,34)* | — | 124 *(41,42,41)* | **130** *(45,42,43)* | — |
| **`ToolHang-PH`** | 3-Seed Slip (`K/150`) | 72 *(21,26,25)* | 85 *(31,26,28)* | 63 *(20,20,23)* | 87 *(34,24,29)* | — | **107** *(33,40,34)* | 92 *(30,31,31)* | — |
| **`Square-PH`** | 3-Seed Std (`K/150`) | **127** *(39,42,46)* | 120 *(38,40,42)* | 122 *(38,42,42)* | 123 *(38,43,42)* | — | 124 *(43,39,42)* | 117 *(39,40,38)* | — |
| **`Square-PH`** | 3-Seed Slip (`K/150`) | 4 *(3,0,1)* | 4 *(1,2,1)* | 2 *(1,1,0)* | 1 *(0,0,1)* | — | 11 *(2,4,5)* | **20** *(5,9,6)* | — |

---

### 2. Crucial Causal Audit: Stage-Token Counterfactuals & `104.7x` Observation-Normalization Confounder

Comparing official `diffusion_policy` (which scales low-dim observations by a **single global scalar** $1/\max|o|$) against `train_stage_dp.py` (**per-dimension** `[-1, 1]` min-max scaling, up to **104.7x** larger per-coordinate scale on `ToolHang-PH` and **47.6x** on `Square-PH`) together with test-time `null` ($\varnothing$) / `random` stage overrides and unconditional `Fair Vanilla DP` reveals that **per-dimension observation normalization accounts for nearly all of the low-dim gain over official Diffusion Policy**:

| Method | Obs Norm | `ToolHang` Std (`N=100`) | `ToolHang` Early Slip | `ToolHang` Late Slip | `ToolHang` Multi-Slip | `Square-PH` Std (`N=100`) | `Square-PH` Slip (`N=100` / `3-Seed`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official Vanilla DP | Global Scalar | 63/100 | 46/100 | 47/100 | 18/100 | 83/100 | 3/100 (`4/150`) |
| Fair Vanilla DP (Global) | Global Scalar | *(running)* | *(running)* | — | — | **89/100** | 4/100 |
| **Fair Vanilla DP (Per-Dim)** | **Per-Dim** | **81/100** *(p=0.0039 vs Off.)* | **64/100** *(p=0.022)* | **67/100** *(p=0.0045)* | **42/100** *(p=0.0003)* | 83/100 | **16/100** *(p=0.012 vs Global; `16/150`)* |
| Progress-DP (GRU, Per-Dim) | Per-Dim | 82/100 *(3s: 126/150)* | 66/100 *(3s: 94/150)* | 49/100 | — | 84/100 *(3s: 126/150)* | 13/100 (`13/150`) |
| Wall-Time-DP ($t/T$, Per-Dim) | Per-Dim | 75/100 *(3s: 119/150)* | 55/100 *(3s: 78/150)* | 33/100 | — | 66/100 *(3s: 99/150)* | 15/100 (`12/150`) |
| Stage-DP `null` $\varnothing$ (Per-Dim) | Per-Dim | 83/100 *(3s: 127/150)* | 66/100 *(3s: 103/150)* | — | — | 78/100 *(3s: 113/150)* | 12/100 (`14/150`) |
| Stage-DP `random` (Per-Dim) | Per-Dim | **87/100** *(3s: 122/150)* | 65/100 *(3s: 99/150)* | — | — | 81/100 *(3s: 123/150)* | 8/100 (`13/150`) |
| Stage-DP `w/o RB` (Per-Dim) | Per-Dim | 81/100 *(3s: 124/150)* | **69/100** *(3s: 107/150)* | 53/100 | **54/100** | 85/100 *(3s: 124/150)* | 10/100 (`11/150`) |
| Full HS-DP (Per-Dim + FSM) | Per-Dim | **87/100** *(p=0.345 vs Fair)* | 61/100 *(p=0.755 vs Fair)* | 63/100 *(p=0.644 vs Fair)* | 43/100 | 79/100 *(3s: 117/150)* | 11/100 *(p=0.267 vs Fair; `20/150`)* |

---

### 3. Dual-View RGB `LIBERO-10` Unified `w=1.0` (`N=50` Paired Episodes)

![LIBERO-10 Results and Zero-Mask Confusion](results/final_figures_v3/fig3_libero_and_confusion.png)

| LIBERO-10 Task | Condition | Vanilla DP | DP+Abort | DP+TE | DP+BID | BID-Reset | w/o RB | Full HS-DP (`w=1.0`) | Oracle Stage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Task 2`** *(Stove+Pot)* | Std / Slip | **49** / 24 | 47 / 27 | 48 / 31 | 47 / **33** | 47 / 28 | 46 / 26 | 47 / 24 | 46 / 20 |
| **`Task 3`** *(Bowl+Drawer)* | Std / Slip | **50** / 25 | 49 / 22 | 49 / 25 | 47 / **26** | 48 / 15 | 49 / 19 | 49 / 20 | 49 / 23 |
| **`Task 4`** *(2 Dist. Mugs)* | Std / Slip | 37 / **9** | 36 / 6 | **38** / 5 | 35 / 1 | 37 / 3 | 35 / **9** | 36 / **9** | 33 / **19** |
| **`Task 8`** *(2 Ident. Pots)* | Std / Slip | 35 / 21 | 30 / 25 | 34 / 26 | 34 / **31** | 34 / 23 | 32 / 18 | **39** / 21 | 30 / 24 |

---

### 4. Unified Single-GPU Wall-Clock Latency (`NVIDIA GeForce RTX 2080 Ti`, ms/step)

![Guidance Ablation and Latency Trade-Off](results/final_figures_v3/fig2_cfsg_and_pareto.png)

| Method | `ToolHang-PH` Mean / `p50` | `ToolHang-PH` `p99` | `LIBERO Task 8` (RGB) Mean / `p50` | `LIBERO Task 8` `p99` |
| :--- | :---: | :---: | :---: | :---: |
| Vanilla DP (`Ta=8`) | **16.91** / 0.01 | 134.34 | **17.24** / 0.01 | 138.80 |
| DP + Abort (`Ta=8`) | 18.72 / 1.25 | 138.78 | 27.73 / 9.91 | 147.12 |
| DP + BID (`16+8`, `Ta=4`) | 37.70 / 0.01 | 152.56 | 40.60 / 0.01 | 161.91 |
| DP + TE (`Ta=1`) | 137.25 / 137.12 | 139.72 | 131.47 / 131.12 | **134.39** |
| **HS-DP (`w=1.0`, Std)** | 17.95 / 1.21 | 130.54 | 28.60 / 10.08 | 149.62 |
| HS-DP (`w=1.0`, Slip) | 18.17 / 1.20 | **130.17** | 28.42 / 10.10 | 151.08 |
| HS-DP (CFSG `w>1`, `2B`) | 18.13 / 1.21 | 132.52 | 28.36 / 9.91 | 150.83 |
