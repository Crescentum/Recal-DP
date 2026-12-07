# HS-DP: Hierarchical Stage-Conditioned Diffusion Policy for Long-Horizon Robot Manipulation

CS290U Final Project — A hierarchical diffusion imitation learning framework supporting both **Low-Dim State** and **Multi-View RGB Visual** observations across **Robomimic** (`Can`, `Square-PH/MH`, `ToolHang-PH`) and **LIBERO-Long (`libero_10`)**:

1. **Multi-View Visual & State Encoder** (`hs_dp/models/visual_encoder.py`): Dual-camera `ResNet-18` (with `BatchNorm2d -> GroupNorm`) + `SpatialSoftmax` + `CropRandomizer` + Proprioception MLP.
2. **High-Level Memory-Augmented Stage & Self-Supervised Progress Predictor** (`hs_dp/models/high_level_stage_progress_net.py`, `hs_dp/models/high_level_visual_net.py`): `H=10` 2-layer causal GRU + **Causal Lagged Stage Mask ($M_{t-H}$) with Stochastic Mask Dropout** (eliminating train–test exposure bias) + 15% synthetic slip/regression negative augmentation.
3. **Low-Level Stage-Conditioned Diffusion Policy with Classifier-Free Stage Guidance (CFSG)** (`hs_dp/models/stage_conditioned_unet1d.py`, `hs_dp/policy/stage_dp_lowdim_policy.py`, `hs_dp/policy/stage_dp_visual_policy.py`): Learnable stage embedding (with null token $\varnothing$) + FiLM 1D Temporal U-Net + stage dropout (`p=0.1`) + single-pass $2B$-batched 16-step DDIM CFSG extrapolation.
4. **Closed-Loop Progress-Triggered Dynamic Action-Chunk Abort & Stage Rollback** (`hs_dp/controller/hierarchical_controller.py`, `hs_dp/env/perturbation_wrapper.py`, `hs_dp/env/libero_adapter.py`): Constrained transition neighborhood $\{s-1, s, s+1\}$ + 3-step debounced progress-drop / stall detection flushing open-loop action chunks ($T_a=8$) and rolling back $s \to s-1$.

### Figure 1: Problem Motivation, Closed-Loop Recovery & Speed Gains
![HS-DP Teaser](docs/HS-DP_Teaser_Fig1.png)
> Editable / publication sources: [`HS-DP_Teaser_Fig1.pdf`](docs/HS-DP_Teaser_Fig1.pdf) | [`HS-DP_Teaser_Fig1.pptx`](docs/HS-DP_Teaser_Fig1.pptx) | [`HS-DP_Teaser_Fig1.svg`](docs/HS-DP_Teaser_Fig1.svg)

### Figure 2: HS-DP Hierarchical Architecture & Closed-Loop FSM
![HS-DP Architecture](docs/HS-DP_Architecture_Diagram.png)
> Editable / publication sources: [`HS-DP_Architecture_Diagram.pdf`](docs/HS-DP_Architecture_Diagram.pdf) | [`HS-DP_Architecture_Diagram.pptx`](docs/HS-DP_Architecture_Diagram.pptx) | [`HS-DP_Architecture_Diagram.svg`](docs/HS-DP_Architecture_Diagram.svg)

---

## Repository Structure

```text
.
├── activate_hsdp.sh                          # Portable env, OSMesa headless rendering & self-contained LIBERO config
├── requirements.txt                          # Verified Python 3.10 + MuJoCo 3.1.6 + Robosuite 1.4.1 + LIBERO deps
├── patches/
│   ├── diffusion_policy_mujoco3_compat.patch # Adapts Diffusion Policy to MuJoCo 3.1 & Gym 0.23
│   └── libero_torch26_compat.patch           # Adapts LIBERO init-state loading to PyTorch 2.6+
├── hs_dp/
│   ├── models/
│   │   ├── visual_encoder.py                 # ResNet-18 (GroupNorm) + SpatialSoftmax + CropRandomizer + MultiView fusion
│   │   ├── stage_conditioned_unet1d.py       # Stage Embedding (incl. null token) + FiLM 1D Temporal U-Net
│   │   ├── high_level_stage_progress_net.py  # Low-Dim H=10 GRU + Causal Lagged Stage Mask + Progress Head
│   │   └── high_level_visual_net.py          # Multi-View RGB H=10 GRU + Causal Lagged Stage Mask + Progress Head
│   ├── policy/
│   │   ├── stage_dp_lowdim_policy.py         # Low-Dim Stage-DP + Stage Dropout (p=0.1) + Batched DDIM CFSG
│   │   └── stage_dp_visual_policy.py         # Multi-View RGB Stage-DP + Stage Dropout + Batched DDIM CFSG
│   ├── env/
│   │   ├── perturbation_wrapper.py           # Robomimic Mid-Trajectory Slip & Impulse Perturbation Wrapper
│   │   └── libero_adapter.py                 # LIBERO-10 Low-Dim/Multimodal Datasets & Closed-Loop Perturbation Wrapper
│   ├── controller/
│   │   └── hierarchical_controller.py        # Low-Dim & Visual FSM {s-1,s,s+1} + Debounced Chunk Abort & Rollback
│   ├── train_high_level.py                   # Low-Dim High-Level & Ablation-1 Single-Frame trainer (Robomimic/LIBERO)
│   ├── train_stage_dp.py                     # Low-Dim Stage-DP trainer (Robomimic/LIBERO)
│   ├── train_visual_high_level.py            # Multi-View RGB High-Level & Single-Frame trainer
│   ├── train_visual_stage_dp.py              # Multi-View RGB Stage-DP trainer (AMP bfloat16 + EMA)
│   ├── train_libero_baseline_dp.py           # Pure Vanilla Diffusion Policy Baseline on LIBERO-10 (Visual/Low-Dim)
│   ├── eval_hsdp_closed_loop.py              # Robomimic closed-loop & perturbation evaluator (all ablations + Oracle)
│   ├── eval_libero_closed_loop.py            # LIBERO-10 batch closed-loop & perturbation evaluator (Low-Dim/Visual)
│   ├── eval_peer_baselines.py                # Zero-retraining peer SOTA evaluator (Vanilla DP, TE, ICLR'25 BID + latency)
│   └── plot_rollback_diagnosis.py            # Dual-Y-axis progress drop & stage rollback diagnostic visualization
├── scripts/
│   ├── setup_third_party.sh                  # Clones & patches diffusion_policy, robomimic v0.4.0, and LIBERO
│   ├── download_datasets.py                  # Resumable hf-mirror Robomimic (Can/Square/ToolHang) downloader
│   ├── download_libero.py                    # Resumable hf-mirror LIBERO-10 dataset downloader
│   ├── annotate_stages.py                    # Automatic 5-stage annotation for Robomimic HDF5s
│   ├── annotate_libero_stages.py             # Automatic BDDL subgoal + gripper 5-stage annotation for LIBERO-10
│   ├── run_baseline1_single.sh               # SLURM launcher: Robomimic Baseline 1 (Vanilla DP, To=2)
│   ├── run_baseline2_single.sh               # SLURM launcher: Robomimic Baseline 2 (Long-History DP, To=8)
│   ├── run_libero_baseline_dp.sh             # SLURM launcher: LIBERO-10 Visual Vanilla DP Baseline
│   ├── run_hsdp_robomimic_pipeline.sh        # Consolidated SLURM pipeline: Robomimic HS-DP + ablations + peer SOTA
│   ├── run_hsdp_libero_visual_pipeline.sh    # Consolidated SLURM pipeline: LIBERO-10 Visual HS-DP + ablations + peer SOTA
│   ├── sbatch_hsdp_template.sh               # Generic SLURM GPU template
│   ├── export_baseline1_results.py           # Parses Baseline 1 & 2 logs into CSV/JSON/PNG/Markdown
│   └── export_final_results.py               # Aggregates all JSON evals & latency into publication figures & tables
├── results/
│   ├── final_experiments_summary.md          # Complete experimental report with tables & diagnostic analysis
│   ├── final_all_metrics.json                # Unified machine-readable JSON of all runs & ablations
│   ├── final_main_table.csv                  # Flat CSV summary across all benchmarks & variants
│   ├── hsdp_latency_benchmark.json           # Measured closed-loop & steady-state HS-DP GPU latency (RTX 3090)
│   ├── baseline1_summary.md                  # Baseline 1 vs. Baseline 2 epoch-by-epoch summary
│   ├── baseline1_learning_curves.png         # Baseline 1 vs. Baseline 2 closed-loop & loss curves
│   ├── baseline1_eval_curves.csv             # Machine-readable Baseline 1 & 2 evaluation CSV
│   ├── baseline1_metrics.json                # Structured Baseline 1 & 2 summary JSON
│   ├── libero_10_stage_stats.json            # 5-stage frame distributions across all 10 LIBERO-Long tasks
│   ├── eval_libero/                          # Per-episode LIBERO-10 closed-loop JSON & diagnosis logs
│   └── figures/                              # 300-DPI publication figures (fig1..fig5, fig6a..fig6d)
└── docs/
    ├── HS-DP_Teaser_Fig1.{png,pdf,pptx,svg}          # Paper Fig. 1 (Teaser) — raster, PDF, editable PPTX & SVG
    ├── HS-DP_Architecture_Diagram.{png,pdf,pptx,svg} # Paper Fig. 2 (Architecture) — raster, PDF, editable PPTX & SVG
    └── HS-DP_长时程机器人分层阶段扩散策略_项目总体方案与4人分工清单.docx  # Project blueprint & team plan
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
On the cluster, activate the self-contained environment cleanly with:
```bash
source activate_hsdp.sh
```

### 2. Download & Auto-Annotate Datasets
```bash
# Robomimic (Can, Square, ToolHang)
python scripts/download_datasets.py --tasks square can tool_hang --dtypes ph mh
python scripts/annotate_stages.py --input data/robomimic/datasets/square/ph/low_dim.hdf5 --task square
python scripts/annotate_stages.py --input data/robomimic/datasets/square/mh/low_dim.hdf5 --task square
python scripts/annotate_stages.py --input data/robomimic/datasets/tool_hang/ph/low_dim.hdf5 --task tool_hang

# LIBERO-Long (libero_10, 10 tasks / 500 demos / 128x128 dual-view RGB)
python scripts/download_libero.py --suite libero_10
python scripts/annotate_libero_stages.py --suite libero_10
```

### 3. Training & Closed-Loop Evaluation
```bash
# Baselines (Robomimic B1/B2 & LIBERO-10 Visual Vanilla DP)
sbatch --job-name=b1_th_ph scripts/run_baseline1_single.sh tool_hang ph
sbatch --job-name=b2_sq_mh scripts/run_baseline2_single.sh square mh
sbatch --job-name=b1_lib_t8 scripts/run_libero_baseline_dp.sh 8 visual 300

# Full Consolidated HS-DP + Ablation + Peer SOTA Pipelines (50 eps/condition)
sbatch --job-name=hsdp_th_ph scripts/run_hsdp_robomimic_pipeline.sh tool_hang ph 800 1.15
sbatch --job-name=hsdp_lib_t8 scripts/run_hsdp_libero_visual_pipeline.sh 8 300 1.25

# Export All Publication Figures & Tables
python scripts/export_baseline1_results.py
python scripts/export_final_results.py
```

---

## Experimental Results Summary (50-Episode Closed-Loop Evaluations)

Full reports and machine-readable artifacts are available in [`results/final_experiments_summary.md`](results/final_experiments_summary.md), [`results/final_main_table.csv`](results/final_main_table.csv), [`results/final_all_metrics.json`](results/final_all_metrics.json), and [`results/baseline1_summary.md`](results/baseline1_summary.md).

### Table 1: Baselines (`Vanilla DP To=2` vs. `Long-History DP To=8`)

![Baseline 1 and 2 Learning Curves](results/baseline1_learning_curves.png)

| Benchmark | Modality | Baseline 1 (`Vanilla DP, To=2`) | Baseline 2 (`Long-History DP, To=8`) | Key Observation |
| :--- | :---: | :---: | :---: | :--- |
| **Robomimic `Can-MH`** | Low-Dim | **100.0%** max (**98.8%** L5 avg) | — | Near ceiling (sanity check) |
| **Robomimic `Can-PH`** | Low-Dim | **98.0%** max (**97.2%** L5 avg) | — | Near ceiling (sanity check) |
| **Robomimic `Square-PH`** | Low-Dim | **88.0%** max (**80.8%** L5 avg) | **90.0%** max (**78.4%** L5 avg) | Longer `To=8` lowers late stability (`-2.4%`) |
| **Robomimic `Square-MH`** | Low-Dim | **84.0%** max (**71.6%** L5 avg) | **78.0%** max (**68.4%** L5 avg) | Longer `To=8` hurts both peak & avg (`-3.2%`) |
| **Robomimic `ToolHang-PH`** *(700 steps)* | Low-Dim | **68.0%** max (**52.0%** L5 avg) | **56.0%** max (**42.8%** L5 avg) | Longer `To=8` degrades long-horizon L5 by **`-9.2%`** |
| **`LIBERO-10` Task 2** *(Stove + Moka Pot)* | Visual RGB | **90.0%** *(50-ep Ep 300; 95% peak)* | — | Multi-view visual pipeline parity verified |
| **`LIBERO-10` Task 3** *(Bowl in Drawer)* | Visual RGB | **100.0%** *(50-ep Ep 300)* | — | Saturated without perturbation |
| **`LIBERO-10` Task 8** *(Both Moka Pots)* | Visual RGB | **68.0%** *(50-ep Ep 300; 75% peak)* | — | Primary visual long-horizon testbed (416 steps) |

---

### Table 2: High-Level Leak-Free Dual-Head Ablation 1

![High-Level Ablation 1](results/figures/fig5_high_level_ablation1.png)

Using **Causal Lagged Stage Mask ($M_{t-H}$) + Stochastic Mask Dropout** eliminates target leakage while consistently improving both stage classification accuracy and progress MSE across all 5 benchmarks:

| Benchmark | Modality | Single-Frame Acc | CausalMem Acc (`Ours`) | Acc Gain | Single-Frame MSE | CausalMem MSE (`Ours`) | MSE Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Square-MH`** | Low-Dim | 84.11% | **89.23%** | **+5.12%** | 0.08826 | **0.05166** | **-41.5%** |
| **`Square-PH`** | Low-Dim | 92.95% | **94.87%** | **+1.92%** | 0.08910 | **0.04086** | **-54.1%** |
| **`ToolHang-PH`** | Low-Dim | 99.78% | **99.86%** | +0.08% | 0.08558 | **0.01473** | **-82.8%** |
| **`LIBERO-10 Task 8`** | Visual RGB | 87.30% | **92.08%** | **+4.78%** | 0.08562 | **0.02984** | **-65.1%** |
| **`LIBERO-10 Task 2`** | Visual RGB | 96.56% | **97.28%** | **+0.72%** | 0.08892 | **0.02186** | **-75.4%** |

---

### Table 3: Main Closed-Loop Comparison Against Peer SOTA (`DDIM-16`, `50` Episodes / Condition)

![Main Benchmark Comparison](results/figures/fig1_main_benchmark_comparison.png)

| Benchmark | Condition | Vanilla DP (`DDIM-16`) | Long-Hist `To=8` (`L5`) | DP + Temporal Ens. (`Ta=1`) | DP + BID (`ICLR 2025`) | HS-DP w/o Rollback | **Full HS-DP (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ToolHang-PH`** *(Low-Dim)* | Standard (`none`) | 72.0% | 42.8% | 46.0% | 58.0% | 84.0% *(w=1.0)* | **82.0%** *(w=1.15)* |
| **`ToolHang-PH`** *(Low-Dim)* | Perturbed (`slip`) | 42.0% | — | 32.0% | 54.0% | 66.0% *(w=1.0)* | **74.0%** *(w=1.15)* |
| **`Square-PH`** *(Low-Dim)* | Standard (`none`) | **86.0%** | 78.4% | 78.0% | 80.0% | 82.0% *(w=1.25)* | 80.0% *(w=1.15)* |
| **`Square-PH`** *(Low-Dim)* | Slip (`Succ / Rec`) | 4.0% / 4.4% | — | 4.0% / 4.2% | 2.0% / 2.0% | 6.0% / 6.5% *(w=1.25)* | **14.0% / 14.6%** *(w=1.25)* |
| **`Square-MH`** *(Multi-Modal)* | Standard (`none`) | **78.0%** | 68.4% | 70.0% | **78.0%** | 70.0% *(w=1.25)* | **76.0%** *(w=1.15)* |
| **`Square-MH`** *(Multi-Modal)* | Slip (`Succ / Rec`) | 38.0% / 39.6% | — | **46.0% / 52.3%** | 36.0% / 37.5% | 34.0% / 37.8% *(w=1.25)* | 34.0% / 37.0% *(w=1.25)* |
| **`LIBERO-10 Task 2`** *(Visual)* | Standard (`none`) | 94.0% | — | — | 94.0% | 88.0% *(w=1.25)* | **96.0%** *(w=1.25)* |
| **`LIBERO-10 Task 2`** *(Visual)* | Perturbed (`slip`) | **96.0%** | — | — | — | **96.0%** *(w=1.25)* | 90.0% *(w=1.25)* |
| **`LIBERO-10 Task 8`** *(Visual)* | Standard (`none`) | 64.0% | — | 66.0% | **74.0%** | 64.0% *(w=1.25)* | 66.0% *(w=1.25)* |
| **`LIBERO-10 Task 8`** *(Visual)* | Perturbed (`slip`) | 60.0% | — | **66.0%** | 62.0% | 30.0% *(w=1.25)* | 24.0% *(RB=2.98/ep)* |

![Component Ablation Breakdown](results/figures/fig2_ablation_breakdown.png)

---

### Table 4: Classifier-Free Stage Guidance (`CFSG`) Scale Sensitivity ($w$)

![CFSG Guidance Sensitivity](results/figures/fig3_cfsg_guidance_sensitivity.png)

| Benchmark | `w = 1.0` (`w/o CFSG`) | `w = 1.15` | `w = 1.25` | `w = 1.5` | Optimal `w` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ToolHang-PH`** *(Low-Dim)* | 80.0% | **82.0%** | 78.0% | 76.0% | **1.15** |
| **`Square-PH`** *(Low-Dim)* | 74.0% | **80.0%** | 72.0% | 74.0% | **1.15** |
| **`Square-MH`** *(Multi-Modal)* | 68.0% | **76.0%** | 64.0% | 70.0% | **1.15** |
| **`LIBERO-10 Task 2`** *(Visual RGB)* | 94.0% | 92.0% | **96.0%** | 84.0% | **1.25** |

---

### Table 5: Inference Latency & Accuracy–Latency Pareto Frontier (`NVIDIA GeForce RTX 3090`)

![Latency vs Success Pareto Frontier](results/figures/fig4_latency_vs_success_pareto.png)

| Benchmark | Modality | Vanilla DP (`DDIM-16`) | **HS-DP Steady (`2B` CFSG)** | **HS-DP Closed-Loop** | DP + BID (`ICLR 2025`) | DP + TE (`Ta=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ToolHang-PH`** | Low-Dim | 16.66 ms/step | **17.88 ms/step** | **19.25 ms/step** | 45.24 ms/step (`2.35x` slower) | 145.52 ms/step (`7.56x` slower) |
| **`Square-PH`** | Low-Dim | 17.03 ms/step | **17.79 ms/step** | **20.29 ms/step** | 38.44 ms/step (`1.89x` slower) | 131.90 ms/step (`6.50x` slower) |
| **`Square-MH`** | Low-Dim | 16.73 ms/step | **17.76 ms/step** | **18.95 ms/step** | 37.27 ms/step (`1.97x` slower) | 132.11 ms/step (`6.97x` slower) |
| **`LIBERO-10 Task 8`** | Visual RGB | 17.89 ms/step | **27.53 ms/step** | **29.78 ms/step** | 43.00 ms/step (`1.44x` slower) | 142.10 ms/step (`4.77x` slower) |

---

### Closed-Loop Rollback Diagnostic Traces

| ToolHang-PH (Slip Recovery) | Square-PH (Slip Recovery) |
| :---: | :---: |
| ![ToolHang-PH Rollback Trace](results/figures/fig6a_rollback_trace_tool_hang_ph.png) | ![Square-PH Rollback Trace](results/figures/fig6b_rollback_trace_square_ph.png) |

| Square-MH (Slip Recovery) | LIBERO-10 Task 8 (Visual Aliasing Diagnosis) |
| :---: | :---: |
| ![Square-MH Rollback Trace](results/figures/fig6c_rollback_trace_square_mh.png) | ![LIBERO Task 8 Rollback Trace](results/figures/fig6d_rollback_trace_libero_task8.png) |
