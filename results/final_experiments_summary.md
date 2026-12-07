# HS-DP Final Experimental Results & Publication Figures

> **Generated**: `2026-12-06 21:27:54` | **Hardware**: `NVIDIA GeForce RTX 3090` | **Protocol**: `50` closed-loop evaluation episodes per condition (`16`-step DDIM for Vanilla DP / TE / BID / HS-DP; training-time `100`-step DDPM curves in Table 1).  
> **Machine-Readable Data**: [`final_all_metrics.json`](final_all_metrics.json) | [`final_main_table.csv`](final_main_table.csv) | [`hsdp_latency_benchmark.json`](hsdp_latency_benchmark.json) | [`baseline1_summary.md`](baseline1_summary.md).

---

## 1. Main Closed-Loop Benchmark Comparison (Baselines, Peer SOTA & HS-DP)

![Main Benchmark Comparison](figures/fig1_main_benchmark_comparison.png)

| Benchmark | Metric | Vanilla DP (Train L5 / Peak) | Long-Hist `To=8` (Train L5 / Peak) | Vanilla DP (`DDIM-16`) | DP + TE (`Ta=1`) | DP + BID (`ICLR'25`) | HS-DP w/o Rollback | **Full HS-DP (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ToolHang-PH`** *(Low-Dim, 700s)* | Std (`none`) | 52.0% / 68.0% | 42.8% / 56.0% | 72.0% | 46.0% | 58.0% | 84.0% *(w=1.0)* | **82.0%** *(w=1.15)* |
| **`ToolHang-PH`** *(Low-Dim, 700s)* | Slip (`50 eps`) | — | — | 42.0% | 32.0% | 54.0% | 66.0% *(w=1.0)* | **74.0%** *(w=1.15)* |
| **`Square-PH`** *(Low-Dim, 400s)* | Std (`none`) | 80.8% / 88.0% | 78.4% / 90.0% | **86.0%** | 78.0% | 80.0% | 82.0% *(w=1.25)* | 80.0% *(w=1.15)* |
| **`Square-PH`** *(Low-Dim, 400s)* | Slip (`Succ / Rec`) | — | — | 4.0% / 4.4% | 4.0% / 4.2% | 2.0% / 2.0% | 6.0% / 6.5% *(w=1.25)* | **14.0% / 14.6%** *(w=1.25)* |
| **`Square-MH`** *(Multi-Modal)* | Std (`none`) | 71.6% / 84.0% | 68.4% / 78.0% | **78.0%** | 70.0% | **78.0%** | 70.0% *(w=1.25)* | **76.0%** *(w=1.15)* |
| **`Square-MH`** *(Multi-Modal)* | Slip (`Succ / Rec`) | — | — | 38.0% / 39.6% | **46.0% / 52.3%** | 36.0% / 37.5% | 34.0% / 37.8% *(w=1.25)* | 34.0% / 37.0% *(w=1.25)* |
| **`LIBERO-10 Task 2`** *(Visual RGB)* | Std (`none`) | 90.0% *(End)* | — | 94.0% | — | 94.0% | 88.0% *(w=1.25)* | **96.0%** *(w=1.25)* |
| **`LIBERO-10 Task 2`** *(Visual RGB)* | Slip (`50 eps`) | — | — | **96.0%** | — | — | **96.0%** *(w=1.25)* | 90.0% *(w=1.25)* |
| **`LIBERO-10 Task 8`** *(Visual Dual-Pot)* | Std (`none`) | 68.0% *(End)* | — | 64.0% | 66.0% | **74.0%** | 64.0% *(w=1.25)* | 66.0% *(w=1.25)* |
| **`LIBERO-10 Task 8`** *(Visual Dual-Pot)* | Slip (`50 eps`) | — | — | 60.0% | **66.0%** | 62.0% | 30.0% *(w=1.25)* | 24.0% *(w=1.25, RB=2.98/ep)* |

> **Key Takeaways**:
> - **Long-Horizon & Recovery Dominance on `ToolHang-PH`**: Full HS-DP achieves **`82.0%`** standard success (`+10.0%` over Vanilla DP `DDIM-16`, `+24.0%` over `ICLR'25 BID`, `+36.0%` over `TE`) and **`74.0%`** mid-trajectory slip recovery (`+32.0%` over Vanilla DP, `+20.0%` over BID, `+42.0%` over TE, `+8.0%` over No-Rollback).
> - **3.5x–7x Recovery Advantage on `Square-PH` Slip**: Under forced mid-air nut drop (`Square-PH`), `DP + BID` drops to **`2.0%`** because backward coherence locks the policy onto the failed pre-slip branch; HS-DP's progress-triggered chunk abort & rollback recovers **`14.0%` (`14.6%` triggered recovery)**.
> - **Failure Case & Visual Aliasing Analysis (`LIBERO Task 8`)**: On `put both moka pots on the stove` under forced perturbation, two visually indistinguishable moka pots induce `2.98` rollbacks/episode in the visual high-level classifier (`24.0%` slip success), isolating object-identity disambiguation as our primary future work.

---

## 2. High-Level Leak-Free Dual-Head Ablation 1

![High-Level Ablation 1](figures/fig5_high_level_ablation1.png)

Training with **Causal Lagged Stage Mask (`M_{t-H}`) + Stochastic Mask Dropout** removes target leakage while consistently beating single-frame perception:

| Benchmark | Modality | Single-Frame Stage Acc | CausalMem Stage Acc | Acc Gain | Single-Frame Prog MSE | CausalMem Prog MSE | MSE Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Square-MH`** | Low-Dim | 84.11% | **89.23%** | **+5.12%** | 0.08826 | **0.05166** | **-41.5%** |
| **`Square-PH`** | Low-Dim | 92.95% | **94.87%** | **+1.92%** | 0.08910 | **0.04086** | **-54.1%** |
| **`ToolHang-PH`** | Low-Dim | 99.78% | **99.86%** | **+0.08%** | 0.08558 | **0.01473** | **-82.8%** |
| **`LIBERO-10 Task 8`** | Visual RGB | 87.30% | **92.08%** | **+4.78%** | 0.08562 | **0.02984** | **-65.1%** |
| **`LIBERO-10 Task 2`** | Visual RGB | 96.56% | **97.28%** | **+0.72%** | 0.08892 | **0.02186** | **-75.4%** |

---

## 3. Component Ablations & CFSG Guidance Scale Sweep

![Component Ablation Breakdown](figures/fig2_ablation_breakdown.png)

![CFSG Guidance Sensitivity](figures/fig3_cfsg_guidance_sensitivity.png)

| Task | `w = 1.0` (`w/o CFSG`) | `w = 1.15` | `w = 1.25` | `w = 1.5` | Optimal `w` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ToolHang-PH`** *(Low-Dim)* | 80.0% | **82.0%** | 78.0% | 76.0% | **1.15** |
| **`Square-PH`** *(Low-Dim)* | 74.0% | **80.0%** | 72.0% | 74.0% | **1.15** |
| **`Square-MH`** *(Multi-Modal)* | 68.0% | **76.0%** | 64.0% | 70.0% | **1.15** |
| **`LIBERO-10 Task 2`** *(Visual RGB)* | 94.0% | 92.0% | **96.0%** | 84.0% | **1.25** |

---

## 4. Inference Latency & Pareto Frontier Analysis (`NVIDIA GeForce RTX 3090`)

![Latency vs Success Pareto Frontier](figures/fig4_latency_vs_success_pareto.png)

| Benchmark | Modality | Vanilla DP (`DDIM-16`) | **HS-DP Steady (`2B` CFSG)** | **HS-DP Closed-Loop** | DP + BID (`ICLR'25`) | DP + TE (`Ta=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ToolHang-PH`** | Low-Dim | 16.66 ms | **17.88 ms** | **19.25 ms** | 45.24 ms (`2.35x`) | 145.52 ms (`7.56x`) |
| **`Square-PH`** | Low-Dim | 17.03 ms | **17.79 ms** | **20.29 ms** | 38.44 ms (`1.89x`) | 131.90 ms (`6.50x`) |
| **`Square-MH`** | Low-Dim | 16.73 ms | **17.76 ms** | **18.95 ms** | 37.27 ms (`1.97x`) | 132.11 ms (`6.97x`) |
| **`LIBERO-10 Task 8`** | Visual RGB | 17.89 ms | **27.53 ms** | **29.78 ms** | 43.00 ms (`1.44x`) | 142.10 ms (`4.77x`) |

---

## 5. Closed-Loop Rollback Diagnostic Traces

| ToolHang-PH (Slip Recovery) | Square-PH (Slip Recovery) |
| :---: | :---: |
| ![ToolHang-PH Rollback Trace](figures/fig6a_rollback_trace_tool_hang_ph.png) | ![Square-PH Rollback Trace](figures/fig6b_rollback_trace_square_ph.png) |

| Square-MH (Slip Recovery) | LIBERO-10 Task 8 (Visual Diagnosis) |
| :---: | :---: |
| ![Square-MH Rollback Trace](figures/fig6c_rollback_trace_square_mh.png) | ![LIBERO Task 8 Rollback Trace](figures/fig6d_rollback_trace_libero_task8.png) |
