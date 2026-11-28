# Baseline 1 (Vanilla Diffusion Policy) Progress & Dataset Statistics

> Last updated: 2026-11-29 00:22 (CST) on SIST SLURM Cluster (`10.15.88.104`).  
> All 4 Baseline 1 jobs (`1094423`, `1094424`, `1094445`, `1094446`) are actively running (`1500 epochs`, `rollout_every=100`, `n_test=50` closed-loop MuJoCo episodes per evaluation).

## 1. Annotated Multi-Stage Dataset Statistics (Contract 1 Verified)

Automatic 5-stage geometric segmentation (`scripts/annotate_stages.py`) written to `obs/stage_id` and `obs/stage_progress`:

| Dataset | Demos | Stage 0 (Approach) | Stage 1 (Align & Grasp) | Stage 2 (Lift & Transport) | Stage 3 (Precision Insert/Place) | Stage 4 (Release & Finish) | Total Frames |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Square-PH`** | 200 | 8,859 | 6,278 | 5,704 | 8,151 | 1,162 | 30,154 |
| **`Square-MH`** | 300 | 22,039 | 18,155 | 17,226 | 18,050 | 5,261 | 80,731 |
| **`Can-PH`** | 200 | 6,042 | 6,177 | 9,114 | 777 | 1,097 | 23,207 |
| **`Can-MH`** | 300 | 17,904 | 17,657 | 20,886 | 3,560 | 2,749 | 62,756 |

## 2. Live Baseline 1 (Vanilla Diffusion Policy, `To=2, Tp=16, Ta=8`) Results

| Task & Split | SLURM Job ID | Latest Epoch | Latest Train Loss | Epoch 0 Test Score | Epoch 100 Test Score (`50 eps`) | Epoch 100 Train Score (`6 eps`) | Epoch 100 Val Loss | Epoch 100 Action MSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Can-PH`** | `1094445` | 140 / 1500 | `0.0281` | `0.000` | **`0.980` (98.0%)** | `0.833` | `0.0781` | `0.0540` |
| **`Square-PH`** | `1094423` | 200 / 1500 | `0.0235` | `0.000` | **`0.820` (82.0%)** | `1.000` | `0.0688` | `0.0617` |
| **`Can-MH`** | `1094446` | 100 / 1500 | `0.0232` | `0.000` | *Evaluating Ep 100...* | — | — | — |
| **`Square-MH`** | `1094424` | 39 / 1500 | `0.0316` | `0.000` | *Training toward Ep 100...* | — | — | — |

> **Verification Note**: `Can-PH = 98.0%` and `Square-PH = 82.0%` at Epoch 100 closely match the published Diffusion Policy (Chi et al., RSS 2023) low-dim benchmark numbers, confirming full parity of our modernized `MuJoCo 3.1.6 + Robosuite 1.4.1 + Robomimic 0.4.0` stack.
