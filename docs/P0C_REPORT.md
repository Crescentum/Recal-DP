# C2 evaluation (p0c | development)

**主判定（Section 4 Gate）**：`PASS_FULL`（`claim_scope=action_conditioned_relative_prediction_improved_positive_r2`）
- 主指标（Diverse-12, `main_post_override`, `exo K8 rel_diff_mse`）任务等权相对降幅：**+14.99%**，配对差值 95% CI = `[-0.1626132865511169, -0.09217450264340571]`

Primary contrast **post_slip_vs_normal_explore**. Non-confirmatory analysis.
Post-slip vs normal exploration (separate from the expert comparison) {'post_slip_better_both_tasks': True, 'ci_supports_reduction': True}
## 对比：`post_slip_vs_expert`（`main_post_override`，Diverse-12，Exo K8）
| Task | N_forks | RelDiff MSE (A → B) | Δ & 95% CI | Rel Reduction | Single-Action MSE (A → B) |
|---|---:|---|---|---:|---|
| libero2 | 16 | 0.9471 → 0.6904 | -0.2567 [-0.332662, -0.183042] | +27.10% | 1.0778 → 0.7102 |
| libero3 | 15 | 0.8514 → 0.7015 | -0.1499 [-0.208854, -0.090108] | +17.61% | 0.6892 → 0.5341 |
| **Equal-Task Mean** | 31 | 0.8992 → 0.6959 | -0.2033 [-0.2498964463973698, -0.15599691942672977] | **+22.35%** | 0.8835 → 0.6221 |

### 无扰动副作用检查（`clean_alarm`，Diverse-12 Joint K8 Single-Action MSE）
- `libero2` (n_clean_forks=3): 1.1072 → 1.1024 (Δ=-0.0048)
- `libero3` (n_clean_forks=7): 1.0042 → 0.8932 (Δ=-0.1110)

## 对比：`post_slip_vs_normal_explore`（`main_post_override`，Diverse-12，Exo K8）
| Task | N_forks | RelDiff MSE (A → B) | Δ & 95% CI | Rel Reduction | Single-Action MSE (A → B) |
|---|---:|---|---|---:|---|
| libero2 | 16 | 0.8763 → 0.6904 | -0.1859 [-0.245468, -0.130815] | +21.21% | 0.9648 → 0.7102 |
| libero3 | 15 | 0.7689 → 0.7015 | -0.0674 [-0.109084, -0.026165] | +8.76% | 0.6062 → 0.5341 |
| **Equal-Task Mean** | 31 | 0.8226 → 0.6959 | -0.1266 [-0.1626132865511169, -0.09217450264340571] | **+14.99%** | 0.7855 → 0.6221 |

### 无扰动副作用检查（`clean_alarm`，Diverse-12 Joint K8 Single-Action MSE）
- `libero2` (n_clean_forks=3): 1.0683 → 1.1024 (Δ=+0.0341)
- `libero3` (n_clean_forks=7): 0.9024 → 0.8932 (Δ=-0.0092)

## 对比：`normal_explore_vs_expert`（`main_post_override`，Diverse-12，Exo K8）
| Task | N_forks | RelDiff MSE (A → B) | Δ & 95% CI | Rel Reduction | Single-Action MSE (A → B) |
|---|---:|---|---|---:|---|
| libero2 | 16 | 0.9471 → 0.8763 | -0.0708 [-0.140749, -0.006583] | +7.48% | 1.0778 → 0.9648 |
| libero3 | 15 | 0.8514 → 0.7689 | -0.0825 [-0.109748, -0.053582] | +9.69% | 0.6892 → 0.6062 |
| **Equal-Task Mean** | 31 | 0.8992 → 0.8226 | -0.0767 [-0.11440604935414875, -0.04163011366754169] | **+8.58%** | 0.8835 → 0.7855 |

### 无扰动副作用检查（`clean_alarm`，Diverse-12 Joint K8 Single-Action MSE）
- `libero2` (n_clean_forks=3): 1.1072 → 1.0683 (Δ=-0.0389)
- `libero3` (n_clean_forks=7): 1.0042 → 0.9024 (Δ=-0.1018)


## Secondary checks

| Task | Training seed | Arm | Slip Top-1 / N | Clean Top-1 / N | Mixed forks | Pair accuracy |
|---|---:|---|---:|---:|---:|---:|
| libero2 | 42 | expert | 15/25 | 24/25 | 12 | 0.62 |
| libero2 | 42 | post_slip | 16/25 | 24/25 | 12 | 0.6855 |
| libero2 | 42 | normal_explore | 13/25 | 24/25 | 12 | 0.5938 |
| libero2 | 123 | expert | 15/25 | 24/25 | 12 | 0.4559 |
| libero2 | 123 | post_slip | 16/25 | 24/25 | 12 | 0.5802 |
| libero2 | 123 | normal_explore | 13/25 | 24/25 | 12 | 0.3535 |
| libero2 | 456 | expert | 14/25 | 24/25 | 12 | 0.4734 |
| libero2 | 456 | post_slip | 11/25 | 24/25 | 12 | 0.4382 |
| libero2 | 456 | normal_explore | 11/25 | 24/25 | 12 | 0.4316 |
| libero3 | 42 | expert | 13/25 | 24/25 | 13 | 0.3462 |
| libero3 | 42 | post_slip | 11/25 | 25/25 | 13 | 0.4301 |
| libero3 | 42 | normal_explore | 14/25 | 24/25 | 13 | 0.5181 |
| libero3 | 123 | expert | 14/25 | 25/25 | 13 | 0.4368 |
| libero3 | 123 | post_slip | 14/25 | 24/25 | 13 | 0.409 |
| libero3 | 123 | normal_explore | 14/25 | 23/25 | 13 | 0.4437 |
| libero3 | 456 | expert | 15/25 | 25/25 | 13 | 0.4199 |
| libero3 | 456 | post_slip | 16/25 | 25/25 | 13 | 0.4549 |
| libero3 | 456 | normal_explore | 11/25 | 24/25 | 13 | 0.371 |