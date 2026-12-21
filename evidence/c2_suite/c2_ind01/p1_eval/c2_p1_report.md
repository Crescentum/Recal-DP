# C2 evaluation (p1 | independent_new)

**主判定（Section 4 Gate）**：`PASS_FULL`（`claim_scope=action_conditioned_relative_prediction_improved_positive_r2`）
- 主指标（Diverse-12, `main_post_override`, `exo K8 rel_diff_mse`）任务等权相对降幅：**+28.85%**，配对差值 95% CI = `[-0.32170917168597996, -0.22887335137299689]`

Primary contrast **post_slip_vs_expert**. Independent cohort.
## 对比：`post_slip_vs_expert`（`main_post_override`，Diverse-12，Exo K8）
| Task | N_forks | RelDiff MSE (A → B) | Δ & 95% CI | Rel Reduction | Single-Action MSE (A → B) |
|---|---:|---|---|---:|---|
| libero5 | 15 | 1.1874 → 0.9013 | -0.2861 [-0.36848, -0.205132] | +24.09% | 1.6004 → 0.9710 |
| libero9 | 17 | 0.7929 → 0.5265 | -0.2665 [-0.30633, -0.22313] | +33.61% | 0.7919 → 0.4325 |
| **Equal-Task Mean** | 32 | 0.9902 → 0.7139 | -0.2763 [-0.32170917168597996, -0.22887335137299689] | **+28.85%** | 1.1961 → 0.7017 |

### 无扰动副作用检查（`clean_alarm`，Diverse-12 Joint K8 Single-Action MSE）
- `libero5` (n_clean_forks=1): 5.8137 → 5.6982 (Δ=-0.1155)
- `libero9` (n_clean_forks=2): 0.9493 → 0.9931 (Δ=+0.0438)


## Secondary checks

| Task | Training seed | Arm | Slip Top-1 / N | Clean Top-1 / N | Mixed forks | Pair accuracy |
|---|---:|---|---:|---:|---:|---:|
| libero5 | 42 | expert | 9/25 | 25/25 | 15 | 0.6133 |
| libero5 | 42 | post_slip | 12/25 | 24/25 | 15 | 0.5879 |
| libero5 | 123 | expert | 7/25 | 24/25 | 15 | 0.4975 |
| libero5 | 123 | post_slip | 10/25 | 25/25 | 15 | 0.4865 |
| libero5 | 456 | expert | 9/25 | 25/25 | 15 | 0.5863 |
| libero5 | 456 | post_slip | 12/25 | 25/25 | 15 | 0.5708 |
| libero9 | 42 | expert | 14/25 | 22/25 | 14 | 0.5869 |
| libero9 | 42 | post_slip | 16/25 | 22/25 | 14 | 0.6076 |
| libero9 | 123 | expert | 13/25 | 22/25 | 14 | 0.4393 |
| libero9 | 123 | post_slip | 15/25 | 22/25 | 14 | 0.5573 |
| libero9 | 456 | expert | 13/25 | 22/25 | 14 | 0.5742 |
| libero9 | 456 | post_slip | 14/25 | 22/25 | 14 | 0.4579 |