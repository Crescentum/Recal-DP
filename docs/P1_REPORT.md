# P1 独立验证汇总报告（LIBERO-5 & LIBERO-9｜`independent_new`）

- **历史暴露审查状态**：`independent_new`（`confirmatory=True`）
- **C1 候选覆盖判定**：`STRONG_REPLICATION`（`both_tasks_positive_and_pooled_mcnemar_p_lt_0.05`）
- **C2 动作后果判定**：`PASS_FULL`（`action_conditioned_relative_prediction_improved_positive_r2`）

## 1. C1 候选覆盖主表（Slip 全部 25 回合/任务，Diverse-12+FIFO vs DP-12+FIFO）
| Task | N | Triggers | FIFO | DP-12+FIFO | Diverse-12+FIFO | Wins/Losses | Δ (pp) | Exact McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| libero5 | 25 | 18 | 2 | 6 | 18 | 12/0 | +48.00 | 0.0005 |
| libero9 | 25 | 20 | 12 | 17 | 20 | 3/0 | +12.00 | 0.2500 |
| **Pooled** | 50 | 38 | 14 | 23 | 38 | 15/0 | **+30.00** | **0.0001** |

## 2. 事件漏斗表（总回合 → 实际滑落 → 触发 → 覆盖期内外 → 有效 K8 ≥ 2）
| Task | Total | Actual Slip | Alarm | Post-Ov | In-Ov | Early | No-Alarm | Valid K8 (Post-Ov) | Incomplete K8 Br (Post-Ov) | Clean Alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| libero5 | 25 | 25 | 18 | 15 | 3 | 0 | 7 | 15 | 0 | 1/25 |
| libero9 | 25 | 25 | 20 | 17 | 3 | 0 | 5 | 17 | 0 | 2/25 |
| pooled | 50 | 50 | 38 | 32 | 6 | 0 | 12 | 32 | 0 | 3/50 |

## 3. C2 动作后果预测主表（Post-Override，Diverse-12，Exo K8，3 种子均值 + 10,000 次分层配对 Bootstrap）
| Task | N_forks | RelDiff MSE (Expert → Post-Slip) | Δ & 95% CI | Rel Reduction | Single-Action MSE (Expert → Post-Slip) |
|---|---:|---|---|---:|---|
| libero5 | 15 | 1.1874 → 0.9013 | -0.2861 [-0.36848, -0.205132] | +24.09% | 1.6004 → 0.9710 |
| libero9 | 17 | 0.7929 → 0.5265 | -0.2665 [-0.30633, -0.22313] | +33.61% | 0.7919 → 0.4325 |
| **Equal-Task Mean** | 32 | 0.9902 → 0.7139 | -0.2763 [-0.32170917168597996, -0.22887335137299689] | **+28.85%** | 1.1961 → 0.7017 |

## 4. 下游在线选择独立汇报（固定全局 5NN 13-way；不从覆盖上限或 MSE 推导）
| Task | Train Seed | Arm | Slip Top-1 / N | Clean Top-1 / N | Mixed Forks (Post-Ov) | Pair Acc (Post-Ov) |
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
