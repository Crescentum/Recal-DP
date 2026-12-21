# Recal-DP: Diverse Recovery Actions and Post-Slip World Model Calibration for Diffusion Policies in Long-Horizon Robot Manipulation

Official codebase and standalone verification archive for **Diverse Recovery Actions and Post-Slip World Model Calibration for Diffusion Policies in Long-Horizon Robot Manipulation** (`Recal-DP`).

当前论文聚焦两个核心研究问题：**C1 异质恢复候选覆盖（Diverse Recovery Actions）** 与 **C2 滑落后世界模型校准（Post-Slip World Model Calibration）**。独立留出验证（P1）在 LIBERO-10 的任务 5 与任务 9 上完成，任务 2 与任务 3 用于开发阶段分析与探索来源对照（P0-A/B/C）。

## 快速只读核验（Quick Verification）

本仓库随附轻量只读证据包（`evidence/`）与完整校验清单（`docs/p1_sources.sha256`、`MANIFEST.sha256`）。在 Python 3.10+ 环境下即可直接复算论文 P1 核心指标，**无需 GPU、模型权重、第三方依赖或 Slurm**：

```bash
git clone https://github.com/Crescentum/Recal-DP.git
cd Recal-DP
python3 study.py verify
python3 study.py summary --json
python3 study.py map
```

### P1 独立留出验证核心结果（LIBERO-5 & LIBERO-9）

| 贡献点 | 核心问题 | 主要对照 | 实验单位 | P1 独立验证结果 |
|---|---|---|---|---|
| **C1** | 异质恢复候选池能否提供更多可恢复解？ | DP-12 + FIFO vs. Diverse-12 + FIFO（同分叉共享 `dp_0`、`dp_1`） | 50 个扰动回合（25/任务），另核对 50 个无扰动回合 | **23/50 → 38/50**（+30.0 pp，配对 15 胜 0 负，精确 McNemar `p = 0.000061`） |
| **C2** | 约 15% 滑落后转移替换能否改善不同动作的视觉后果预测？ | 纯专家训练（Expert）vs. 滑落后校准（Post-Slip），等预算固定第 80 轮 | 覆盖结束后 32 个有效分叉点（L5 15 + L9 17），每点 3 组配对种子 | 视觉 K8 动作差 MSE 任务等权平均降低 **28.85%**（L5 `-24.09%`，L9 `-33.61%`，95% CI `[-0.322, -0.229]`） |

> **结论边界说明**：C1 汇报的是同分叉候选池的覆盖上限（Oracle）；固定全局 5-NN 选择器（Post-Slip 3 种子平均）为 `52.7%`（对比 Expert `43.3%`），固定反向松爪原语为 `60.0%`，二者均仅允许单次干预。C2 比较的是同一分叉状态下的动作条件动力学预测误差，不直接等价于在线选择器一定选出最优动作。

## 从哪里读代码与报告

- [源码逐文件索引](docs/SOURCE_INDEX.md)：按正式模块、共享依赖、实验阶段和测试分类。
- [模块与论文图表对应关系](docs/CODE_MAP.md)：列出候选构造、配对训练、主指标和完整复现入口。
- [运行手册](docs/RUNBOOK.md)：区分无 GPU 核验、从零复现训练及历史脚本。
- [P1 独立验证汇总报告](docs/P1_REPORT.md)：包含任务分项、事件漏斗、95% Bootstrap 区间与逐种子下游结果。
- [P0-C 开发集探索来源对照](docs/P0C_REPORT.md)：比较滑落后转移（Post-Slip）与无扰动正常探索（Normal-Explore）。
- [冻结源码清单](docs/p1_sources.sha256)：记录生成 P1 主结果时的 33 个冻结实现文件 SHA-256。
- [环境版本记录](docs/cluster_versions.txt)：集群运行环境快照（安装方式见运行手册）。

## 目录结构

| 目录 / 文件 | 用途 |
|---|---|
| `study.py` | 零依赖只读核验入口（自动校验 `docs/p1_sources.sha256` 与 `MANIFEST.sha256` 并复算主指标） |
| `evidence/` | 随仓附带的轻量 P1 只读 JSON/MD 证据（不含 `.npz` / `.pt` / `.hdf5` 大文件） |
| `recovery/` | C1 候选生成与共享分叉、C2 采集/配对训练/评估、P1 工作流及历史研究模块 |
| `hs_dp/` | 基础 Diffusion Policy、视觉编码器、LIBERO/Robomimic 扰动环境与前向世界模型 |
| `scripts/` | C1、C2、P1 正式作业脚本及历史批处理 |
| `tests/` | 协议、统计、防泄漏与工作流单元测试（87 项） |
| `docs/` | 论文结果汇总、源码索引、运行手册与冻结哈希清单 |
| `contributions/` | 早期探索分析脚本（默认读取旧开发批次，不用于当前 P1 主表） |
| `legacy/` | 历史阶段归档文档与脚本 |
| `patches/` | 上游依赖兼容补丁 |

集群完整版运行目录从 `results/` 读取完整轨迹与权重；本开源仓从 `evidence/` 读取精简 JSON 证据以支持开箱即用的只读核验（不含数据集、模型权重、渲染资产与原始轨迹）。原先的早期首页保存在 [早期研究说明](docs/history/README_pilot.md)，旧方法、旧任务及旧渲染协议的数字不与当前 P1 合并。
