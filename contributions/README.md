> **历史入口**　下文对应早期实验。当前 C1/C2 主表、方法和复核命令见[项目首页](../README.md)。

# 受扰动后的扩散策略恢复研究

本目录收录候选生成和动力学校准两条实验线的入口。原始实现保留在 `recovery/`、`hs_dp/` 与 `scripts/`，两条实验线共用同一套环境、分叉和评分代码。由此可分别追问“动作池里有没有恢复解”和“校准能否提高模型预测与动作排序质量”。下一步见 [研究计划](NEXT_PHASE.md)。

## 先复核现有结果

在项目根目录执行。以下命令只需要 Python 3.10 或更新版本的标准库，无需 GPU、仿真器、网络或模型权重。

```bash
python contributions/c1.py
python contributions/c1.py --mode clean
python contributions/c2.py
```

C1 从每个初始状态的 JSON 逐条重算两类候选覆盖率、独占成功数和精确双侧 McNemar 检验。C2 核对训练缓存摘要、配对元数据、权重摘要和报告，按任务合并配对胜负。脱离集群时 C2 使用已保存的评分报告，不能据此重新计算权重预测。原始评估和配对复训分开报告。

## C1　异质候选扩大了哪些任务的恢复空间

| 任务 | 回合数 | FIFO | 普通 12 + FIFO 上限 | 异质 12 + FIFO 上限 | 固定反向原语 |
|---|---:|---:|---:|---:|---:|
| LIBERO-2 滑落 | 25 | 16 | 19 | 22 | 19 |
| LIBERO-3 滑落 | 25 | 14 | 19 | 22 | 20 |
| LIBERO-4 滑落 | 16 | 1 | 4 | 8 | 6 |
| LIBERO-4 侧向位移 | 16 | 1 | 1 | 6 | 4 |
| LIBERO-8 滑落 | 16 | 7 | 10 | 10 | 7 |
| ToolHang | 30 | 16 | 21 | 21 | 14 |

同一触发点保存仿真状态，在相同剩余时限下执行 8 步候选并交回冻结 DP。两组共享前两条 DP 抽样和后续采样随机状态。保留原 FIFO 作为额外选项，未触发的回合沿用 FIFO 结果。Oracle 只回答池中是否存在能成功的分支。固定反向原语仍使用 WM 报警，是查看数据后发现的探索性基线。LIBERO-4 两种扰动复用初始状态，不应当作独立样本合并。

- 触发与候选见 `recovery/proposals.py` 中的 `CausalTrigger`、`sample_dp12_and_diverse12` 和 `build_diverse_12_from_dp01`。异质池包括 2 个普通样本，3 个噪声变体，1 个排斥 FIFO 的变体，6 个物理原语。反向原语取最近平移指令的 −0.6 倍，旋转归零，保持开爪。
- 执行与检查见 `recovery/stage2_collect.py` 的 `fork_stage2`、`recovery/collect.py` 的 `branch` 和 `scripts/settled_replay.py` 的 `ForkState`。每个分叉最多实际执行 23 条不同分支。队列为空时 FIFO 复用第一条 DP 抽样。
- 两任务合计的上限提高 6/50，配对胜负为 6/0，未校正 p=0.03125。两任务均无新增覆盖的情况也存在，详见 ToolHang 和 LIBERO-8。该检验针对候选覆盖，不代表部署策略的成功率。

## C2　无成功标签的扰动后动力学校准

| 滑落任务 | 参数更新次数 | K8 MSE，Clean → OOD | 12 路排序准确率 | 13 路任务成功数 |
|---|---:|---:|---:|---:|
| LIBERO-2 | 2,080 | 1.1931 → 0.9949 | 50.89% → 55.99% | 16 → 17 |
| LIBERO-3 | 1,920 | 0.7077 → 0.5006 | 41.05% → 62.25% | 12 → 14 |

同一任务内训练两个独立模型，共用初始化、归一化、前 435 个专家样本的抽样顺序和优化步数。最后 77 个样本分别来自专家数据或扰动后真实转移。每批 512 个样本，OOD 比例为 77/512。两组都固定取第 80 轮，OOD 验证误差不参与选模。无扰动测试两组均为 47/50。滑落条件下 OOD 相对 Clean 为 9 胜 6 负，净增 3/50，p=0.607。当前只做了一个训练随机种子的配对实验。

- 数据由 `recovery/gate3_ood_wm.py` 中的 `collect_post_slip_rollouts` 产生。每任务实际取 0–19 共 20 个滑落状态，每个状态 4 分支、每分支最多 32 步。按初始状态划分训练和验证。训练不使用奖励或最终成功标签。检测阈值沿用 0–24 标定，评估为 25–49。在线触发只看 WM 分数，环境标记仅用于离线采集和诊断。
- `hs_dp/models/forward_world_model.py` 实现动作条件增量预测，`hs_dp/train_world_model.py` 负责视觉特征和多步训练窗口。配对入口在 `recovery/stage2b_audit.py` 的 `train_pair` 和 `validate_pair`，共用 `gate3_ood_wm.train_ood_wm`。
- `recovery/stage2_eval.py` 使用标准化外部观测特征空间中的全局 5NN 距离。K8 MSE 为标准化状态增量误差。12 路排序准确率只对同一分叉内同时存在成功和失败候选的回合取平均。13 路选择包含因果 FIFO 代理。不要将这里的 31/50 与旧版按验证集选模的 33/50 混作同一模型。

## 复现实验

在原集群项目根目录操作。先创建 `logs/`，确认可用的 Slurm 分区和 GPU 型号。以下命令会申请计算资源，普通复核无需运行。

```bash
mkdir -p logs
sbatch contributions/run.sh c1 libero2
sbatch contributions/run.sh c1 libero3
sbatch contributions/run.sh c2
```

C1 每个作业重新仿真一个任务，使用冻结阈值 11.5334 和 5.7062、Falling-Edge、最多等待 8 步。扰动回合 670 步，正常回合 520 步。C2 独立使用已有的分叉和扰动后缓存，重新训练两对模型后评分，无需等待上述 C1 重采集。新结果写入 `results/contributions/<实验>_<作业号>/`。C2 在此目录副本评分，不覆盖原报告。若需测试新采集的配对结果，显式指定新的目录，避免混用两批样本。

### 外部依赖与边界

- 桌面包不包含仿真资产、原始示教、模型权重、CUDA 环境或第三方仓库。保留了实验复核需要的分支 JSON、候选特征 NPZ、配对训练缓存、评分报告及配对元数据。NPZ 存的是离散步长特征与动作，不是完整视频或全程状态。
- 集群复现依赖 `activate_hsdp.sh`、`env/hsdp`、`requirements.txt` 和 `scripts/setup_third_party.sh` 所列的 Diffusion Policy、robomimic、LIBERO 及兼容补丁。安装脚本部分跟踪上游分支，新机器需核对版本。优先使用原集群的现成环境。
- 对于任务 i=2,3，需挂载 `data/libero/libero_10` 和以下权重目录下的文件。旧 OOD 模型不用于配对复训的初始化。

```text
checkpoints/baseline1_dp_libero_10_task{i}_visual/best.pt
checkpoints/visual_stage_dp_libero_10_task{i}/latest.pt
checkpoints/visual_high_level_libero_10_task{i}/visual_full_memory_dual_head_best.pt
checkpoints/world_model_libero_10_task{i}_stage_dp_seed42/best.pt
```

- 在配置完成的环境中运行 `python -B -m unittest discover -s tests`。旧实验来自不同时间的代码版本，保存的源文件摘要用于溯源。当前源码包含后续补充的诊断与防泄漏检查。
- LIBERO-2 的 32 和 49 两条扰动时间未通过严格回放验证，实际发生率及触发召回率应保留未知。全样本成功率使用已记录的真实分支结局。不可删除这两条记录，或把缺失时间当作未扰动。
