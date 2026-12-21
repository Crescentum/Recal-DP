# 论文和代码对应关系

## C1　候选生成与同状态分叉

| 顺序 | 实现 | 阅读重点 |
|---|---|---|
| 1 | recovery/c1_experiments.py → rollout、run_fork | 触发、命令历史、固定时间预算、恢复仿真状态 |
| 2 | recovery/proposals.py → CausalTrigger、build_diverse_12_from_dp01 | 两次共享 DP 采样、四种编辑、六种物理原语 |
| 3 | recovery/stage2_collect.py → fork_stage2 | 两池共享前两条轨迹。分叉时保留队列、历史与后续采样随机流 |
| 4 | recovery/collect.py → branch | 执行候选，再交给原策略。保存不同步长的实际特征 |
| 5 | recovery/c1_reverse_ablation.py → controls | 正向、暂停、反向与两种夹爪指令的 3×2 对照 |
| 6 | recovery/c1_protocol.py → check_record、decode | 验证配置哈希、样本编号、共享候选及无干预回合 |
| 7 | recovery/c1_metrics.py → episode、uniform_oracle、analyze | 预算、随机子集期望、家族替换与双侧配对检验 |

图 1a 对应固定顺序的嵌套池。K=2 按定义等于 DP 首样本加反向松爪。表 1 对应六种原语。表 3 和 4 分别是候选覆盖和固定动作成功数。两者不可互换。

## C2　扰动数据与动力学预测

| 顺序 | 实现 | 阅读重点 |
|---|---|---|
| 1 | recovery/c2_train_collect.py | 分离开发和测试初始状态。每任务收集 20 个滑落点，每点 4 个探索分支 |
| 2 | recovery/gate3_ood_wm.py → sample_explore_chunk | 探索动作的生成方式。与评估池分开 |
| 3 | hs_dp/models/forward_world_model.py | 1、4、8 步预测头，视觉和本体位移，监测器 |
| 4 | recovery/c2_train_collect.py | 每批 435 个共享专家窗口，另 77 个按训练条件替换。最终轮 80 |
| 5 | recovery/c2_eval.py → evaluate_one_model_on_rows | 同分叉应用成对模型，独立读取每个候选实际后果 |
| 6 | recovery/c2_metrics.py → compute_fork_dynamics_metrics | 配对差异、事实误差、错配动作与常数响应参照 |
| 7 | recovery/c2_metrics.py → paired_seed_averaged_bootstrap | 同一状态先对 42、123、456 三个训练种子求均值，任务内配对重采样 10,000 次 |
| 8 | recovery/p1_workflow.py → validate_reports、build_p1_final_summary | 联合检查与判定，隔离测试样本、示教和校准记录 |

图 1b 与表 5 的主指标是 Diverse-12、视觉、8 步、外力覆盖结束后。平均降幅是任务降幅的等权平均。表 6 的正常探索对照只在开发任务运行。表 7 的 5-NN 使用 recovery/gate2_manifold.py 与 recovery/proposals.py 中的队列代理。表 2 的样本漏斗来自 P1 工作流。

## 共用基础设施

- hs_dp/train_libero_baseline_dp.py 训练实际控制策略。hs_dp/train_visual_stage_dp.py 提供视觉编码器。高层阶段控制器不参与当前动作选择。
- hs_dp/env/libero_adapter.py 实现干预。hs_dp/train_world_model.py 训练触发监测模型。C2 的专家与校准模型单独做成对训练。
- recovery/a3_step_reset.py、stage2b_protocol.py、phase1_a1_action_sensitivity.py 等早期模块仍被正式链路复用。文件名中的历史阶段不代表可以移除。
- scripts/run_c1_suite.sh、run_c2_suite.sh、run_p1_workflow.sh 是正式操作入口。run_p1_batch.sh 仅用于已生成冻结清单的原批次。
- study.py 是只读复核入口，不改变采集、训练和评估实现。
