# C1 恢复候选覆盖与机制实验

在 Final2 根目录操作。脚本不自动提交下游任务。使用唯一的批次名，输出在 `results/c1_suite/<批次名>/`。这个目录会跟随项目已有软链接。旧协议结果不与重采结果配对。测试与训练只读共享示教及旧权重。

## 协议版本

`c1_fresh_v2` 将采集校验与离线统计分开。只编辑 `c1_metrics.py`、旧审计模块或提交脚本的队列与时长不会改变采集源码摘要。变更训练或仿真参数时仍须使用新批次名。旧的四臂入口已停用，六臂统一走 `collect`。不同版本不能合并。

## 设计与读数

- 主比较固定为同一报警分叉、同一剩余时限、共同后续随机状态下，Diverse-12 + FIFO 与 DP-12 + FIFO 的事后成功上限。共享 dp0、dp1，所有分支执行至成功、终止或达到统一时限。至多先执行 8 条恢复指令。未报警沿用原策略，未发生扰动也保留。报告每任务及合并配对胜负、百分点和双侧精确 McNemar p。上限只代表存在成功分支。
- 机制实验用反向、正向、暂停三种平移与松爪、保持前一夹爪命令两种控制交叉。反向松爪和暂停松爪复用原池对应分支，另加四条机制对照。这四条不计入候选池。相同命令可能使控制退化，因此另报平移或夹爪命令确实不同的子集。覆盖期标签只供回放统计。
- 预算 K 为 2、4、8、12，FIFO 始终额外保留。固定嵌套顺序为原池索引 0、11、2、6、1、5、8、10、3、4、7、9。对照为前 K 个普通 DP 抽样以及前 K−1 个普通抽样加 Reverse。顺序由开发经验确定，同时报告均匀无放回抽 K 个候选时的精确期望覆盖率，避免顺序主导判断。成功率期望是 0 到 1 的小数，不对期望值使用二元配对检验。
- 固定顺序的 K=2 恰好为 dp0 和 Reverse，与 DP-1 + Reverse 恒等。对应的配对比较标注为按设计重合，不作为优劣证据。与 DP-2 以及均匀子集的比较仍然有效。
- 每次分叉保存 last_cmd 和 reference_cmd。若没有上一条命令则采用 dp0 首条并记录来源。夹爪对照子集要求参考命令的夹爪值大于 0，平移子集要求参考命令前三维的二范数至少为 0.05。这里使用策略动作单位，标签只说明指令差异。强制覆盖或环境动力学仍可能改变实际执行结果。
- 家族消融包括仅留该组、删除该组、删除后用 dp2 起的独立普通抽样补足 12 条。子组与大组有重叠，独占救回数不能相加。删除而不补齐只用于诊断。各组索引见 recovery/c1_metrics.py 的 FAMILIES。
- 使用 OSMesa、独立环境、falling_edge、max_wait=8。前五个扰动初始态及首个 Clean 初始态重复检查前缀。每个触发分叉检查物理状态和观测的一步重放。已完成回合经摘要和数据文件校验后可续跑。分析分开统计扰动组和 Clean 组，配对检验以回合为单位，多组探索性消融不代表确认性显著性。

## 旧数据离线验证

```bash
bash scripts/run_c1_suite.sh legacy legacy_check01
```

只读取原 Stage 2/2B 六组结果，按任务输出预算和家族诊断。旧数据缺少新机制对照，不能用它验证六臂机制。L4 两种扰动复用相同初始态，分开报告。

## P0 新协议重采

```bash
bash scripts/run_c1_suite.sh audit dev01 libero2
bash scripts/run_c1_suite.sh audit dev01 libero3
sbatch scripts/run_c1_suite.sh collect dev01 libero2
sbatch scripts/run_c1_suite.sh collect dev01 libero3
```

待两个任务完成后执行汇总。

```bash
bash scripts/run_c1_suite.sh report dev01 libero2_slip libero3_slip
```

每个任务一次采集同时支持四项 P0。沿用 L2、L3 的冻结阈值 11.5334 和 5.7062，各用 25–49。支持追加 libero4、libero8 的 25–40 和 tool_hang 的 600000–600029。ToolHang 使用 late_slip。L4 跨扰动另用 `collect dev01 libero4 --impulse` 和 `report dev01 libero4_eef_impulse`。同一任务的两种扰动不允许混算。

## P1 新任务复核

预选 LIBERO-10 task 5 与 9。先检查历史使用记录。audit 检查示教、初始态数量、权重和匹配到的历史文件名，无法证明没有其他命名的历史实验。正式验证前确认没有用这些测试结果选择规则，固定两项任务，保留失败结果。

```bash
bash scripts/run_c1_suite.sh audit independent01 libero5
bash scripts/run_c1_suite.sh audit independent01 libero9
sbatch scripts/run_c1_suite.sh train independent01 libero5
sbatch scripts/run_c1_suite.sh train independent01 libero9
```

每任务单独训练 Vanilla DP、Stage-DP 视觉编码器及专家 WM。训练使用官方示教，示教编号与仿真初始态编号是两套索引。策略选择只用仿真 0–19 和末轮 0–24。训练成功后再标定。

可在 train 命令末尾追加 `dp`、`encoder` 或 `wm` 单跑一段，如 `sbatch scripts/run_c1_suite.sh train independent01 libero5 encoder`。默认 all 顺序训练三段。同一任务同一批次使用排他锁，分段执行时前一作业退出后再提交下一段。WM 要求编码器已有完成标记，标定要求三段都完成。单段中断后从该段第一个 epoch 重新训练。

```bash
sbatch scripts/run_c1_suite.sh calibrate independent01 libero5
sbatch scripts/run_c1_suite.sh calibrate independent01 libero9
```

标定只在 0–24 运行无恢复的 Slip 与 Clean。对真实发生覆盖且有可用窗口的回合取首次覆盖后第 9–28 步 wm_exo_k8 最大值的 25% 分位，四舍五入到四位。查看 models/<任务>/calibration.json 中的 clean_success、clean_alarm 和 usable_slip。没有可用事件则停止，不借用其他任务阈值。标定后冻结权重与阈值。只能将结果解释为固定方法在新任务上重新训练后的复现。

```bash
sbatch scripts/run_c1_suite.sh collect independent01 libero5
sbatch scripts/run_c1_suite.sh collect independent01 libero9
```

独立采集只用 25–49，两个任务均完成后执行下行。独立任务不可与开发组合并。

```bash
bash scripts/run_c1_suite.sh report independent01 libero5_slip libero9_slip
```

## 文件与恢复

每个任务的 runs/<任务>_<扰动>/config.json 固定权重哈希、源码、设备与样本范围。每个回合写 JSON，触发时另存 NPZ。summary_*.json 中 primary 是主比较，budgets、families、mechanism 为三组诊断。结果不完整时汇总报错。已存在的报告不会覆盖。中断后按同一批次名重新提交相应采集命令。改变配置或代码时用新批次名。训练按完成的模型阶段续跑，尚未完成的模型从头训练。

```bash
python -B -m unittest discover -s tests -p 'test_c1_suite.py'
```
