# 运行手册

## 无 GPU 核验

在工程根目录运行 python study.py verify。默认不写文件。脚本检查 33 个原始 P1 源文件，交接版还校验 MANIFEST.sha256。它比对每任务 25 组有扰动和无扰动初始状态，并从候选成功位重算 C1。C2 从报告逐状态误差按训练种子配对，校验 15 + 17 个分叉及任务等权降幅。逐回合误差在导出时保留六位小数。区间、模型和完整轨迹的重新评估使用原始实验代码。

若校验失败，先核对是否修改了冻结脚本、文件换行或记录。新试验应创建自己的批次和证据清单，不应重写已有结果的校验值。

## 集群上的正式批次

- C1 结果位于 results/c1_suite/independent01。开发任务为 results/c1_suite/dev01。
- C2 结果位于 results/c2_suite/c2_ind01。开发任务为 results/c2_suite/c2_dev01。
- 终稿汇总位于 results/c2_suite/c2_ind01/p1_summary/p1_final_summary.md。
- 交接版 evidence 仅包含只读核查所需的 JSON、配置、训练元数据和部分报告。完整模型与轨迹仍留在集群。
- 在集群原仓库可执行下方只读校验。最后一条通过清单核对原始模型与训练记录，交接版不包含这些文件。

```bash
python3 study.py verify
sha256sum -c results/c2_suite/c2_ind01/p1_schedule/sources.sha256
```

## 仿真与训练环境

在现有 Linux 环境从工程根目录执行下方命令。需要 Python 3.10、Torch、CUDA、MuJoCo、OSMesa 及本地 LIBERO。激活脚本从 env/hsdp 读取环境，把运行缓存写入 .runtime_cache。数据、模型、结果、日志和缓存均由外部数据目录提供。勿把运行目录复制进源码包。

```bash
source ./activate_hsdp.sh
python -B -m unittest tests.test_c1_suite tests.test_c2_suite tests.test_p1_workflow
```

在新机器安装时，将上游依赖恢复到 diffusion_policy、robomimic 和 third_party/LIBERO，补齐资产与初始状态。交接版 upstream_source 用于查阅源代码，不能代替完整依赖。scripts/setup_third_party.sh 记录了上游位置和兼容补丁，只适合新的空环境，依赖网络并会修改目录。上游分支可能变化，参考 docs/cluster_versions.txt 和 requirements.txt 核对版本。LIBERO 数据、训练标注与环境链接需另行准备。恢复环境后先检查对应任务的数据和路径，再开始训练。

## 新批次示例

这些步骤按顺序人工执行，每步等待相应作业完成。下方命令会用到 Slurm，不是只读入口。两个任务分别运行，从同一根目录提交。启用新编号前请确认没有同名目录。已经看过任务 5 和 9 的结果，再跑相同初始状态应标记为复现。

```bash
mkdir -p logs results/c1_suite
C1=repl_c1_02
C2=repl_c2_02
T=libero5  # 完成同一阶段后另做 libero9
sbatch scripts/run_c1_suite.sh train "$C1" "$T" all
# 也可依次运行 dp、encoder、wm 三个阶段。等待模型就绪
bash scripts/run_p1_workflow.sh submit_calibrate "$T" "$C1" "$C2"
# 待标定结束，按实际历史记录已暴露状态
bash scripts/run_p1_workflow.sh write_history "$T" true "Replication using previously evaluated states 25 to 49" "$C1" "$C2"
bash scripts/run_p1_workflow.sh submit_c1_collect "$T" "$C1" "$C2"
bash scripts/run_p1_workflow.sh submit_c2_collect "$T" "$C1" "$C2"
# C2 采集完成后
bash scripts/run_p1_workflow.sh submit_c2_train "$T" "$C1" "$C2"
# 两个任务的 C1 采集和 C2 训练均完成后，只执行一次
bash scripts/run_p1_workflow.sh submit_reports "$C1" "$C2"
# 等两份报告完成后
bash scripts/run_p1_workflow.sh summarize "$C1" "$C2"
```

## 历史实验

旧的 contributions/c1.py 和 contributions/c2.py 是早期数据入口。Stage、Gate、A3、P0-A/B 的各阶段结论不能拼接成独立测试。旧脚本可能依赖旧环境、作业号、已归档权重或特定分区。发布版对历史路径做了变量替换。所有公式及主表均以当前冻结入口为准。
