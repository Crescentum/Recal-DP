# 源码索引

本表按用途导航到每一份项目 Python 和 Shell 源码。第三方依赖另列在交接包的 upstream_source。冻结列仅表示是否列入 P1 源码清单。其他文件可能仍是运行所需依赖。每个 Python 文件最多显示四个顶层类或函数。

## 核验入口与主测试（5）

| 文件 | 冻结 | 类、函数或脚本类型 |
|---|---|---|
| [activate_hsdp.sh](../activate_hsdp.sh) | — | Bash |
| [study.py](../study.py) | — | `require` · `load` · `check_files` · `p_exact` |
| [tests/test_c1_suite.py](../tests/test_c1_suite.py) | — | `C1SuiteTests` · `episode` |
| [tests/test_c2_suite.py](../tests/test_c2_suite.py) | — | `TestC2Suite` |
| [tests/test_p1_workflow.py](../tests/test_p1_workflow.py) | — | `TestP1Workflow` |

## C1 候选覆盖（6）

| 文件 | 冻结 | 类、函数或脚本类型 |
|---|---|---|
| [recovery/c1_experiments.py](../recovery/c1_experiments.py) | 是 | `array_hash` · `source_hash` · `checkpoint_paths` · `inspect_task` |
| [recovery/c1_metrics.py](../recovery/c1_metrics.py) | 是 | `paired` · `uniform_oracle` · `episode` · `analyze` |
| [recovery/c1_protocol.py](../recovery/c1_protocol.py) | 是 | `require` · `read` · `digest` · `cohort` |
| [recovery/c1_reverse_ablation.py](../recovery/c1_reverse_ablation.py) | 是 | `build_reverse_open_chunk` · `build_forward_open_chunk` · `build_reverse_keep_grip_chunk` · `build_pause_open_chunk` |
| [recovery/proposals.py](../recovery/proposals.py) | 是 | `CausalTrigger` · `clip_action` · `build_diverse_12_from_dp01` · `build_noisy_s08_a` |
| [scripts/run_c1_suite.sh](../scripts/run_c1_suite.sh) | 是 | Slurm |

## C2 配对训练与评估（4）

| 文件 | 冻结 | 类、函数或脚本类型 |
|---|---|---|
| [recovery/c2_eval.py](../recovery/c2_eval.py) | 是 | `load_c1_run_for_c2` · `check_arrays` · `check_pair_files` · `build_expert_bank_from_root` |
| [recovery/c2_metrics.py](../recovery/c2_metrics.py) | 是 | `file_sha256` · `require` · `exact_mcnemar` · `classify_fork_stratum` |
| [recovery/c2_train_collect.py](../recovery/c2_train_collect.py) | 是 | `resolve_task_checkpoints` · `locked` · `frozen_weights` · `checked_cache` |
| [scripts/run_c2_suite.sh](../scripts/run_c2_suite.sh) | 是 | Slurm |

## P1 跨任务验证（3）

| 文件 | 冻结 | 类、函数或脚本类型 |
|---|---|---|
| [recovery/p1_workflow.py](../recovery/p1_workflow.py) | 是 | `publish` · `write_json` · `valid_tag` · `scan_historical_clues` |
| [scripts/run_p1_batch.sh](../scripts/run_p1_batch.sh) | 是 | Slurm |
| [scripts/run_p1_workflow.sh](../scripts/run_p1_workflow.sh) | 是 | Bash |

## 冻结的共享依赖（20）

| 文件 | 冻结 | 类、函数或脚本类型 |
|---|---|---|
| [hs_dp/env/libero_adapter.py](../hs_dp/env/libero_adapter.py) | 是 | `LiberoStageLowdimDataset` · `LiberoMultimodalDataset` · `LiberoHSDPWrapper` · `get_hsdp_root` |
| [hs_dp/env/perturbation_wrapper.py](../hs_dp/env/perturbation_wrapper.py) | 是 | `PerturbationEnvWrapper` |
| [hs_dp/eval_hsdp_closed_loop.py](../hs_dp/eval_hsdp_closed_loop.py) | 是 | `OracleStagePredictor` · `load_low_level_policy` · `load_high_level_net` · `main` |
| [hs_dp/eval_libero_closed_loop.py](../hs_dp/eval_libero_closed_loop.py) | 是 | `_NullHighLevelNet` · `LiberoOracleStagePredictor` · `load_lowdim_models` · `load_visual_models` |
| [hs_dp/eval_peer_baselines.py](../hs_dp/eval_peer_baselines.py) | 是 | `UnifiedBasePolicyAdapter` · `select_bid_chunk` · `load_robomimic_b1` · `load_libero_b1` |
| [hs_dp/eval_stage_correction.py](../hs_dp/eval_stage_correction.py) | 是 | `create_lowdim_env` · `load_lowdim` · `load_visual` · `surprise` |
| [hs_dp/models/forward_world_model.py](../hs_dp/models/forward_world_model.py) | 是 | `_ResidualMLPHead` · `ActionConditionedWorldModel` · `CausalWorldModelMonitor` · `load_world_model` |
| [hs_dp/train_fair_vanilla_dp.py](../hs_dp/train_fair_vanilla_dp.py) | 是 | `FairVanillaDiffusionLowdimPolicy` · `main` |
| [hs_dp/train_libero_baseline_dp.py](../hs_dp/train_libero_baseline_dp.py) | 是 | `VanillaDiffusionPolicyLibero` · `eval_closed_loop` · `main` |
| [hs_dp/train_visual_stage_dp.py](../hs_dp/train_visual_stage_dp.py) | 是 | `main` |
| [hs_dp/train_world_model.py](../hs_dp/train_world_model.py) | 是 | `MultiHorizonTransitionDataset` · `split_episodes` · `load_robomimic_episodes` · `extract_visual_keypoints_batch` |
| [recovery/a3_step_reset.py](../recovery/a3_step_reset.py) | 是 | `new_visual_env` · `scene_hash` |
| [recovery/collect.py](../recovery/collect.py) | 是 | `Alarm` · `write_json` · `sample` · `features` |
| [recovery/gate2_manifold.py](../recovery/gate2_manifold.py) | 是 | `save_json` · `concordance` · `spearman_corr` · `load_fork_records` |
| [recovery/gate3_ood_wm.py](../recovery/gate3_ood_wm.py) | 是 | `resolve_baseline_wm` · `sample_explore_chunk` · `collect_post_slip_rollouts` · `split_segments_by_seed` |
| [recovery/phase1_a1_action_sensitivity.py](../recovery/phase1_a1_action_sensitivity.py) | 是 | `compute_action_contrast_metrics` · `predict_horizon_batch` · `evaluate_model_action_sensitivity` · `resolve_models_for_task` |
| [recovery/stage2_collect.py](../recovery/stage2_collect.py) | 是 | `resolve_provenance` · `fork_stage2` · `collect_one` · `main` |
| [recovery/stage2_eval.py](../recovery/stage2_eval.py) | 是 | `exact_mcnemar_p` · `wilson_ci95` · `compute_recovery_utilization` · `paired_comparison` |
| [recovery/stage2b_protocol.py](../recovery/stage2b_protocol.py) | 是 | `digest` · `check_train_range` · `check_seeds` · `read_segments` |
| [scripts/settled_replay.py](../scripts/settled_replay.py) | 是 | `ForkState` · `SettledReplay` |

## 基础模型、环境与历史策略（22）

| 文件 | 冻结 | 类、函数或脚本类型 |
|---|---|---|
| [hs_dp/__init__.py](../hs_dp/__init__.py) | — | 包入口或模块级脚本 |
| [hs_dp/controller/__init__.py](../hs_dp/controller/__init__.py) | — | 包入口或模块级脚本 |
| [hs_dp/controller/hierarchical_controller.py](../hs_dp/controller/hierarchical_controller.py) | — | `HierarchicalController` · `VisualHierarchicalController` |
| [hs_dp/controller/stage_correction.py](../hs_dp/controller/stage_correction.py) | — | `SurpriseGate` · `RecoveryMixin` · `LowdimRecovery` · `VisualRecovery` |
| [hs_dp/env/__init__.py](../hs_dp/env/__init__.py) | — | 包入口或模块级脚本 |
| [hs_dp/eval_fair_vanilla_dp.py](../hs_dp/eval_fair_vanilla_dp.py) | — | `main` |
| [hs_dp/eval_gated_decoding.py](../hs_dp/eval_gated_decoding.py) | — | `sample_stage_dp_chunks_lowdim` · `sample_stage_dp_chunks_visual` · `select_bid_from_pools` · `build_stage_ids` |
| [hs_dp/eval_progress_dp.py](../hs_dp/eval_progress_dp.py) | — | `main` |
| [hs_dp/models/__init__.py](../hs_dp/models/__init__.py) | — | 包入口或模块级脚本 |
| [hs_dp/models/high_level_stage_progress_net.py](../hs_dp/models/high_level_stage_progress_net.py) | — | `StageProgressDataset` · `HighLevelStageProgressNet` |
| [hs_dp/models/high_level_visual_net.py](../hs_dp/models/high_level_visual_net.py) | — | `VisualStageProgressDataset` · `VisualHighLevelStageProgressNet` |
| [hs_dp/models/progress_conditioned_unet1d.py](../hs_dp/models/progress_conditioned_unet1d.py) | — | `ProgressConditionedUnet1D` · `ProgressDiffusionUnetLowdimPolicy` · `GlobalProgressGRU` |
| [hs_dp/models/stage_conditioned_unet1d.py](../hs_dp/models/stage_conditioned_unet1d.py) | — | `StageConditionedUnet1D` |
| [hs_dp/models/visual_encoder.py](../hs_dp/models/visual_encoder.py) | — | `CropRandomizer` · `SpatialSoftmax` · `ResNet18SpatialEncoder` · `MultiViewVisualObsEncoder` |
| [hs_dp/plot_rollback_diagnosis.py](../hs_dp/plot_rollback_diagnosis.py) | — | `plot_episode_trace` |
| [hs_dp/policy/__init__.py](../hs_dp/policy/__init__.py) | — | 包入口或模块级脚本 |
| [hs_dp/policy/stage_dp_lowdim_policy.py](../hs_dp/policy/stage_dp_lowdim_policy.py) | — | `StageDiffusionUnetLowdimPolicy` |
| [hs_dp/policy/stage_dp_visual_policy.py](../hs_dp/policy/stage_dp_visual_policy.py) | — | `StageDiffusionUnetVisualPolicy` |
| [hs_dp/train_high_level.py](../hs_dp/train_high_level.py) | — | `evaluate_model` · `train_one_variant` · `main` |
| [hs_dp/train_progress_dp.py](../hs_dp/train_progress_dp.py) | — | `GlobalProgressWrapperDataset` · `GlobalProgressSeqDataset` · `train_progress_predictor` · `main` |
| [hs_dp/train_stage_dp.py](../hs_dp/train_stage_dp.py) | — | `main` |
| [hs_dp/train_visual_high_level.py](../hs_dp/train_visual_high_level.py) | — | `evaluate_visual_model` · `train_variant` · `main` |

## 早期实验及可复用模块（17）

| 文件 | 冻结 | 类、函数或脚本类型 |
|---|---|---|
| [recovery/__init__.py](../recovery/__init__.py) | — | 包入口或模块级脚本 |
| [recovery/a3_step1_audit.py](../recovery/a3_step1_audit.py) | — | `array_sha256` · `obs_sha256` · `collect_runtime_provenance` · `trace_prefix_to_fork` |
| [recovery/a3_step2_expand.py](../recovery/a3_step2_expand.py) | — | `checked_model` · `verify_audit` · `validate_runtime` · `check_audited_seed` |
| [recovery/a3_step3_b_crossval.py](../recovery/a3_step3_b_crossval.py) | — | `frozen_step3_configs` · `predict_k8_or_causal_k16_bundle` · `extract_a3_realized_bundle` · `evaluate_a3_track_with_b_rules` |
| [recovery/analyze.py](../recovery/analyze.py) | — | `save` · `mean` · `load` · `features` |
| [recovery/gate1_headroom.py](../recovery/gate1_headroom.py) | — | `clip_action` · `build_diverse_candidates` · `fork_diverse` · `run_episode` |
| [recovery/phase1_a3_horizon.py](../recovery/phase1_a3_horizon.py) | — | `LongHorizonWorldModel` · `load_k16_world_model` · `populate_k16_norm_buffers` · `eval_k16_loader` |
| [recovery/phase1_cache.py](../recovery/phase1_cache.py) | — | `ForkTransitions` · `cache_path` · `config` · `load_cached_post_slip_segments` |
| [recovery/phase2_eval_scoring.py](../recovery/phase2_eval_scoring.py) | — | `evaluate_scoring_track` · `strip_private` · `pool_track_reports` · `print_phase2_table` |
| [recovery/phase2_progress_scoring.py](../recovery/phase2_progress_scoring.py) | — | `ScoreConfig` · `ProgressAwareScorer` · `build_progress_stage_expert_bank` · `knn_query_bank` |
| [recovery/stage1_timing.py](../recovery/stage1_timing.py) | — | `override_overlap` · `run_seed_timing` · `summarize_stage1` · `main` |
| [recovery/stage2b_audit.py](../recovery/stage2b_audit.py) | — | `validate_pair` · `train_pair` · `replay` · `main` |
| [recovery/stage2b_summary.py](../recovery/stage2b_summary.py) | — | `extract` · `paired` · `summarize` · `main` |
| [recovery/stage2c.py](../recovery/stage2c.py) | — | `choose` · `uncertainty` · `factual` · `record` |
| [recovery/stage2c_replay.py](../recovery/stage2c_replay.py) | — | `replay` |
| [recovery/step1_eval_scoring.py](../recovery/step1_eval_scoring.py) | — | `build_expert_bank_with_progress` · `knn_dist_and_progress` · `build_fifo_chunk` · `predict_13_candidates` |
| [recovery/verify_wm.py](../recovery/verify_wm.py) | — | `evaluate` |

## 其他单元测试（10）

| 文件 | 冻结 | 类、函数或脚本类型 |
|---|---|---|
| [tests/__init__.py](../tests/__init__.py) | — | 包入口或模块级脚本 |
| [tests/test_a3_followup.py](../tests/test_a3_followup.py) | — | `_DummyRefWM` · `TestA3FollowUp` |
| [tests/test_phase1_dynamics.py](../tests/test_phase1_dynamics.py) | — | `TestPhase1Dynamics` |
| [tests/test_phase1_repair.py](../tests/test_phase1_repair.py) | — | `Phase1Repair` · `fixtures` · `loader` |
| [tests/test_phase2_scoring.py](../tests/test_phase2_scoring.py) | — | `TestPhase2ProgressScoring` |
| [tests/test_recovery.py](../tests/test_recovery.py) | — | `Tests` · `make` |
| [tests/test_stage1_stage2.py](../tests/test_stage1_stage2.py) | — | `TestStage1Stage2` |
| [tests/test_stage2b.py](../tests/test_stage2b.py) | — | `_DummyWM` · `TestStage2B` |
| [tests/test_stage2b_audit.py](../tests/test_stage2b_audit.py) | — | `TestStage2BAudit` · `config` · `fork` · `evaluate` |
| [tests/test_stage2c.py](../tests/test_stage2c.py) | — | `TestStage2C` |

## 辅助脚本与旧流程（45）

| 文件 | 冻结 | 类、函数或脚本类型 |
|---|---|---|
| [scripts/annotate_libero_stages.py](../scripts/annotate_libero_stages.py) | — | `segment_two_subgoal_demo` · `segment_single_subgoal_demo` · `annotate_task` · `main` |
| [scripts/annotate_stages.py](../scripts/annotate_stages.py) | — | `segment_trajectory` · `annotate_hdf5` |
| [scripts/audit_stage_pairs.py](../scripts/audit_stage_pairs.py) | — | `audit` |
| [scripts/bench_same_gpu_latency.py](../scripts/bench_same_gpu_latency.py) | — | `summarize_ms` · `bench_lowdim_hsdp` · `bench_visual_hsdp` · `run_peer_cmd` |
| [scripts/compute_reviewer_stats.py](../scripts/compute_reviewer_stats.py) | — | `wilson_ci` · `mcnemar_exact_p` · `fmt_ci` · `load_json` |
| [scripts/diagnose_gate_auroc.py](../scripts/diagnose_gate_auroc.py) | — | `compute_auroc` · `simulate_duty_cycle` · `analyze_signal_pair` · `collect_lowdim_signals` |
| [scripts/diagnose_wm_auroc.py](../scripts/diagnose_wm_auroc.py) | — | `compute_auroc` · `simulate_duty_cycle` · `analyze_window` · `analyze_dual_windows` |
| [scripts/download_datasets.py](../scripts/download_datasets.py) | — | `download_file` · `render_image_hdf5` · `main` |
| [scripts/download_libero.py](../scripts/download_libero.py) | — | `list_suite_files` · `download_one` · `main` |
| [scripts/export_baseline1_results.py](../scripts/export_baseline1_results.py) | — | `parse_log` · `plot_curves` · `fmt_pct` · `main` |
| [scripts/export_final_results.py](../scripts/export_final_results.py) | — | `load_json` · `setup_mpl_style` · `collect_all_metrics` · `plot_fig1_main_comparison` |
| [scripts/plan_a.sh](../scripts/plan_a.sh) | — | Slurm |
| [scripts/run_a3_step1_audit.sh](../scripts/run_a3_step1_audit.sh) | — | Slurm |
| [scripts/run_a3_step2_expand.sh](../scripts/run_a3_step2_expand.sh) | — | Slurm |
| [scripts/run_a3_step3_offline.sh](../scripts/run_a3_step3_offline.sh) | — | Slurm |
| [scripts/run_baseline1_single.sh](../scripts/run_baseline1_single.sh) | — | Slurm |
| [scripts/run_baseline2_single.sh](../scripts/run_baseline2_single.sh) | — | Slurm |
| [scripts/run_gate1.sh](../scripts/run_gate1.sh) | — | Slurm |
| [scripts/run_gate2.sh](../scripts/run_gate2.sh) | — | Slurm |
| [scripts/run_gate3.sh](../scripts/run_gate3.sh) | — | Slurm |
| [scripts/run_hsdp_libero_visual_pipeline.sh](../scripts/run_hsdp_libero_visual_pipeline.sh) | — | Slurm |
| [scripts/run_hsdp_robomimic_pipeline.sh](../scripts/run_hsdp_robomimic_pipeline.sh) | — | Slurm |
| [scripts/run_libero_baseline_dp.sh](../scripts/run_libero_baseline_dp.sh) | — | Slurm |
| [scripts/run_oracle_pairs.py](../scripts/run_oracle_pairs.py) | — | `StepLog` · `verify` · `save` · `run_pair` |
| [scripts/run_phase1_a1.sh](../scripts/run_phase1_a1.sh) | — | Slurm |
| [scripts/run_phase1_a3.sh](../scripts/run_phase1_a3.sh) | — | Slurm |
| [scripts/run_phase1_cache.sh](../scripts/run_phase1_cache.sh) | — | Slurm |
| [scripts/run_phase2_scoring.sh](../scripts/run_phase2_scoring.sh) | — | Slurm |
| [scripts/run_stage1_timing.sh](../scripts/run_stage1_timing.sh) | — | Slurm |
| [scripts/run_stage2.sh](../scripts/run_stage2.sh) | — | Slurm |
| [scripts/run_stage2b_audit.sh](../scripts/run_stage2b_audit.sh) | — | Slurm |
| [scripts/run_stage2c.sh](../scripts/run_stage2c.sh) | — | Slurm |
| [scripts/run_stage2c_matched.sh](../scripts/run_stage2c_matched.sh) | — | Slurm |
| [scripts/run_stage2c_replay.sh](../scripts/run_stage2c_replay.sh) | — | Slurm |
| [scripts/run_step1_scoring.sh](../scripts/run_step1_scoring.sh) | — | Slurm |
| [scripts/run_visual_forks.py](../scripts/run_visual_forks.py) | — | `advance` · `observe` · `outcome` · `finish` |
| [scripts/sbatch_hsdp_template.sh](../scripts/sbatch_hsdp_template.sh) | — | Slurm |
| [scripts/score_a.sh](../scripts/score_a.sh) | — | Slurm |
| [scripts/setup_third_party.sh](../scripts/setup_third_party.sh) | — | Bash |
| [scripts/submit_phase1_dynamics.sh](../scripts/submit_phase1_dynamics.sh) | — | Bash |
| [scripts/submit_stage2b.sh](../scripts/submit_stage2b.sh) | — | Bash |
| [scripts/test_forced_pairs.py](../scripts/test_forced_pairs.py) | — | `TestForced` |
| [scripts/test_stage_correction.py](../scripts/test_stage_correction.py) | — | `FakeHigh` · `FakePolicy` · `TestRecovery` |
| [scripts/test_stage_rollout.py](../scripts/test_stage_rollout.py) | — | `Env` · `High` · `Monitor` · `TestMatchedRollout` |
| [scripts/test_visual_accounting.py](../scripts/test_visual_accounting.py) | — | `TestVisualAccounting` |

## 历史对照与早期作业（32）

| 文件 | 冻结 | 类、函数或脚本类型 |
|---|---|---|
| [contributions/c1.py](../contributions/c1.py) | — | `read` · `check` · `pair` · `candidates` |
| [contributions/c2.py](../contributions/c2.py) | — | `sha` · `verify` · `main` |
| [contributions/run.sh](../contributions/run.sh) | — | Slurm |
| [legacy/r4_fair_slurm/fair_dp_sq3s.sh](../legacy/r4_fair_slurm/fair_dp_sq3s.sh) | — | Slurm |
| [legacy/r4_fair_slurm/fair_dp_th2s.sh](../legacy/r4_fair_slurm/fair_dp_th2s.sh) | — | Slurm |
| [legacy/r4_fair_slurm/fair_dp_th42_ab.sh](../legacy/r4_fair_slurm/fair_dp_th42_ab.sh) | — | Slurm |
| [legacy/r4_slurm/s0_prog_sq3s.sh](../legacy/r4_slurm/s0_prog_sq3s.sh) | — | Slurm |
| [legacy/r4_slurm/s0_prog_th123.sh](../legacy/r4_slurm/s0_prog_th123.sh) | — | Slurm |
| [legacy/r4_slurm/s0_prog_th42.sh](../legacy/r4_slurm/s0_prog_th42.sh) | — | Slurm |
| [legacy/r4_slurm/s0_prog_th456.sh](../legacy/r4_slurm/s0_prog_th456.sh) | — | Slurm |
| [legacy/r4_slurm/s0_stg_ovr.sh](../legacy/r4_slurm/s0_stg_ovr.sh) | — | Slurm |
| [legacy/r4_slurm/s0_tail_b1.sh](../legacy/r4_slurm/s0_tail_b1.sh) | — | Slurm |
| [legacy/r4_slurm/s0_tail_ms.sh](../legacy/r4_slurm/s0_tail_ms.sh) | — | Slurm |
| [legacy/r4_slurm/s1_gate_auroc.sh](../legacy/r4_slurm/s1_gate_auroc.sh) | — | Slurm |
| [legacy/round3_slurm/job10_wm_gate1.sh](../legacy/round3_slurm/job10_wm_gate1.sh) | — | Slurm |
| [legacy/round3_slurm/job10a_wm_g1_robo.sh](../legacy/round3_slurm/job10a_wm_g1_robo.sh) | — | Slurm |
| [legacy/round3_slurm/job10b_wm_g1_libero.sh](../legacy/round3_slurm/job10b_wm_g1_libero.sh) | — | Slurm |
| [legacy/round3_slurm/job11_stage_correction.sh](../legacy/round3_slurm/job11_stage_correction.sh) | — | Slurm |
| [legacy/round3_slurm/job12_oracle_pairs.sh](../legacy/round3_slurm/job12_oracle_pairs.sh) | — | Slurm |
| [legacy/round3_slurm/job13_replay.sh](../legacy/round3_slurm/job13_replay.sh) | — | Slurm |
| [legacy/round3_slurm/job14_visual_fork.sh](../legacy/round3_slurm/job14_visual_fork.sh) | — | Slurm |
| [legacy/round3_slurm/job1_r3_b1_th123.sh](../legacy/round3_slurm/job1_r3_b1_th123.sh) | — | Slurm |
| [legacy/round3_slurm/job2_r3_b1_th456.sh](../legacy/round3_slurm/job2_r3_b1_th456.sh) | — | Slurm |
| [legacy/round3_slurm/job3_r3_b1_sq2s.sh](../legacy/round3_slurm/job3_r3_b1_sq2s.sh) | — | Slurm |
| [legacy/round3_slurm/job4_r3_lib_cf.sh](../legacy/round3_slurm/job4_r3_lib_cf.sh) | — | Slurm |
| [legacy/round3_slurm/job4a_r3_latency.sh](../legacy/round3_slurm/job4a_r3_latency.sh) | — | Slurm |
| [legacy/round3_slurm/job4b_r3_lib_cf.sh](../legacy/round3_slurm/job4b_r3_lib_cf.sh) | — | Slurm |
| [legacy/round3_slurm/job5_r3_late_th.sh](../legacy/round3_slurm/job5_r3_late_th.sh) | — | Slurm |
| [legacy/round3_slurm/job6_r3_late_sq.sh](../legacy/round3_slurm/job6_r3_late_sq.sh) | — | Slurm |
| [legacy/round3_slurm/job7_r3_hl_3s.sh](../legacy/round3_slurm/job7_r3_hl_3s.sh) | — | Slurm |
| [legacy/round3_slurm/job8_fair_th_glob42.sh](../legacy/round3_slurm/job8_fair_th_glob42.sh) | — | Slurm |
| [legacy/round3_slurm/job9_fair_th_pdim456.sh](../legacy/round3_slurm/job9_fair_th_pdim456.sh) | — | Slurm |
