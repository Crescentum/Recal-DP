# Code-to-Paper Map

## C1: Diverse Recovery Proposals & Shared-Fork Evaluation

| Order | Module & Key Entry Points | Role in Paper |
|---|---|---|
| 1 | `recovery/c1_experiments.py` (`rollout`, `run_fork`) | Causal falling-edge triggering, command history, fixed step budget, exact `ForkState` replay |
| 2 | `recovery/proposals.py` (`CausalTrigger`, `build_diverse_12_from_dp01`) | Shared `dp_0`/`dp_1` draws, 4 action-space perturbations, and 6 task-agnostic physical primitives |
| 3 | `recovery/shared_fork.py` (`execute_shared_fork`) | Equal-budget paired execution of DP-12 and Diverse-12 with shared continuation RNG |
| 4 | `recovery/collect.py` (`branch`) | Executes 8-step candidate chunk, hands back to frozen DP, and logs realized K1/K4/K8 states |
| 5 | `recovery/c1_reverse_ablation.py` | 3×2 mechanism ablation (`reverse / pause / forward` × `open / keep gripper`) |
| 6 | `recovery/c1_protocol.py` (`check_record`, `decode`) | Validates config digests, episode IDs, shared draws, and non-triggered episodes |
| 7 | `recovery/c1_metrics.py` (`episode`, `uniform_oracle`, `analyze`) | Candidate budgets (`K=2,4,8,12`), exact uniform-subset expectation, family replacement, exact McNemar test |

## C2: Post-Slip World Model Calibration & Action-Consequence Evaluation

| Order | Module & Key Entry Points | Role in Paper |
|---|---|---|
| 1 | `recovery/c2_train_collect.py` (`run_collect_post_slip`, `run_collect_normal_explore`) | Development-only (`0..24`) post-slip and matched normal-explore rollout collection |
| 2 | `recovery/calibration.py` (`sample_explore_chunk`) | Exploratory action generator for unlabeled calibration rollouts (disjoint from evaluation proposals) |
| 3 | `recal_dp/models/forward_world_model.py` | Multi-horizon (`K=1,4,8`) heteroscedastic forward world model and `CausalWorldModelMonitor` |
| 4 | `recovery/c2_train_collect.py` (`run_train_matched`, `balance_segment_budgets`) | Matched-budget training (435 shared expert + 77 source-specific windows per update, fixed epoch 80, seeds `42, 123, 456`) |
| 5 | `recovery/c2_eval.py` (`evaluate_one_model_on_rows`) | Evaluates matched predictor arms on identical held-out forks with shared valid-target masks |
| 6 | `recovery/c2_metrics.py` (`compute_fork_dynamics_metrics`, `paired_seed_averaged_bootstrap`, `evaluate_c2_decision_gate`) | Within-fork pairwise visual action-difference MSE, off-diagonal mismatch check, seed-averaged stratified bootstrap, and decision gate |
| 7 | `recovery/p1_workflow.py` (`check_task_models_ready`, `write_history_audit_record`, `build_p1_final_summary`) | Held-out readiness audit, exposure-history lock, event funnel, and unified C1+C2 report |

## Core Infrastructure (`recal_dp/` & `scripts/`)

- `recal_dp/train_libero_baseline_dp.py` — Trains the frozen base visual Diffusion Policy (`eval_episodes=20`, `final_eval_episodes=25`, strictly inside `0..24`).
- `recal_dp/train_visual_stage_dp.py` — Trains the dual-view ResNet-18 Spatial-Softmax visual encoder used by the world model.
- `recal_dp/train_world_model.py` — Trains the clean expert forward world model used as the frozen anomaly detector (`WM_det`).
- `recal_dp/env/libero_adapter.py` & `recal_dp/env/perturbation_wrapper.py` — Physics-triggered slip and lateral impulse perturbation environments.
- `scripts/settled_replay.py` & `recovery/scene.py` — Exact MuJoCo integration state snapshot/restore (`ForkState`) and isolated per-episode OSMesa environment reset.
- `scripts/run_c1_suite.sh`, `scripts/run_c2_suite.sh`, `scripts/run_p1_workflow.sh` — Official Slurm/CLI entry points for C1, C2, and P1.
- `scripts/study.py` — Zero-dependency read-only verification entry point (`python3 scripts/study.py verify`).

- `scripts/download_libero.py` and `scripts/annotate_libero_stages.py` prepare the demonstrations.
- `recal_dp/runtime.py` loads the frozen policy. `recovery/transitions.py` validates perturbation timing and calibration caches.
- `recovery/scoring.py` implements the fixed nearest-neighbor diagnostic and action-conditioned predictions.
