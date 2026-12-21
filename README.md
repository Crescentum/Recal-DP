# Recal-DP: Diverse Recovery Actions and Post-Slip World Model Calibration for Diffusion Policies in Long-Horizon Robot Manipulation

[Reproduction guide](docs/RUNBOOK.md) · [Code map](docs/CODE_MAP.md) · [Held-out report](evidence/c2_suite/c2_ind01/p1_summary/p1_final_summary.md) · [Development results](#development-results)

After a grasp slips, can a frozen diffusion policy propose an action that recovers the task? Can a world model predict what changes when the robot tries different actions from that same state?

- **C1. Recovery coverage.** [Diverse-12](recovery/proposals.py) combines two policy samples, four action perturbations and six physical primitives. [Shared-fork evaluation](recovery/shared_fork.py) compares this pool with twelve ordinary samples using the same simulator snapshot and the same pending action queue. Coverage counts an episode if any available branch succeeds.
- **C2. Action-conditioned prediction.** [Post-slip calibration](recovery/c2_train_collect.py) replaces 77 of 512 expert windows per update with unlabeled post-slip transitions. The expert and calibrated models share initialization, normalization and update budgets. [Evaluation](recovery/c2_metrics.py) measures how well each model predicts relative changes across actions at the same fork.

We developed the candidate pool and calibration procedure on **LIBERO-2 and LIBERO-3**, tested a second disturbance on **LIBERO-4**, and reserved **LIBERO-5 and LIBERO-9** for the independent evaluation below.

## Verify archived results

Python 3.10+ is sufficient to recompute coverage and prediction errors from the archived episode records. The optional bootstrap step uses NumPy. All commands below run on CPU without model weights, demonstrations or a simulator.

```bash
git clone https://github.com/Crescentum/Recal-DP.git
cd Recal-DP
python3 scripts/study.py verify
python3 scripts/study.py summary --json
# Optional: recompute 95% confidence intervals with 10,000 paired resamples
python3 -m pip install numpy==1.26.4
python3 scripts/study.py verify --bootstrap
```

## Held-Out P1 Results (LIBERO-5 & LIBERO-9)

Both held-out LIBERO-10 tasks (`libero5`: book-to-caddy, `libero9`: mug-to-microwave) use initial states `0..24` strictly for model selection / alarm threshold calibration / post-slip training data collection, and initial states `25..49` for one-shot held-out evaluation under deterministic OSMesa rendering.

### C1. Oracle candidate coverage (50 Perturbed Episodes, Same ForkState)

| Task | N | Alarms | Vanilla FIFO | DP-12 + FIFO | Diverse-12 + FIFO | Paired W / L | $\Delta$ (pp) | Exact McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LIBERO-5 | 25 | 18 | 2 / 25 | 6 / 25 | **18 / 25** | 12 / 0 | +48.0 | 0.0005 |
| LIBERO-9 | 25 | 20 | 12 / 25 | 17 / 25 | **20 / 25** | 3 / 0 | +12.0 | 0.2500 |
| **Pooled** | **50** | **38** | **14 / 50** | **23 / 50** | **38 / 50** | **15 / 0** | **+30.0** | **0.000061** |

### C2. Action-consequence prediction (Post-Override Forks, Visual K8 RelDiff MSE, 3 Matched Seeds)

| Task | Post-Ov Forks | Expert $\to$ Post-Slip RelDiff MSE | Paired $\Delta$ & 95% Bootstrap CI | Rel. Reduction | Single-Action MSE |
|---|---:|---|---|---:|---|
| LIBERO-5 | 15 | 1.1874 $\to$ **0.9013** | -0.2861 `[-0.368, -0.205]` | **24.09%** | 1.6004 $\to$ 0.9710 |
| LIBERO-9 | 17 | 0.7929 $\to$ **0.5265** | -0.2665 `[-0.306, -0.223]` | **33.61%** | 0.7919 $\to$ 0.4325 |
| **Equal-Task Mean** | **32** | **0.9902 $\to$ 0.7139** | **-0.2763 `[-0.322, -0.229]`** | **28.85%** | **1.1961 $\to$ 0.7017** |

> **Online interpretation.** C1 reports same-fork candidate-pool coverage (Oracle upper bound). Under single-intervention execution on the same 50 episodes, a fixed global 5-NN selector achieves `52.7%` (Post-Slip 3-seed mean, vs. `43.3%` Expert) and the fixed reverse-open primitive achieves `60.0%`. C2 measures action-conditioned dynamics accuracy within each fork and is evaluated separately from downstream online selection.

---

## Development results

### C1. How often did the candidate pool contain a recovery?

Each row compares the two pools at the same decision points. Both retain the pending FIFO. The gain is the difference in **oracle coverage**, measured over all episodes, including those without an alarm.

| Task | Disturbance | Initial states | FIFO | DP-12 + FIFO | Diverse-12 + FIFO | Gain |
|---|---|---|---:|---:|---:|---:|
| LIBERO-2 | Slip | 25–49 | 11/25 | 17/25 | **20/25** | +12 pp |
| LIBERO-3 | Slip | 25–49 | 5/25 | 15/25 | **23/25** | +32 pp |
| LIBERO-4 | Slip | 25–40 | 1/16 | 4/16 | **8/16** | +25 pp |
| LIBERO-4 | End-effector impulse | 25–40 | 1/16 | 1/16 | **6/16** | +31.25 pp |

LIBERO-2 and LIBERO-3 use the fresh-scene OSMesa runs. The two LIBERO-4 rows come from earlier paired experiments on the same 16 initial states. The [impulse](recal_dp/env/libero_adapter.py) adds lateral motion during forced gripper opening. We report these conditions separately and exclude all development runs from P1.

### C2. Does the source of calibration data matter?

The [matched exploration control](evidence/c2_suite/c2_dev01/p0c_eval/c2_p0c_report.md) compares the same exploration procedure on undisturbed and post-slip states. Lower 8-step visual action-difference MSE is better. Each estimate averages three training seeds.

| Task | Post-override forks | Expert only | Normal exploration | Post-slip | Reduction vs. normal exploration |
|---|---:|---:|---:|---:|---:|
| LIBERO-2 | 16 | 0.9471 | 0.8763 | **0.6904** | 21.21% |
| LIBERO-3 | 15 | 0.8514 | 0.7689 | **0.7015** | 8.76% |
| **Equal-task mean** | **31 total** | **0.8992** | **0.8226** | **0.6959** | **14.99%** |

Post-slip calibration reduced error by **22.35%** relative to expert-only training and **14.99%** relative to normal exploration. We average the percentage reductions across tasks. The latter comparison had a paired MSE difference of −0.1266 (95% bootstrap CI −0.163 to −0.092).

See the [development protocols](docs/RUNBOOK.md#5-development-controls) for the earlier comparisons and the scope of the archived evidence.

## Reproduce the experiments

The [runbook](docs/RUNBOOK.md) covers Linux and CUDA setup, upstream revisions, dataset preparation, training, calibration and paired evaluation. The [development archive](evidence/development.json) and [held-out records](evidence/c1_suite/independent01) support numerical verification. Training and generating new trajectories require external demonstrations and the simulation environment. The repository excludes checkpoints and raw trajectories. New runs can vary across software and hardware configurations.

| Directory | Contents |
|---|---|
| [recal_dp](recal_dp) | Visual policy, encoder training, world model and simulator adapters |
| [recovery](recovery) | Recovery proposals, paired simulation, calibration, scoring and statistical tests |
| [scripts](scripts) | Dependency installation, data preparation and Slurm entry points |
| [tests](tests) | Protocol invariants, data checks and training controls |
| [evidence](evidence) | Read-only records for the reported results |

## License

The original code is available under the [MIT License](docs/LICENSE). Third-party code, datasets and assets retain their respective licenses.
