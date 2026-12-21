# World-Model-Guided Recovery for Diffusion Policies

This is the Final2 pilot. Study whether an intervention after a disturbance helps
relative to continuing the pending action sequence, and whether a frozen
dynamics model helps choose a recovery action.

## Layout and provenance

* Work from /public/home/yangyx2023/CS290U/Final2. The original source in Final
  was copied without caches, result trees or Git metadata. The old notes and
  batch launchers are under legacy/. The new entry points are under recovery/.
* The env link uses Final/env. Both projects read datasets through the data
  link to ../data/datasets. See ../data/README.md for the storage map.
* checkpoints, results, logs and .runtime_cache link to ../data/Final2/.
  The 74 original model directories point to shared Final weights. Treat these
  models as read-only and use a fresh name under checkpoints/ for each new run.
* The action policy is the Fair per-dimension DP for ToolHang and native visual
  Vanilla DP for LIBERO. There is no stage token or BID selection. The visual
  monitor uses the frozen Stage-DP visual feature encoder to preserve the Gate 1
  feature space and threshold. Its encoder does not generate the actions.
* The frozen world model was trained on expert demonstrations. Its original
  threshold was calibrated using Stage-DP rollouts. Transfer to Fair DP is a
  hypothesis. Check the clean alarm rate and missed alarms.

## Cohort

| Task | Initializations | Perturbation | Collection job | Scoring job |
| --- | --- | --- | --- | --- |
| ToolHang PH | 410000 through 410015 | late_slip | 1117963 | 1117970 |
| LIBERO-10 4 | 41 through 49 | slip | 1117964 | 1117971 |
| LIBERO-10 8 | 41 through 49 | slip | 1117965 | 1117972 |

There are 34 initializations across tasks. Within each task the same indices
are used in three conditions. The observation limit is 700 steps for ToolHang
or 520 for LIBERO, plus 150 for perturbed runs. Compare branches inside each
condition. The three conditions reset the simulator independently. Camera
pixels across resets can vary.

* oracle uses environment timing only to fork at onset + 8. It tests candidate
  headroom at a known post-override decision.
* wm uses the first causal wm_exo_k8 crossing (25.8454, 11.7853 or 15.1679)
  with a fixed eight-step delay after the alarm. It never checks slip timing
  for its decision. There is one intervention opportunity per episode.
* clean uses the same gate during nominal execution. With no decision all
  strategies receive the original outcome. This keeps missed alarms in the
  denominator. Onset metadata at a fork describes only the prefix.

## Paired evaluation

1. Share the actual trajectory through the decision. Save the MuJoCo integration
   state, controller and sensor fields, observation history and RNG state. Verify
   identical one-step physics under replay before admitting any branches.
2. Compare continuing the FIFO with flushing it and sampling from the current
   observation. The next natural DP draw is candidate 0. If the FIFO is empty,
   continuing uses candidate 0. The seven alternatives use distinct noise.
   Each candidate commits eight commands, then follows the same DP with common
   random numbers for subsequent replans. Each branch gets the same remaining
   episode budget. Only terminal task success counts.
3. Oracle Best-of-1/2/4/8 uses nested subsets in generation order. It is
   a diagnostic upper bound within the observed samples and continuation
   noise. Compare against the uniform expectation over all eight to reduce
   dependence on the first draw. It is never the deployed selector.
4. Analyze the prediction errors at 1/4/8 steps and compare with no movement,
   shuffled candidates and mean actions. These diagnostics use the observed
   future only for evaluation. They cover model-normalized changes in
   exteroceptive and proprioceptive state. Missing targets after termination
   are masked. The frozen monitor uses commanded actions, including overrides.
5. Evaluate fixed RBF kernel ridge critics using leave-one-initialization-out
   training within each task. All conditions and candidates for a held-out
   seed stay together. The plain candidate critic sees two observations and
   actions. The WM critic adds predicted means and log variances at 1/4/8.
   Pair accuracy compares successes with failures within each mixed state,
   averaging across states. It is undefined when no state has both outcomes.
6. A separate critic estimates candidate success minus FIFO success. It also
   sees the pending actions and queue length. Its WM variant adds recent
   causal surprise. At the alarm, select the highest predicted success and
   intervene only when the estimated advantage of that candidate is positive.
   This is a one-shot cross-fitted evaluation using simulated branch labels.
   It does not test repeated alarms or a separately trained deployment policy.

## Commands and outputs

Run from this directory. The following commands are examples for future runs.

```bash
source ./activate_hsdp.sh
python -m unittest tests.test_recovery
jid=$(sbatch --parsable -J A_L4 scripts/plan_a.sh libero4 --start 41 --n 9)
sbatch --dependency=afterany:$jid scripts/score_a.sh "$jid"
python -m recovery.analyze "results/recovery/$jid" --partial
```

Each collection job writes config.json, sources.sha256, and one JSON per
finished condition under results/recovery/<collection-job>/. Only forks
produce NPZ feature and target files. The dependent job recomputes candidate
predictions on GPU, checks them against the saved values, and produces
report.json, report_predictions.json and wm_ablation.json. Preview files are
provisional and use fewer training groups. A full report requires every
expected condition. Check both Slurm exit codes and completion markers.
The three main metrics are Best-of-K headroom, held-out top-1 performance
with versus without WM, and the gain-gated success rate relative to continuing,
including nominal regressions. Treat all scores as pilot estimates.

## What distinguishes the hypothesis

ForkCast (https://arxiv.org/abs/2610.18650) also evaluates a nominal plan
against repair candidates with a world model. Here the testable question is
whether predicting *paired differences in terminal success* relative to the
pending FIFO helps prevent harmful replanning at a live alarm. Use the
counterfactual fields to separate recoverable misses from cases where even
the best resample loses to the FIFO. Compare gate_prevented_losses with
gate_missed_rescues, and check whether the WM features improve on the same
gate without WM. This design is a pilot and makes no priority claim.
