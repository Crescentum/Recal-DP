# Oracle forced rollback and paired replay

## Questions

The WM detector, the high-level posterior and the effect of a stage intervention
can be tested separately. Only the full closed-loop system can establish that a
real detector and a correction rule work together.

In this pilot the environment supplies the first decision after the eight forced
commands. In both arms the same policy flushes its FIFO and replans. The forced
arm uses max(stage_floor, current_stage - 1) after the ordinary FSM update.
The previous posterior criterion remains available as the separate posterior
rule. Both apply the same mask and progress reset on actual stage changes.
This is a test of one-step rollback with controller state reset. Ground-truth
stage labels are never supplied. An earlier stage could be wrong for the state.

## Pairing and validity

The same policy instance, observation modality, initial index and diffusion RNG
seed are used in both arms. Each arm steps the simulator independently. V2 resets
the environment for each arm. V3 restores one settled LIBERO initial state per
seed, including MuJoCo integration state, sensor clocks, gripper, OSC fields,
wrapper counters and RNG state. The first observation is shared. All subsequent
observations and actions are recomputed. The V3 diagnostic reproduced a wrist-camera pixel mismatch on Task 8
at decision 2 even when success and total steps matched. V3 is retained for
diagnostics. Run Task 8 with V4 below.

For each pair, compare exact observations through the decision and commands up to
but excluding that decision. Check the event time, stage floor, stage values and
prefix hash. Without an actual stage change the entire episode must match.
Failed checks terminate the job. Never pool failed or incomplete pairs. Use the
per-rule summary only after checking the count and job completion. In the
forced arm the candidate field is the forced target. prior_mass is still
logged. The first_action_l2 field is the norm of the difference of the first
replanned commands. It is null without a stage change.

## Launch and audit

Run from the project root. Jobs 1117912 and 1117913 used V2, with independent resets. The paired results are under
`results/reviewer_audit/oracle_pairs/<job>/<rule>/<seed>/`. Each verified pair
updates `<rule>/summary.json`. Job logs use `logs/oracle_pair_<job>.out` and
`.err`. Each rule uses its own matched Abort baseline. Compare within a task
and rule. Do not treat the two Task 8 baselines as independent seeds.

```bash
source ./activate_hsdp.sh
python -m unittest scripts.test_stage_correction scripts.test_stage_rollout scripts.test_forced_pairs
sbatch scripts/round3_slurm/job14_visual_fork.sh libero8 16
sbatch scripts/round3_slurm/job14_visual_fork.sh libero4 16
sbatch scripts/round3_slurm/job13_replay.sh tool_hang forced 16
```

For completed V2 and V3 runs, use `python scripts/audit_stage_pairs.py results/reviewer_audit/oracle_pairs/<job>/forced`.
Scores include all 16 initializations. Report how many slips occurred, the
number of actual stage changes, successes in each arm and paired wins/losses.
Inspect the trigger denominator and first action deltas before interpreting ties.

## Task 8 single-prefix fork (V4)

Job 1117925 uses one actual rollout through the observation at decision onset + 8.
The code saves the physics, sensor, controller, wrapper and RNG state. It replays
the first Abort decision, checks the command and exact MuJoCo integration-state
bytes after one step, then continues Abort. Each different target restarts from
the same fork. Equal targets share the suffix and are marked shared_with in the
seed record. A shared outcome provides no independent replication. This addresses
the paired comparison. Separate RGB rerenders may still differ.

V4 saves seed_<index>.json and summary.json under the job root. Each record has
a single event and a shared prefix hash. The branch named forced takes one step
back, and posterior requires mass >= 0.40. The action L2 field is stored on the
executed branch. Both branches use one Abort control. Never count the shared
baseline twice. Check the job's COMPLETE marker and 16 seeds before using
final scores. The pilot cannot establish effects of deploying a WM trigger.
