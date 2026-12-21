# Stage-DP recovery pilot

## Primary question

When the interruption time, observations and action noise are matched, does changing
the stage used for the next chunk improve recovery? The primary contrast is
Stage-DP + Oracle Correction minus Stage-DP + Oracle Abort. Both use the same
frozen policy, forward FSM, two-frame inputs, DDIM 16, guidance 1 and eight-action
FIFO. Ordinary stage advances do not clear the FIFO. Native rollback and physical
drop heuristics are disabled. No BID sampling is used.

## Interventions

* Oracle supplies only the time. When the environment records onset k after k
  completed actions, it overrides commands k through k+7. Both arms flush the
  queue at decision k+8. A trigger on an empty queue discards zero actions.
* After the normal FSM update, sum the dual-mask floor posterior from the locked
  floor up to but excluding the current stage. At mass >= 0.40, Correction chooses
  the highest probability stage in that interval, clears its completion suffix,
  resets local progress and samples immediately. At the floor or below threshold,
  both arms are identical. The oracle never supplies a target stage.
* WM uses only observations and past commanded actions, including commands during
  the override. Its first eligible decision is t=9. It fires on a threshold rising
  edge with 24-step cooldown. It can fire before, during or after the override.
  Subsequent WM events can differ once a correction changes the trajectory.
* Frozen wm_exo_k8 thresholds use the Gate 1 win_after_override rec_75 point,
  with the same threshold for nominal and slip runs. ToolHang late slip uses
  25.8454, Square slip 40.2888, LIBERO 4 slip 11.7853 and LIBERO 8 slip 15.1679.
  Calibration used the maximum in a post-slip window. Online firing and false
  alarms must be measured separately.
* Fair DP uses the per-dimension seed42 RoboMimic model or the native LIBERO
  visual Vanilla DP. For visual WM controls, both policies use the frozen
  Stage-DP encoder for the monitor only. Vanilla's actions use its own encoder.

Across the three pilot tasks, direct comparison of EMA checkpoints showed zero
maximum absolute difference in the normalizer scale and offset for actions and
for low-dimensional observations (visual tasks use proprioception).

## First batch

| Job | Task | Condition | Initial states or seeds | Pairs |
| --- | --- | --- | --- | --- |
| 1117326 | ToolHang PH | late_slip | 300000 through 300015 | 16 |
| 1117327 | LIBERO-10 task 4 | slip | 25 through 40 | 16 |
| 1117328 | LIBERO-10 task 8 | slip | 25 through 40 | 16 |

These indices are disjoint from Gate 1 calibration. Each pair shares its
initialization and Torch seed 710000 + index. Each arm starts in a separate
process. First run a one-pair block, then a 15-pair block. Logs are in
`logs/stage_recovery_<jobid>.{out,err}`. The per-arm summary in a JSON file
covers only its block. Combine both with the audit below after completion.

```bash
source ./activate_hsdp.sh
python -m unittest scripts.test_stage_correction scripts.test_stage_rollout
python scripts/audit_stage_pairs.py results/reviewer_audit/stage_correction/1117326
```

The audit checks exact prefixes through the first stage change, including the
current observation and all previous commands. Pairs without changes must have
identical traces through termination. A mismatch stops the job. Check the final
pair count against 16 and the COMPLETE marker before interpreting results.
Report success over all seeds, triggered and actually changed counts, discarded
actions, paired wins/losses and recovery among perturbed episodes. For WM, also
check nominal trigger rate and delays relative to onset. If very few stages
change, a tie provides little evidence about how the policy responds to a changed
token. If stages change often but outcomes do not, inspect the token sensitivity.
A positive Oracle contrast still needs to transfer to causal WM triggers.

## Other supported runs

The following examples are separate jobs. Use `--nominal` for clean episodes
and the same initial states. Mode `controls` evaluates plain Stage-DP, Fair DP
and Fair DP + WM Abort. Mode `wm` evaluates Stage-DP + WM Abort and Correction.

```bash
sbatch scripts/round3_slurm/job11_stage_correction.sh libero4 wm 16
sbatch scripts/round3_slurm/job11_stage_correction.sh libero4 wm 16 --nominal
sbatch scripts/round3_slurm/job11_stage_correction.sh libero4 controls 16
```
