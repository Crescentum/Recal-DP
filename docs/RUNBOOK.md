# Reproducing Recal-DP

## 1. Check the release

Run `python3 scripts/study.py verify` from the repository root on Python 3.10+. The command checks both manifests, linked audit records and P1 input reports before recomputing results. Use `python3 scripts/study.py summary --json` for the individual counts, selection rates, factual errors and paired tests.

| Source | What can be recomputed |
|---|---|
| P1 episode files | Paired C1 outcomes on 50 slip and 50 clean episodes, including untriggered episodes |
| P1 per-seed predictions | C2 errors over 32 post-override forks, selection success and equal-task reductions |
| [Development records](../evidence/development.json) | Eight separate C1 conditions and the P0-C three-arm comparison on 31 post-override forks |

For the intervals printed in the README, install `numpy==1.26.4` and run `python3 scripts/study.py verify --bootstrap`. This uses the [evaluation bootstrap](../recovery/bootstrap.py) with seed 0 and 10,000 resamples. Predictions are paired by initial state and training seed (42, 123, 456). The bootstrap averages the seed values per state before resampling states separately within each task. Exported per-fork errors have six decimal places, so the least significant digits can differ from the full-precision reports.

The evidence uses relative paths and refreshed checksums for the redacted records. Original model and collection hashes identify the historical runs. The [release manifests](checksums/) describe the reorganized sources and evidence. Verification uses LF line endings for text files. Start fresh cohort tags for new simulations. Numerical checks use recorded branch outcomes and per-fork errors. Repeating inference or generating new branches requires models and trajectories from the workflow below.

## 2. Install the simulation environment

Use Linux, Python 3.10, CUDA, Git, curl, Bash, flock and an OSMesa runtime visible to the dynamic linker. Load any required cluster modules before activating the environment. Choose PyTorch and torchvision builds compatible with the GPU and driver. The example below uses CUDA 12.8. [Cluster versions](cluster_versions.txt) records the original experiment environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
bash scripts/setup_third_party.sh
source scripts/activate_env.sh
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

The [installer](../scripts/setup_third_party.sh) checks out fixed revisions of Diffusion Policy, robomimic and LIBERO. It verifies each compatibility patch before applying it and recognizes an already applied patch. Use a fresh checkout if there are local changes to those dependencies. The LIBERO patch loads the trusted initial states shipped with the pinned revision. Only load trusted checkpoints.

## 3. Prepare demonstrations

The downloader uses [LIBERO-datasets](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) and resumes partial downloads. It skips existing nonempty files because annotation changes their size. Move a damaged file aside before downloading it again. The annotator writes stage labels, progress and simulator features **in place**. Use a working copy if the original HDF5 files must remain pristine.

```bash
python scripts/download_libero.py --suite libero_10
python scripts/annotate_libero_stages.py --suite libero_10 --tasks 5 9
```

If the official endpoint is unreachable, the downloader accepts a compatible mirror. For example, run `python scripts/download_libero.py --suite libero_10 --mirror https://hf-mirror.com` before annotation. Use only a mirror you trust. Alternatively, copy the original demonstrations into the expected directory and run the annotation command directly.

Expected files follow `data/libero/libero_10/<task_name>_demo.hdf5`. The two training entry points share the multimodal loader. Stage supervision trains the encoder used by the world model. The online base policy does not receive stage labels or simulator predicates.

## 4. Reproduce the held-out evaluation

Use Slurm from the repository root with the activated environment. Re-source `scripts/activate_env.sh` in new shells. It creates `logs/` and the submission lock directory. Set `RECAL_PARTITION` and `RECAL_GRES` for workflow submissions if the local scheduler requires them. Pass equivalent options directly to the initial `sbatch` command.

Use one pair of new tags for both tasks. Repeat steps A through D for `libero5` and `libero9`. The tasks may run concurrently. Wait for successful job completion at each boundary. All training, detector calibration and post-slip collection use demonstrations or initial states 0–24. Test states are 25–49.

### A. Train the policy, visual encoder and expert detector

```bash
C1=repro_c1_01
C2=repro_c2_01
T=libero5
sbatch scripts/run_c1_suite.sh train "$C1" "$T" all
```

The three stages run sequentially. For shorter job limits, replace `all` with `dp`, `encoder` and `wm` in that order, awaiting each job. Completion markers skip finished stages. An interrupted stage may restart from its first epoch.

### B. Calibrate and record exposure

```bash
bash scripts/run_p1_workflow.sh submit_calibrate "$T" "$C1" "$C2"
```

After calibration, review existing results and logs. `RECAL_HISTORY_DIRS` can list additional historical directories separated by colons. The public evaluation is already known, so this example records a replication. Keep this decision and the review note accurate.

```bash
bash scripts/run_p1_workflow.sh write_history "$T" true "Replication of the published evaluation on states 25..49" "$C1" "$C2"
```

### C. Collect evaluation branches and calibration transitions in parallel

```bash
bash scripts/run_p1_workflow.sh submit_c1_collect "$T" "$C1" "$C2"
bash scripts/run_p1_workflow.sh submit_c2_collect "$T" "$C1" "$C2"
```

### D. Train paired predictors after C2 collection finishes

```bash
bash scripts/run_p1_workflow.sh submit_c2_train "$T" "$C1" "$C2"
```

### E. Pool both tasks

After both C1 collections and both C2 training jobs finish, run `bash scripts/run_p1_workflow.sh submit_reports "$C1" "$C2"`. This submits two asynchronous jobs. **Wait for both reports to finish** before running `bash scripts/run_p1_workflow.sh summarize "$C1" "$C2"`. New outputs appear in `results/c1_suite/$C1/` and `results/c2_suite/$C2/`. The standalone verifier always uses the archived results.

## 5. Development controls

For the P0-C data-source comparison, annotate tasks 2 and 3 as in section 3. Repeat the following commands for `libero2` and `libero3`, waiting after each submission. Development training saves shared checkpoints under `checkpoints/`. Use a separate working directory for a fresh development run. Thresholds in `recal_dp/runtime.py` stay fixed for development tasks.

```bash
T=libero2
sbatch scripts/run_c1_suite.sh train dev01 "$T" all
sbatch scripts/run_c1_suite.sh collect dev01 "$T"
sbatch scripts/run_c2_suite.sh p0c_collect c2_dev01 "$T"
sbatch scripts/run_c2_suite.sh p0c_train c2_dev01 "$T"
```

After both tasks complete, run `sbatch scripts/run_c2_suite.sh p0c_eval c2_dev01`. The [development report](../evidence/c2_suite/c2_dev01/p0c_eval/c2_p0c_report.md) compares matched clean exploration and post-slip calibration. Exclude these development tasks from the held-out pool.

### C1 coverage and the LIBERO-4 disturbance comparison

After both development C1 collections finish, run `bash scripts/run_c1_suite.sh report dev01 libero2_slip libero3_slip`. The release uses `c1_fresh_v2` with fresh scenes and OSMesa. It retains the paired comparison with the original policy and the pending action queue.

For a **new** LIBERO-4 comparison under this protocol, annotate task 4 and run the commands below. Wait for each job before advancing. Both disturbances use states 25–40 and the same frozen threshold (11.7853). Keep the two reports separate because they reuse initial states.

```bash
python scripts/annotate_libero_stages.py --suite libero_10 --tasks 4
sbatch scripts/run_c1_suite.sh train dev04 libero4 all
sbatch scripts/run_c1_suite.sh collect dev04 libero4
sbatch scripts/run_c1_suite.sh collect dev04 libero4 --impulse
bash scripts/run_c1_suite.sh report dev04 libero4_slip
bash scripts/run_c1_suite.sh report dev04 libero4_eef_impulse
```

The [README](../README.md#development-results) uses the earlier Stage 2 slip and Stage 2B impulse runs for LIBERO-4. The impulse row uses the primary subset (25–40) of the 25–49 run. A fresh-scene rerun can give different counts. Earlier Stage 2B slip runs on LIBERO-2 and LIBERO-3 each gave 19/25 for DP-12 + FIFO and 22/25 for Diverse-12 + FIFO. The README uses the later OSMesa runs for those two tasks. Earlier paired comparisons also found ties on LIBERO-8 (10/16 for each pool) and ToolHang (21/30 for each pool).

The development archive stores the original ordered branch success flags for DP-12 and Diverse-12, the FIFO outcome, disturbance timing and verification flags. Empty candidate lists indicate no intervention. The two arrays follow the [candidate order](../recovery/proposals.py). Each C2 record carries the training seed, arm and initial-state identifier through its JSON keys or fields. The compact archive omits simulator states, full trajectories and model weights.
