# Reproduction Runbook

## 1. Zero-GPU Standalone Verification

Run from the repository root with Python 3.10+ (no GPU, checkpoints, or third-party packages required):

```bash
python3 study.py verify
python3 study.py summary --json
```

`study.py verify` checks all source digests in `docs/p1_sources.sha256` and all archived evidence digests in `MANIFEST.sha256`, then recomputes C1 coverage (50 perturbed + 50 clean episodes) and C2 within-fork action-difference error reductions across all 3 matched training seeds (`42, 123, 456`).

> **Note on package refactoring**: This public release renames the internal core package from `hs_dp/` to `recal_dp/` and removes legacy exploratory scripts while preserving the exact algorithmic logic and the original P1 `evidence/` records. `docs/p1_sources.sha256` locks the release source files accordingly.

---

## 2. Full Environment Setup (Simulation & Training)

Simulation and training require Linux, Python 3.10, PyTorch + CUDA, MuJoCo with OSMesa headless rendering, and upstream `diffusion_policy`, `robomimic`, and `LIBERO` (see `docs/cluster_versions.txt` for exact versions).

```bash
pip install -r requirements.txt
bash scripts/setup_third_party.sh   # Restores upstream repos and applies patches/
source scripts/activate_env.sh      # Configures PYTHONPATH, OSMesa, and local cache paths
python3 -B -m unittest discover -s tests -p "test_*.py" -v
```

---

## 3. End-to-End Reproduction on a New Cohort Tag

Each stage is launched explicitly after verifying the previous stage (never unconditionally chained):

```bash
C1=repro_c1_01
C2=repro_c2_01
T=libero5   # Repeat for libero9

# 1. Train base DP, visual encoder, and expert detector WM (uses demos + init states 0..24 only)
sbatch scripts/run_c1_suite.sh train "$C1" "$T" all

# 2. Audit prerequisites & calibrate detection threshold on init states 0..24
bash scripts/run_p1_workflow.sh submit_calibrate "$T" "$C1" "$C2"

# 3. Record pre-test history review after calibration finishes
bash scripts/run_p1_workflow.sh write_history "$T" true "Replication on held-out states 25..49" "$C1" "$C2"

# 4. Run C1 held-out evaluation (25..49) and C2 post-slip dev collection (0..24) in parallel
bash scripts/run_p1_workflow.sh submit_c1_collect "$T" "$C1" "$C2"
bash scripts/run_p1_workflow.sh submit_c2_collect "$T" "$C1" "$C2"

# 5. Train 3 matched seed pairs (42, 123, 456) for C2
bash scripts/run_p1_workflow.sh submit_c2_train "$T" "$C1" "$C2"

# 6. After BOTH libero5 and libero9 complete, run pooled C1 + C2 reports and unified summary once
bash scripts/run_p1_workflow.sh submit_reports "$C1" "$C2"
bash scripts/run_p1_workflow.sh summarize "$C1" "$C2"
```
