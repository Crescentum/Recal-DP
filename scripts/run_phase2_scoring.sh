#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=01:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=p2_scoring
#SBATCH --output=logs/phase2_scoring_%j.out
#SBATCH --error=logs/phase2_scoring_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
ulimit -c 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
set -u

# Usage:
#   sbatch scripts/run_phase2_scoring.sh                # Full Track 1 (real_8) + Track 2 (clean/ood/matched WMs)
#   sbatch scripts/run_phase2_scoring.sh --real_only    # Track 1 factual real_8 verification only
OUT="results/phase2_scoring/p2_${SLURM_JOB_ID}/phase2_b0_b3_report.json"
mkdir -p "$(dirname "$OUT")"
echo "Phase2-Scoring job=$SLURM_JOB_ID host=$(hostname) out=$OUT args=$*"
python -m recovery.phase2_eval_scoring --out "$OUT" "$@"
echo "PHASE 2 SCORING COMPLETE $OUT"
