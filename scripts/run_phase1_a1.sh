#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=00:45:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=p1_a1_sens
#SBATCH --output=logs/phase1_a1_%j.out
#SBATCH --error=logs/phase1_a1_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
ulimit -c 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
set -u

# Usage: sbatch scripts/run_phase1_a1.sh [extra args for recovery.phase1_a1_action_sensitivity]
OUT="results/phase1_dynamics/a1_${SLURM_JOB_ID}/a1_action_sensitivity.json"
mkdir -p "$(dirname "$OUT")"
echo "Phase1-A1 job=$SLURM_JOB_ID host=$(hostname) out=$OUT args=$*"
python -m recovery.phase1_a1_action_sensitivity --out "$OUT" "$@"
echo "PHASE 1 A1 COMPLETE $OUT"
