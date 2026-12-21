#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=03:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=stage1_timing
#SBATCH --output=logs/stage1_timing_%j.out
#SBATCH --error=logs/stage1_timing_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
ulimit -c 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -u

TASK="$1"
shift
if [[ $TASK == libero* ]]; then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
fi
OUT="results/stage1_timing/${TASK}_${SLURM_JOB_ID}"
mkdir -p "$OUT"
echo "Stage1 Timing job=$SLURM_JOB_ID host=$(hostname) gl=$MUJOCO_GL task=$TASK args=$*"
sha256sum recovery/proposals.py recovery/stage1_timing.py scripts/run_stage1_timing.sh > "$OUT/sources.sha256"
python -m recovery.stage1_timing "$TASK" "$OUT" "$@"
