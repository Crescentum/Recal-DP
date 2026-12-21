#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=02:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=gate3_ood_wm
#SBATCH --output=logs/gate3_%j.out
#SBATCH --error=logs/gate3_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
ulimit -c 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -u

# Usage: sbatch scripts/run_gate3.sh <tool_hang|libero2|libero3|libero4|libero8> [extra args]
TASK="$1"
shift
if [[ $TASK == libero* ]]; then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
fi
echo "Gate3 job=$SLURM_JOB_ID host=$(hostname) gl=${MUJOCO_GL:-default} task=$TASK args=$*"
python -m recovery.gate3_ood_wm "$TASK" "$@"
