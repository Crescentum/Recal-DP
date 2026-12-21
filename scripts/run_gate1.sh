#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=04:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=gate1_headroom
#SBATCH --output=logs/gate1_%j.out
#SBATCH --error=logs/gate1_%j.err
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
OUT="results/gate_tests/gate1_${TASK}_${SLURM_JOB_ID}"
mkdir -p "$OUT"
echo "Gate1 job=$SLURM_JOB_ID host=$(hostname) gl=$MUJOCO_GL task=$TASK args=$*"
python -m recovery.gate1_headroom "$TASK" "$OUT" "$@"
# Immediately run Gate 2 manifold check on the newly collected diverse candidates
python -m recovery.gate2_manifold "$OUT"
