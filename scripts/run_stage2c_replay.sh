#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=00:25:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=stage2c_replay
#SBATCH --output=logs/stage2c_replay_%j.out
#SBATCH --error=logs/stage2c_replay_%j.err
# Run from Final2 after all three collectors finish:
# sbatch scripts/run_stage2c_replay.sh <E1-dir> <E2-dir> <E3-dir>
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
set -u
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
python -m recovery.stage2c_replay "$1"
