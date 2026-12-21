#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=01:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=stage2c_offline
#SBATCH --output=logs/stage2c_%j.out
#SBATCH --error=logs/stage2c_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
set -u
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m recovery.stage2c "results/stage2c/$SLURM_JOB_ID"

