#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=gate2_manifold
#SBATCH --output=logs/gate2_%j.out
#SBATCH --error=logs/gate2_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
set -u
# Usage: sbatch scripts/run_gate2.sh results/recovery/1117963 [--wm_ckpt ...]
echo "Gate2 job=$SLURM_JOB_ID host=$(hostname) args=$*"
python -m recovery.gate2_manifold "$@"
