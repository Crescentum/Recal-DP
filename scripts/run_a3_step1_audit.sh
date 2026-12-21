#!/usr/bin/env bash
#SBATCH --job-name=a3_step1_audit
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd /public/home/yangyx2023/CS290U/Final2
mkdir -p logs results/a3_followup
set +u
source ./activate_hsdp.sh
set -u

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0 LP_NUM_THREADS=2

RUN_TAG="step1_${SLURM_JOB_ID:-local}"
OUT_DIR="results/a3_followup/${RUN_TAG}"
mkdir -p "${OUT_DIR}"

echo "=== [Step 1.1-1.3] Reproducibility Drift Audit (L2/L3:25-29) ==="
python -m recovery.a3_step1_audit repro_audit \
  --targets libero2:25,26,27,28,29 libero3:25,26,27,28,29 \
  --repeats 2 \
  --out "${OUT_DIR}/step1_repro_audit.json"

echo "=== [Step 1.4] Old-Fork Decision Error Table (6 Frozen Dev Datasets, N=128) ==="
python -m recovery.a3_step1_audit old_error_table \
  --out "${OUT_DIR}/step1_old_fork_error_table.json"

echo "=== [DONE] Step 1 Audit & Old-Fork Analysis -> ${OUT_DIR} ==="
