#!/usr/bin/env bash
#SBATCH --job-name=a3_step3_offline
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

# Usage (after Step 2 expansion jobs complete for libero2 and libero3):
#   sbatch scripts/run_a3_step3_offline.sh <L2_STEP2_OUT_ROOT> <L3_STEP2_OUT_ROOT>
# Example:
#   sbatch scripts/run_a3_step3_offline.sh results/a3_followup/step2_libero2_1126001 results/a3_followup/step2_libero3_1126002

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

L2_ROOT="${1:?Usage: $0 <L2_STEP2_OUT_ROOT> <L3_STEP2_OUT_ROOT>}"
L3_ROOT="${2:?Usage: $0 <L2_STEP2_OUT_ROOT> <L3_STEP2_OUT_ROOT>}"

L2_CKPT="checkpoints/phase1_a3_k16_libero2_1125078"
L3_CKPT="checkpoints/phase1_a3_k16_libero3_1125079"

L2_SLIP="$L2_ROOT/full_25_49"
L3_SLIP="$L3_ROOT/full_25_49"
L2_CLEAN="$L2_SLIP"
L3_CLEAN="$L3_SLIP"
test -d "$L2_SLIP" && test -d "$L3_SLIP" || exit 2

OUT_DIR="results/a3_followup/step3_pooled_${SLURM_JOB_ID:-local}"
mkdir -p "${OUT_DIR}"

L2_SPEC="libero2=${L2_SLIP}|${L2_CLEAN}|${L2_CKPT}"
L3_SPEC="libero3=${L3_SLIP}|${L3_CLEAN}|${L3_CKPT}"

echo "=== [Step 2 Pooled Decision Gate] L2 + L3 (N=50 Slip + N=50 Clean) ==="
python -m recovery.a3_step2_expand merge_and_eval \
  --task_spec "${L2_SPEC}" "${L3_SPEC}" \
  --start 25 --n 25 \
  --out_dir "${OUT_DIR}/step2_pooled"

echo "=== [Step 3] Frozen B0/B1/B2 Offline Cross-Validation on A3 (K8 vs Causal K16) ==="
python -m recovery.a3_step3_b_crossval \
  --task_spec "${L2_SPEC}" "${L3_SPEC}" \
  --start 25 --n 25 \
  --include_best \
  --out_dir "${OUT_DIR}/step3_b_crossval"

echo "=== [DONE] Step 2 pooled and Step 3 -> ${OUT_DIR} ==="
