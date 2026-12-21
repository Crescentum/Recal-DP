#!/usr/bin/env bash
#SBATCH --job-name=a3_step2_expand
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# AUDIT_REPORT=results/a3_followup/step1_JOB/step1_repro_audit.json sbatch scripts/run_a3_step2_expand.sh libero2
# Fresh scenes require complete collection. Pilot outputs remain separate.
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

TASK="${1:?Usage: $0 <libero2|libero3>}"
AUDIT_REPORT="${AUDIT_REPORT:?Specify the matching fresh-scene audit JSON}"
TAG="${EXPAND_TAG:-${SLURM_JOB_ID:-local}}"

if [[ "${TASK}" == "libero2" ]]; then
  CKPT_ROOT="checkpoints/phase1_a3_k16_libero2_1125078"
elif [[ "${TASK}" == "libero3" ]]; then
  CKPT_ROOT="checkpoints/phase1_a3_k16_libero3_1125079"
else
  echo "Unsupported task: ${TASK} (expected libero2 or libero3)" >&2
  exit 2
fi

K16_CKPT="${CKPT_ROOT}/ood_s42/final.pt"
if [[ ! -f "${K16_CKPT}" ]]; then
  echo "Missing frozen A3 checkpoint: ${K16_CKPT}" >&2
  exit 3
fi

OUT_ROOT="results/a3_followup/step2_${TASK}_${TAG}"
mkdir -p "${OUT_ROOT}"

echo "=== [Step 2 Full Recollect] ${TASK} seeds 25..49 (slip + clean), zero WM retrain ==="
EXP_DIR="${OUT_ROOT}/full_25_49"
python -m recovery.a3_step2_expand collect_expand "${TASK}" "${EXP_DIR}" \
  --audit_report "$AUDIT_REPORT" --k16_ckpt "${K16_CKPT}" \
  --modes slip clean \
  --start 25 --n 25

SLIP_DIRS="${EXP_DIR}"
CLEAN_DIRS="${EXP_DIR}"

echo "=== [Step 2 Single-Task Verified Merge & Eval] ${TASK} (25..49) ==="
python -m recovery.a3_step2_expand merge_and_eval \
  --task_spec "${TASK}=${SLIP_DIRS}|${CLEAN_DIRS}|${CKPT_ROOT}" \
  --start 25 --n 25 \
  --out_dir "${OUT_ROOT}/single_task_eval"

echo "=== [DONE] Step 2 ${TASK} -> ${OUT_ROOT} ==="
