#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=06:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=stage2_eval
#SBATCH --output=logs/stage2_%j.out
#SBATCH --error=logs/stage2_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
ulimit -c 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -u

# Usage:
#   sbatch scripts/run_stage2.sh <tool_hang|libero2|libero3|libero4|libero8> --trigger falling_edge [extra args]
# Optional env vars:
#   OUT_ROOT      (default: results/stage2_validation)
#   OUT_TAG       (default: $TASK)
#   PRIMARY_MODEL (optional: clean_wm|ood_wm; auto-detected from protocol if omitted)
TASK="$1"
shift
if [[ $TASK == libero* ]]; then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
fi
OUT_ROOT="${OUT_ROOT:-results/stage2_validation}"
OUT_TAG="${OUT_TAG:-$TASK}"
OUT="${OUT_ROOT}/${OUT_TAG}_${SLURM_JOB_ID}"
mkdir -p "$OUT"
echo "Stage2 job=$SLURM_JOB_ID host=$(hostname) gl=${MUJOCO_GL:-default} task=$TASK out=$OUT args=$*"
sha256sum \
    recovery/proposals.py \
    hs_dp/env/libero_adapter.py \
    hs_dp/eval_stage_correction.py \
    recovery/stage2_collect.py \
    recovery/stage2_eval.py \
    scripts/run_stage2.sh > "$OUT/sources.sha256"

python -m recovery.stage2_collect "$TASK" "$OUT" "$@"

EXTRA_EVAL=()
if [[ -n "${PRIMARY_MODEL:-}" ]]; then
    EXTRA_EVAL+=(--primary_model "$PRIMARY_MODEL")
fi
python -m recovery.stage2_eval "$OUT" ${EXTRA_EVAL[@]+"${EXTRA_EVAL[@]}"}
echo "STAGE 2 PIPELINE COMPLETE $OUT"
