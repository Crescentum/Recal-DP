#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=04:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=wm_recovery
#SBATCH --output=logs/recovery_%j.out
#SBATCH --error=logs/recovery_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
ulimit -c 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -u
if [[ $1 == libero* ]]; then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
fi
out="results/recovery/$SLURM_JOB_ID"
mkdir -p "$out"
echo "$SLURM_JOB_ID $(hostname) $MUJOCO_GL $*"
sha256sum hs_dp/{eval_stage_correction,train_fair_vanilla_dp,train_libero_baseline_dp}.py hs_dp/models/forward_world_model.py scripts/settled_replay.py recovery/collect.py scripts/plan_a.sh > "$out/sources.sha256"
python -m recovery.collect "$1" "$out" "${@:2}"
