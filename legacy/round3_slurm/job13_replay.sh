#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=01:10:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=oracle_pair
#SBATCH --output=logs/oracle_pair_%j.out
#SBATCH --error=logs/oracle_pair_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
ulimit -c 0
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -u
if [[ $1 == libero* ]]; then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
fi
out="results/reviewer_audit/oracle_pairs/$SLURM_JOB_ID"
mkdir -p "$out"
echo "$SLURM_JOB_ID $(hostname) $MUJOCO_GL $*"
sha256sum hs_dp/controller/{stage_correction,hierarchical_controller}.py hs_dp/eval_stage_correction.py scripts/{run_oracle_pairs,settled_replay,audit_stage_pairs}.py scripts/round3_slurm/job13_replay.sh > "$out/sources.sha256"
python -m scripts.run_oracle_pairs "$1" "$out" --rule "$2" --n "$3"
