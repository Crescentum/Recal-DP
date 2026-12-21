#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=04:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=stage_recovery
#SBATCH --output=logs/stage_recovery_%j.out
#SBATCH --error=logs/stage_recovery_%j.err

# sbatch scripts/round3_slurm/job11_stage_correction.sh tool_hang oracle 16
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -u
task=$1
mode=$2
n=$3
case "$task" in
    tool_hang|square) start=300000 ;;
    libero4|libero8) start=25; export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl ;;
    *) exit 2 ;;
esac
case "$mode" in
    oracle) arms=(stage_oracle_abort stage_oracle_correct) ;;
    wm) arms=(stage_wm_abort stage_wm_correct) ;;
    controls) arms=(stage fair fair_wm_abort) ;;
    *) exit 2 ;;
esac
[[ "$n" =~ ^[1-9][0-9]*$ ]] || exit 2
if [[ "$start" == 25 && "$n" -gt 25 ]]; then exit 2; fi
out="results/reviewer_audit/stage_correction/$SLURM_JOB_ID"
mkdir -p "$out"
echo "Job $SLURM_JOB_ID on $(hostname) GL=$MUJOCO_GL task=$task mode=$mode N=$n"
sha256sum hs_dp/controller/{stage_correction,hierarchical_controller}.py hs_dp/eval_stage_correction.py scripts/round3_slurm/job11_stage_correction.sh > "$out/sources.sha256"
python -c 'import torch; print(torch.cuda.get_device_name(0))'
# Check the first matched pair before spending the rest of the allocation.
left=$n
block=1
while (( left > 0 )); do
    for arm in "${arms[@]}"; do
        python -m hs_dp.eval_stage_correction --task "$task" --variant "$arm" \
            --start "$start" --n "$block" --out "$out/$start" "${@:4}"
    done
    if [[ "$mode" != controls ]]; then
        python scripts/audit_stage_pairs.py "$out"
    fi
    start=$((start + block))
    left=$((left - block))
    block=$left
done
echo "COMPLETE $out"
