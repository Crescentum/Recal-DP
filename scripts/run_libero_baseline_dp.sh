#!/bin/bash
#SBATCH --account=mayuexin-critical
#SBATCH --partition=critical
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:NVIDIAL20:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
TASK_ID=${1:?Need LIBERO-10 task_id (0..9)}
MODALITY=${2:-visual}
EPOCHS=${3:-300}
HSDP_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

source "$HSDP_ROOT/activate_hsdp.sh"
echo "=== SLURM Job $SLURM_JOB_ID on $(hostname) | LIBERO-10 Vanilla DP | task_id=${TASK_ID} | modality=${MODALITY} ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

python "$HSDP_ROOT/hs_dp/train_libero_baseline_dp.py" \
    --suite libero_10 \
    --task_id "$TASK_ID" \
    --modality "$MODALITY" \
    --num_epochs "$EPOCHS" \
    --batch_size 64 \
    --eval_every 50 \
    --eval_episodes 20 \
    --final_eval_episodes 50 \
    --num_workers 4
