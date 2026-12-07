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
TASK_NAME=${1:?Need task name: square, can, or tool_hang}
DTYPE=${2:?Need dtype: ph or mh}
HSDP_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

source "$HSDP_ROOT/activate_hsdp.sh"
echo "=== SLURM Job $SLURM_JOB_ID on $(hostname) | Baseline 2 (Long-History To=8) | Task: ${TASK_NAME}_${DTYPE} ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

cd "$HSDP_ROOT/diffusion_policy"
RUN_DIR="$HSDP_ROOT/checkpoints/baseline2_longhist_dp_${TASK_NAME}_${DTYPE}"
mkdir -p "$RUN_DIR"

python train.py \
    --config-dir=diffusion_policy/config \
    --config-name=train_diffusion_unet_lowdim_workspace \
    task=${TASK_NAME}_lowdim \
    task.dataset_type=${DTYPE} \
    n_obs_steps=8 \
    horizon=16 \
    n_action_steps=8 \
    training.resume=True \
    training.num_epochs=1500 \
    training.rollout_every=100 \
    training.checkpoint_every=100 \
    checkpoint.topk.k=1 \
    dataloader.num_workers=4 \
    val_dataloader.num_workers=2 \
    task.env_runner.n_envs=10 \
    task.env_runner.n_train=6 \
    task.env_runner.n_train_vis=1 \
    task.env_runner.n_test=50 \
    task.env_runner.n_test_vis=2 \
    logging.mode=offline \
    hydra.run.dir="$RUN_DIR"
