#!/bin/bash
#SBATCH --job-name=hsdp_train
#SBATCH --account=mayuexin-critical
#SBATCH --partition=critical
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:NVIDIAL20:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Run from repository root: sbatch scripts/sbatch_hsdp_template.sh
set -e
HSDP_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source "$HSDP_ROOT/activate_hsdp.sh"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

# Example: Train High-Level Memory-Augmented Stage & Progress Dual-Head Network
python "$HSDP_ROOT/hs_dp/train_high_level.py" --task square --dtype ph

# Example: Train Low-Level Stage-Conditioned Diffusion Policy (with CFSG Dropout)
python "$HSDP_ROOT/hs_dp/train_stage_dp.py" --task square --dtype ph --num_epochs 1000
