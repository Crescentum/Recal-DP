#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=wm_gate1
#SBATCH --output=logs/wm_gate1_%j.out
#SBATCH --error=logs/wm_gate1_%j.err

set -e
export HSDP_ROOT="${HSDP_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$HSDP_ROOT"
source "$HSDP_ROOT/activate_hsdp.sh"
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

echo "=== [1/2] Training Lightweight Action-Conditioned Forward World Models (val-MSE selected, clamped logvar) ==="
python hs_dp/train_world_model.py --benchmark robomimic --task tool_hang --dtype ph --epochs 60 --seed 42
python hs_dp/train_world_model.py --benchmark robomimic --task square --dtype ph --epochs 60 --seed 42

for TID in 2 3 4 8; do
  python hs_dp/train_world_model.py --benchmark libero --suite libero_10 --task_id "$TID" --encoder_source stage_dp --epochs 60 --batch_size 256 --seed 42
  python hs_dp/train_world_model.py --benchmark libero --suite libero_10 --task_id "$TID" --encoder_source vanilla_dp --epochs 60 --batch_size 256 --seed 42
done

echo "=== [2/2] Running Stop-Loss Gate #1 Validation AUROC Diagnostic ==="
python scripts/diagnose_wm_auroc.py
echo "=== wm_gate1 COMPLETE ==="
