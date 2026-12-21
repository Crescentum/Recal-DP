#!/bin/bash
#SBATCH --account=yangyx2023
#SBATCH --partition=normal
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=fair_dp_th42
#SBATCH --output=logs/fair_dp_th42_%j.out
#SBATCH --error=logs/fair_dp_th42_%j.err

set -e
cd /public/home/yangyx2023/CS290U/Final
source /public/home/yangyx2023/CS290U/Final/activate_hsdp.sh
export HSDP_ROOT=/public/home/yangyx2023/CS290U/Final
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

OUT="$HSDP_ROOT/results/reviewer_audit/fair_vanilla_dp"
mkdir -p "$OUT"
for NORM in per_dim global_scalar; do
  CKPT="$HSDP_ROOT/checkpoints/fair_vanilla_dp_${NORM}_tool_hang_ph_seed42"
  mkdir -p "$CKPT"
  if [ ! -f "$CKPT/latest.pt" ]; then
    python hs_dp/train_fair_vanilla_dp.py --task tool_hang --dtype ph --obs_norm "$NORM" --seed 42 --num_epochs 800 --output_dir "$CKPT"
  fi
  for PERT in none slip late_slip multi_slip; do
    python hs_dp/eval_fair_vanilla_dp.py --task tool_hang --dtype ph --perturbation "$PERT"       --ckpt_dir "$CKPT" --n_episodes 100 --seed_offset 100000 --out_dir "$OUT" --tag_suffix "_seed42_n100"
  done
done
echo "=== fair_dp_th42_ab COMPLETE ==="
