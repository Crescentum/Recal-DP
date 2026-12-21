#!/bin/bash
#SBATCH --account=yangyx2023
#SBATCH --partition=normal
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=s0_prog_sq3s
#SBATCH --output=logs/s0_prog_sq3s_%j.out
#SBATCH --error=logs/s0_prog_sq3s_%j.err

set -e
cd /public/home/yangyx2023/CS290U/Final
source /public/home/yangyx2023/CS290U/Final/activate_hsdp.sh
export HSDP_ROOT=/public/home/yangyx2023/CS290U/Final
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

OUT="$HSDP_ROOT/results/reviewer_audit/c1_stage_causal"
mkdir -p "$OUT"
for SEED in 42 123 456; do
  CKPT="$HSDP_ROOT/checkpoints/progress_dp_square_ph_seed${SEED}"
  mkdir -p "$CKPT"
  if [ ! -f "$CKPT/latest.pt" ]; then
    python hs_dp/train_progress_dp.py --task square --dtype ph --seed "$SEED" --num_epochs 800 --output_dir "$CKPT"
  fi
  if [ "$SEED" = "42" ]; then NEPS=100; SUFF="_seed42_n100"; else NEPS=50; SUFF="_seed${SEED}_n50"; fi
  for MODE in progress_gru wall_time; do
    for PERT in none slip; do
      python hs_dp/eval_progress_dp.py --task square --dtype ph --mode "$MODE" --perturbation "$PERT"         --ckpt_dir "$CKPT" --n_episodes "$NEPS" --seed_offset 100000 --out_dir "$OUT" --tag_suffix "$SUFF"
    done
  done
done
echo "=== s0_prog_sq3s COMPLETE ==="
