#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=fair_th_glob42
#SBATCH --output=logs/fair_th_glob42_%j.out
#SBATCH --error=logs/fair_th_glob42_%j.err

set -e
export HSDP_ROOT="${HSDP_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$HSDP_ROOT"
source "$HSDP_ROOT/activate_hsdp.sh"
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

CKPT_DIR="$HSDP_ROOT/checkpoints/fair_vanilla_dp_global_scalar_tool_hang_ph_seed42"
OUT_DIR="$HSDP_ROOT/results/reviewer_audit/fair_vanilla_dp"
mkdir -p "$OUT_DIR"

python hs_dp/train_fair_vanilla_dp.py \
  --task tool_hang --dtype ph --obs_norm global_scalar \
  --num_epochs 800 --seed 42 --output_dir "$CKPT_DIR"

for PERT in none slip late_slip multi_slip; do
  python hs_dp/eval_fair_vanilla_dp.py \
    --task tool_hang --dtype ph --perturbation "$PERT" \
    --ckpt_dir "$CKPT_DIR" --n_episodes 100 --seed_offset 100000 \
    --out_dir "$OUT_DIR" --tag_suffix "_seed42_n100"
done
echo "=== fair_th_glob42 COMPLETE ==="
