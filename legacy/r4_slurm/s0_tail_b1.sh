#!/bin/bash
#SBATCH --account=yangyx2023
#SBATCH --partition=normal
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=s0_tail_b1
#SBATCH --output=logs/s0_tail_b1_%j.out
#SBATCH --error=logs/s0_tail_b1_%j.err

set -e
cd /public/home/yangyx2023/CS290U/Final
source /public/home/yangyx2023/CS290U/Final/activate_hsdp.sh
export HSDP_ROOT=/public/home/yangyx2023/CS290U/Final
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

OUT="$HSDP_ROOT/results/reviewer_audit/multiseed_b1"
mkdir -p "$OUT"
for SEED in 123 456; do
  RUN_DIR="$HSDP_ROOT/checkpoints/baseline1_dp_tool_hang_ph_seed${SEED}"
  for METH in temporal_ensembling bid; do
    python hs_dp/eval_peer_baselines.py       --benchmark robomimic --task tool_hang --dtype ph       --method "$METH" --perturbation slip --disable_phys_drop       --n_episodes 50 --seed_offset 100000 --b1_ckpt_dir "$RUN_DIR"       --out_dir "$OUT" --tag_suffix "_seed${SEED}"
  done
done
python hs_dp/eval_peer_baselines.py   --benchmark robomimic --task square --dtype ph   --method bid --perturbation slip --disable_phys_drop   --n_episodes 50 --seed_offset 100000   --b1_ckpt_dir "$HSDP_ROOT/checkpoints/baseline1_dp_square_ph_seed456"   --out_dir "$OUT" --tag_suffix "_seed456"
echo "=== s0_tail_b1 COMPLETE ==="
