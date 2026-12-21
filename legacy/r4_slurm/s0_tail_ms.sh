#!/bin/bash
#SBATCH --account=yangyx2023
#SBATCH --partition=normal
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=s0_tail_ms
#SBATCH --output=logs/s0_tail_ms_%j.out
#SBATCH --error=logs/s0_tail_ms_%j.err

set -e
cd /public/home/yangyx2023/CS290U/Final
source /public/home/yangyx2023/CS290U/Final/activate_hsdp.sh
export HSDP_ROOT=/public/home/yangyx2023/CS290U/Final
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

OUT="$HSDP_ROOT/results/reviewer_audit/late_multi_slip"
mkdir -p "$OUT"
python hs_dp/eval_hsdp_closed_loop.py   --task tool_hang --dtype ph --variant oracle_stage   --perturbation multi_slip --guidance_scale 1.0 --disable_phys_drop   --n_episodes 100 --seed_offset 100000 --out_dir "$OUT" --tag_suffix "_n100"
for METH in vanilla_dp dp_abort temporal_ensembling bid; do
  python hs_dp/eval_peer_baselines.py     --benchmark robomimic --task tool_hang --dtype ph     --method "$METH" --perturbation multi_slip --disable_phys_drop     --n_episodes 100 --seed_offset 100000 --out_dir "$OUT" --tag_suffix "_n100"
done
echo "=== s0_tail_ms COMPLETE ==="
