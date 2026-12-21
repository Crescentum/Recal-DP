#!/bin/bash
#SBATCH --account=yangyx2023
#SBATCH --partition=normal
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=s0_stg_ovr
#SBATCH --output=logs/s0_stg_ovr_%j.out
#SBATCH --error=logs/s0_stg_ovr_%j.err

set -e
cd /public/home/yangyx2023/CS290U/Final
source /public/home/yangyx2023/CS290U/Final/activate_hsdp.sh
export HSDP_ROOT=/public/home/yangyx2023/CS290U/Final
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

OUT="$HSDP_ROOT/results/reviewer_audit/c1_stage_causal"
mkdir -p "$OUT"
for TASK in tool_hang square; do
  for SEED in 42 123 456; do
    if [ "$SEED" = "42" ]; then
      LL="$HSDP_ROOT/checkpoints/stage_dp_${TASK}_ph/latest.pt"
      HL="$HSDP_ROOT/checkpoints/high_level_${TASK}_ph/full_memory_dual_head_best.pt"
      NEPS=100; SUFF="_seed42_n100"
    else
      LL="$HSDP_ROOT/checkpoints/stage_dp_${TASK}_ph_seed${SEED}/latest.pt"
      HL="$HSDP_ROOT/checkpoints/high_level_${TASK}_ph_seed${SEED}/full_memory_dual_head_best.pt"
      NEPS=50; SUFF="_seed${SEED}_n50"
    fi
    for OVR in null random; do
      for PERT in none slip; do
        python hs_dp/eval_hsdp_closed_loop.py           --task "$TASK" --dtype ph --variant ablation3_no_rollback           --perturbation "$PERT" --guidance_scale 1.0 --disable_phys_drop           --stage_override "$OVR" --low_ckpt "$LL" --high_ckpt "$HL"           --n_episodes "$NEPS" --seed_offset 100000 --out_dir "$OUT" --tag_suffix "$SUFF"
      done
    done
  done
done
echo "=== s0_stg_ovr COMPLETE ==="
