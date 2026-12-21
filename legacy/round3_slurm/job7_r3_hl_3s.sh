#!/bin/bash
#SBATCH --account=yangyx2023
#SBATCH --partition=normal
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=r3_hl_3s
#SBATCH --output=logs/r3_hl_3s_%j.out
#SBATCH --error=logs/r3_hl_3s_%j.er

set -e
cd /public/home/yangyx2023/CS290U/Final
source /public/home/yangyx2023/CS290U/Final/activate_hsdp.sh
export HSDP_ROOT=/public/home/yangyx2023/CS290U/Final
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

OUT="$HSDP_ROOT/results/reviewer_audit/hl_5way_3seed"
mkdir -p "$OUT"

# 1. Train 5-way High-Level models across seeds 42, 123, 456 on ToolHang-PH & Square-PH
for TASK in tool_hang square; do
  for SEED in 42 123 456; do
    HL_DIR="$HSDP_ROOT/checkpoints/high_level_5way_${TASK}_ph_seed${SEED}"
    if [ ! -f "$HL_DIR/ablation_5way_high_level_report.json" ]; then
      python hs_dp/train_high_level.py \
        --benchmark robomimic --task "$TASK" --dtype ph \
        --seed "$SEED" --run_full_5way --output_dir "$HL_DIR"
    fi
    cp "$HL_DIR/ablation_5way_high_level_report.json" "$OUT/offline_5way_${TASK}_ph_seed${SEED}.json"
  done
done

# 2. Evaluate w/o Rollback (ablation3_no_rollback) on seeds 123, 456 (completing 3-seed N=150 for w/o RB)
for TASK in tool_hang square; do
  for SEED in 123 456; do
    LL_CKPT="$HSDP_ROOT/checkpoints/stage_dp_${TASK}_ph_seed${SEED}/latest.pt"
    HL_CKPT="$HSDP_ROOT/checkpoints/high_level_${TASK}_ph_seed${SEED}/full_memory_dual_head_best.pt"
    for PERT in none slip; do
      python hs_dp/eval_hsdp_closed_loop.py \
        --task "$TASK" --dtype ph --variant ablation3_no_rollback \
        --perturbation "$PERT" --guidance_scale 1.0 --disable_phys_drop \
        --low_ckpt "$LL_CKPT" --high_ckpt "$HL_CKPT" \
        --n_episodes 50 --seed_offset 100000 --out_dir "$OUT" --tag_suffix "_seed${SEED}"
    done
  done
done

# 3. Closed-loop 5-way High-Level online evaluation at unified w=1.0 (3 seeds x 50 eps = 150 eps, plus N=100 on seed 42)
for TASK in tool_hang square; do
  for SEED in 42 123 456; do
    if [ "$SEED" = "42" ]; then
      LL_CKPT="$HSDP_ROOT/checkpoints/stage_dp_${TASK}_ph/latest.pt"
      NEPS=100
      SUFF="_seed42_n100"
    else
      LL_CKPT="$HSDP_ROOT/checkpoints/stage_dp_${TASK}_ph_seed${SEED}/latest.pt"
      NEPS=50
      SUFF="_seed${SEED}_n50"
    fi
    HL_DIR="$HSDP_ROOT/checkpoints/high_level_5way_${TASK}_ph_seed${SEED}"

    for VAR in ablation1_single_frame ablation_gru_only ablation_mask_only ablation_leaky_unlagged full_hsdp; do
      if [ "$VAR" = "full_hsdp" ]; then
        HCKPT="$HL_DIR/full_memory_dual_head_best.pt"
      else
        HCKPT="$HL_DIR/${VAR}_best.pt"
      fi
      for PERT in none slip; do
        python hs_dp/eval_hsdp_closed_loop.py \
          --task "$TASK" --dtype ph --variant "$VAR" \
          --perturbation "$PERT" --guidance_scale 1.0 --disable_phys_drop \
          --low_ckpt "$LL_CKPT" --high_ckpt "$HCKPT" \
          --n_episodes "$NEPS" --seed_offset 100000 --out_dir "$OUT" --tag_suffix "$SUFF"
      done
    done
  done
done
echo "=== r3_hl_3s COMPLETE ==="
