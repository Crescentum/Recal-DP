#!/bin/bash
#SBATCH --account=yangyx2023
#SBATCH --partition=normal
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=r3_lib_cf
#SBATCH --output=logs/r3_lib_cf_%j.out
#SBATCH --error=logs/r3_lib_cf_%j.er

set -e
cd /public/home/yangyx2023/CS290U/Final
source /public/home/yangyx2023/CS290U/Final/activate_hsdp.sh
export HSDP_ROOT=/public/home/yangyx2023/CS290U/Final
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

# 1. Unified single-GPU latency benchmark (mean, p50, p99 + standalone HL monitor overhead)
python scripts/bench_same_gpu_latency.py

OUT_FAIR="$HSDP_ROOT/results/reviewer_audit/libero_fair"
OUT_CF="$HSDP_ROOT/results/reviewer_audit/libero_counterfactuals"
mkdir -p "$OUT_FAIR" "$OUT_CF"

LL2="checkpoints/visual_stage_dp_libero_10_task2/latest.pt"
HL2="checkpoints/visual_high_level_libero_10_task2/visual_full_memory_dual_head_best.pt"
LL3="checkpoints/visual_stage_dp_libero_10_task3/latest.pt"
HL3="checkpoints/visual_high_level_libero_10_task3/visual_full_memory_dual_head_best.pt"
LL8="checkpoints/visual_stage_dp_libero_10_task8/latest.pt"
HL8="checkpoints/visual_high_level_libero_10_task8/visual_full_memory_dual_head_best.pt"

# 2. LIBERO-10 Task 3 at unified w=1.0 (zero-exception hyperparameter protocol)
for VAR in full_hsdp ablation3_no_rollback oracle_stage; do
  for PERT in none slip; do
    python hs_dp/eval_libero_closed_loop.py \
      --suite libero_10 --task_id 3 --modality visual --variant "$VAR" \
      --high_level_ckpt "$HL3" --low_level_ckpt "$LL3" \
      --perturbation "$PERT" --guidance_scale 1.0 --num_episodes 50 --out_dir "$OUT_FAIR"
  done
done

# 3. LIBERO Tasks 2 & 3 Post-Slip Null-Stage (w=0.0) Counterfactual on exact same U-Net weights
for VAR in full_hsdp ablation3_no_rollback; do
  python hs_dp/eval_libero_closed_loop.py \
    --suite libero_10 --task_id 2 --modality visual --variant "$VAR" \
    --high_level_ckpt "$HL2" --low_level_ckpt "$LL2" \
    --perturbation slip --guidance_scale 1.0 --post_slip_null_stage \
    --num_episodes 50 --out_dir "$OUT_CF" --tag_suffix "_nullslip"

  python hs_dp/eval_libero_closed_loop.py \
    --suite libero_10 --task_id 3 --modality visual --variant "$VAR" \
    --high_level_ckpt "$HL3" --low_level_ckpt "$LL3" \
    --perturbation slip --guidance_scale 1.0 --post_slip_null_stage \
    --num_episodes 50 --out_dir "$OUT_CF" --tag_suffix "_nullslip"
done

# 4. LIBERO Task 8 3-Mask (Zero / Oracle / FSM) + Episode-Equal Confusion Matrix + Grip-Lost & Lagged-Mask Ablations
python hs_dp/eval_libero_closed_loop.py \
  --suite libero_10 --task_id 8 --modality visual --variant full_hsdp \
  --high_level_ckpt "$HL8" --low_level_ckpt "$LL8" \
  --perturbation slip --guidance_scale 1.0 --num_episodes 50 --out_dir "$OUT_CF" --tag_suffix "_3mask"

python hs_dp/eval_libero_closed_loop.py \
  --suite libero_10 --task_id 8 --modality visual --variant full_hsdp \
  --high_level_ckpt "$HL8" --low_level_ckpt "$LL8" \
  --perturbation slip --guidance_scale 1.0 --disable_grip_lost \
  --num_episodes 50 --out_dir "$OUT_CF" --tag_suffix "_nogriplost"

python hs_dp/eval_libero_closed_loop.py \
  --suite libero_10 --task_id 2 --modality visual --variant full_hsdp \
  --high_level_ckpt "$HL2" --low_level_ckpt "$LL2" \
  --perturbation slip --guidance_scale 1.0 --disable_grip_lost \
  --num_episodes 50 --out_dir "$OUT_CF" --tag_suffix "_nogriplost"

for PERT in none slip; do
  python hs_dp/eval_libero_closed_loop.py \
    --suite libero_10 --task_id 8 --modality visual --variant full_hsdp \
    --high_level_ckpt "$HL8" --low_level_ckpt "$LL8" \
    --perturbation "$PERT" --guidance_scale 1.0 --online_lagged_mask \
    --num_episodes 50 --out_dir "$OUT_CF" --tag_suffix "_lagm"
done
echo "=== r3_lib_cf COMPLETE ==="
