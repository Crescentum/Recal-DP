#!/bin/bash
#SBATCH --account=mayuexin-critical
#SBATCH --partition=critical
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --exclude=ai_gpu28,ai_gpu29,ai_gpu30,ai_gpu31,ai_gpu32,ai_gpu33
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
TASK_ID=${1:?Need LIBERO-10 task_id (0..9)}
EPOCHS=${2:-300}
DEF_W=${3:-1.25}
HSDP_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

source "$HSDP_ROOT/activate_hsdp.sh"
echo "=== SLURM Job $SLURM_JOB_ID on $(hostname) | Visual HS-DP Pipeline | LIBERO-10 Task ${TASK_ID} | Epochs=${EPOCHS} | w=${DEF_W} ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

HL_DIR="$HSDP_ROOT/checkpoints/visual_high_level_libero_10_task${TASK_ID}"
LL_DIR="$HSDP_ROOT/checkpoints/visual_stage_dp_libero_10_task${TASK_ID}"
OUT_DIR="$HSDP_ROOT/results/eval_libero"
PERTURB_STEP=$([ "$TASK_ID" -eq 8 ] && echo "120" || echo "90")

# 1. Train Leak-Free Visual High-Level Dual-Head Network (+ Ablation 1 Single-Frame)
echo ">>> [Stage 1/4] Training Visual High-Level Net (ResNet-18 + SpatialSoftmax + GRU)..."
python "$HSDP_ROOT/hs_dp/train_visual_high_level.py" \
    --benchmark libero \
    --libero_suite libero_10 \
    --libero_task_id "$TASK_ID" \
    --epochs 20 \
    --batch_size 32 \
    --num_workers 4

# 2. Train Visual Low-Level Stage-Conditioned Diffusion Policy (CFSG Dropout p=0.1)
echo ">>> [Stage 2/4] Training Visual Low-Level Stage-DP (CFSG)..."
python "$HSDP_ROOT/hs_dp/train_visual_stage_dp.py" \
    --benchmark libero \
    --libero_suite libero_10 \
    --libero_task_id "$TASK_ID" \
    --num_epochs "$EPOCHS" \
    --batch_size 64 \
    --stage_drop_prob 0.1 \
    --guidance_scale "$DEF_W" \
    --save_every 50 \
    --num_workers 4

# 3. Closed-Loop Visual Evaluation (Standard + CFSG Sweep + Slip Perturbation + Ablations, 50 eps each)
echo ">>> [Stage 3/4] Running Visual Closed-Loop HS-DP & Ablation Evaluations (50 eps each)..."
for W in 1.15 1.25 1.5; do
    python "$HSDP_ROOT/hs_dp/eval_libero_closed_loop.py" \
        --suite libero_10 --task_id "$TASK_ID" \
        --modality visual --variant full_hsdp \
        --high_level_ckpt "$HL_DIR/visual_full_memory_dual_head_best.pt" \
        --low_level_ckpt "$LL_DIR/latest.pt" \
        --perturbation none --guidance_scale "$W" --num_episodes 50 \
        --save_video_episodes 2 --out_dir "$OUT_DIR"
done

for VARIANT in ablation2_no_cfsg ablation3_no_rollback; do
    W_RUN=$([ "$VARIANT" = "ablation2_no_cfsg" ] && echo "1.0" || echo "$DEF_W")
    python "$HSDP_ROOT/hs_dp/eval_libero_closed_loop.py" \
        --suite libero_10 --task_id "$TASK_ID" \
        --modality visual --variant "$VARIANT" \
        --high_level_ckpt "$HL_DIR/visual_full_memory_dual_head_best.pt" \
        --low_level_ckpt "$LL_DIR/latest.pt" \
        --perturbation none --guidance_scale "$W_RUN" --num_episodes 50 \
        --out_dir "$OUT_DIR"
done

python "$HSDP_ROOT/hs_dp/eval_libero_closed_loop.py" \
    --suite libero_10 --task_id "$TASK_ID" \
    --modality visual --variant ablation1_single_frame \
    --high_level_ckpt "$HL_DIR/visual_ablation1_single_frame_best.pt" \
    --low_level_ckpt "$LL_DIR/latest.pt" \
    --perturbation none --guidance_scale "$DEF_W" --num_episodes 50 \
    --out_dir "$OUT_DIR"

for VARIANT in full_hsdp ablation3_no_rollback; do
    python "$HSDP_ROOT/hs_dp/eval_libero_closed_loop.py" \
        --suite libero_10 --task_id "$TASK_ID" \
        --modality visual --variant "$VARIANT" \
        --high_level_ckpt "$HL_DIR/visual_full_memory_dual_head_best.pt" \
        --low_level_ckpt "$LL_DIR/latest.pt" \
        --perturbation slip --perturb_step "$PERTURB_STEP" --perturb_duration 6 \
        --guidance_scale "$DEF_W" --num_episodes 50 \
        --save_video_episodes 2 --out_dir "$OUT_DIR"
done

python "$HSDP_ROOT/hs_dp/eval_libero_closed_loop.py" \
    --suite libero_10 --task_id "$TASK_ID" \
    --modality visual --variant ablation1_single_frame \
    --high_level_ckpt "$HL_DIR/visual_ablation1_single_frame_best.pt" \
    --low_level_ckpt "$LL_DIR/latest.pt" \
    --perturbation slip --perturb_step "$PERTURB_STEP" --perturb_duration 6 \
    --guidance_scale "$DEF_W" --num_episodes 50 \
    --out_dir "$OUT_DIR"

# 4. Visual Peer SOTA Baselines (Vanilla DP, BID ICLR 2025, Temporal Ensembling)
echo ">>> [Stage 4/4] Running Visual Peer SOTA Baselines (none & slip, 50 eps each)..."
for METH in vanilla_dp bid temporal_ensembling; do
    for PERT in none slip; do
        python "$HSDP_ROOT/hs_dp/eval_peer_baselines.py" \
            --benchmark libero --suite libero_10 --task_id "$TASK_ID" \
            --method "$METH" --perturbation "$PERT" --n_episodes 50 \
            --out_dir "$OUT_DIR"
    done
done

echo "=== Visual HS-DP Full Pipeline Complete for LIBERO-10 Task ${TASK_ID} ==="
