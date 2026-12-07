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
TASK_NAME=${1:?Need task: square, can, or tool_hang}
DTYPE=${2:?Need dtype: ph or mh}
EPOCHS=${3:-1000}
DEF_W=${4:-1.15}
HSDP_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

source "$HSDP_ROOT/activate_hsdp.sh"
echo "=== SLURM Job $SLURM_JOB_ID on $(hostname) | HS-DP Full Pipeline | ${TASK_NAME}_${DTYPE} | Epochs=${EPOCHS} | w=${DEF_W} ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv

# 1. Train Leak-Free High-Level Dual-Head Network (+ Ablation 1 Single-Frame)
echo ">>> [Stage 1/4] Training High-Level Stage+Progress Net (incl. Ablation 1 Single-Frame)..."
python "$HSDP_ROOT/hs_dp/train_high_level.py" \
    --benchmark robomimic \
    --task "$TASK_NAME" \
    --dtype "$DTYPE" \
    --epochs 40 \
    --batch_size 256

# 2. Train Low-Level Stage-Conditioned Diffusion Policy (CFSG Dropout p=0.1)
echo ">>> [Stage 2/4] Training Low-Level Stage-Conditioned DP (CFSG)..."
python "$HSDP_ROOT/hs_dp/train_stage_dp.py" \
    --benchmark robomimic \
    --task "$TASK_NAME" \
    --dtype "$DTYPE" \
    --num_epochs "$EPOCHS" \
    --batch_size 256 \
    --stage_drop_prob 0.1 \
    --guidance_scale "$DEF_W" \
    --save_every 200

# 3. Closed-Loop HS-DP, CFSG Sweep & Ablations (50 episodes each)
echo ">>> [Stage 3/4] Running Closed-Loop HS-DP, CFSG Sweep & Ablations (50 eps each)..."
for W in 1.0 1.15 1.25 1.5; do
    python "$HSDP_ROOT/hs_dp/eval_hsdp_closed_loop.py" \
        --task "$TASK_NAME" --dtype "$DTYPE" \
        --variant full_hsdp --perturbation none \
        --guidance_scale "$W" --n_episodes 50
done

for VARIANT in ablation1_single_frame ablation2_no_cfsg ablation3_no_rollback oracle_stage; do
    W_RUN=$([ "$VARIANT" = "ablation2_no_cfsg" ] && echo "1.0" || echo "$DEF_W")
    python "$HSDP_ROOT/hs_dp/eval_hsdp_closed_loop.py" \
        --task "$TASK_NAME" --dtype "$DTYPE" \
        --variant "$VARIANT" --perturbation none \
        --guidance_scale "$W_RUN" --n_episodes 50
done

for VARIANT in full_hsdp ablation3_no_rollback ablation1_single_frame; do
    python "$HSDP_ROOT/hs_dp/eval_hsdp_closed_loop.py" \
        --task "$TASK_NAME" --dtype "$DTYPE" \
        --variant "$VARIANT" --perturbation slip \
        --guidance_scale "$DEF_W" --n_episodes 50
done

# 4. Peer SOTA Baselines (Vanilla DP, BID ICLR 2025, Temporal Ensembling)
echo ">>> [Stage 4/4] Running Peer SOTA Baselines (none & slip, 50 eps each)..."
for METH in vanilla_dp bid temporal_ensembling; do
    for PERT in none slip; do
        python "$HSDP_ROOT/hs_dp/eval_peer_baselines.py" \
            --benchmark robomimic --task "$TASK_NAME" --dtype "$DTYPE" \
            --method "$METH" --perturbation "$PERT" --n_episodes 50
    done
done

echo "=== HS-DP Full Pipeline Complete for ${TASK_NAME}_${DTYPE} ==="
