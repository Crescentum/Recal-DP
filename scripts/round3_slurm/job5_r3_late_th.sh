#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=r3_late_th
#SBATCH --output=logs/r3_late_th_%j.out
#SBATCH --error=logs/r3_late_th_%j.err

set -e
export HSDP_ROOT="${HSDP_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd $HSDP_ROOT
source $HSDP_ROOT/activate_hsdp.sh
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

OUT="$HSDP_ROOT/results/reviewer_audit/late_multi_slip"
mkdir -p "$OUT"

# 1. Online H=10 lagged FSM mask parity check (train-test lag consistency, N=100)
for PERT in none slip; do
  python hs_dp/eval_hsdp_closed_loop.py \
    --task tool_hang --dtype ph --variant full_hsdp \
    --perturbation "$PERT" --guidance_scale 1.0 --disable_phys_drop --online_lagged_mask \
    --n_episodes 100 --seed_offset 100000 --out_dir "$OUT" --tag_suffix "_n100"
done

# 2. Post-Transition Late-Stage Slip (Stage 3 tool pre-hook drop) & Multi-Slip (N=100 paired)
for PERT in late_slip multi_slip; do
  for VAR in full_hsdp ablation3_no_rollback oracle_stage; do
    python hs_dp/eval_hsdp_closed_loop.py \
      --task tool_hang --dtype ph --variant "$VAR" \
      --perturbation "$PERT" --guidance_scale 1.0 --disable_phys_drop \
      --n_episodes 100 --seed_offset 100000 --out_dir "$OUT" --tag_suffix "_n100"
  done

  for METH in vanilla_dp dp_abort temporal_ensembling bid; do
    python hs_dp/eval_peer_baselines.py \
      --benchmark robomimic --task tool_hang --dtype ph \
      --method "$METH" --perturbation "$PERT" --disable_phys_drop \
      --n_episodes 100 --seed_offset 100000 --out_dir "$OUT" --tag_suffix "_n100"
  done
done
echo "=== r3_late_th COMPLETE ==="
