#!/bin/bash
#SBATCH --account=yangyx2023
#SBATCH --partition=normal
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=r3_b1_sq2s
#SBATCH --output=logs/r3_b1_sq2s_%j.out
#SBATCH --error=logs/r3_b1_sq2s_%j.er

set -e
cd /public/home/yangyx2023/CS290U/Final
source /public/home/yangyx2023/CS290U/Final/activate_hsdp.sh
export HSDP_ROOT=/public/home/yangyx2023/CS290U/Final
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

OUT="$HSDP_ROOT/results/reviewer_audit/multiseed_b1"
mkdir -p "$OUT"

for SEED in 123 456; do
  RUN_DIR="$HSDP_ROOT/checkpoints/baseline1_dp_square_ph_seed${SEED}"
  mkdir -p "$RUN_DIR"
  if [ ! -f "$RUN_DIR/checkpoints/latest.ckpt" ]; then
    cd "$HSDP_ROOT/diffusion_policy"
    python train.py \
      --config-dir=diffusion_policy/config \
      --config-name=train_diffusion_unet_lowdim_workspace \
      task=square_lowdim \
      task.dataset_type=ph \
      training.seed=${SEED} \
      task.dataset.seed=${SEED} \
      training.resume=True \
      training.num_epochs=800 \
      training.rollout_every=200 \
      training.checkpoint_every=200 \
      checkpoint.topk.k=1 \
      dataloader.num_workers=4 \
      val_dataloader.num_workers=2 \
      task.env_runner.test_start_seed=200000 \
      task.env_runner.n_envs=6 \
      task.env_runner.n_train=4 \
      task.env_runner.n_train_vis=0 \
      task.env_runner.n_test=50 \
      task.env_runner.n_test_vis=0 \
      logging.mode=offline \
      hydra.run.dir="$RUN_DIR"
  fi

  cd "$HSDP_ROOT"
  HL_CKPT="$HSDP_ROOT/checkpoints/high_level_square_ph_seed${SEED}/full_memory_dual_head_best.pt"
  for PERT in none slip; do
    for METH in vanilla_dp dp_abort temporal_ensembling bid; do
      python hs_dp/eval_peer_baselines.py \
        --benchmark robomimic --task square --dtype ph \
        --method "$METH" --perturbation "$PERT" \
        --disable_phys_drop --n_episodes 50 --seed_offset 100000 \
        --b1_ckpt_dir "$RUN_DIR" --high_level_ckpt "$HL_CKPT" \
        --out_dir "$OUT" --tag_suffix "_seed${SEED}"
    done
  done
done
echo "=== r3_b1_sq2s COMPLETE ==="
