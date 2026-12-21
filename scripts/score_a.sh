#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --job-name=A_score
#SBATCH --output=logs/score_%j.out
#SBATCH --error=logs/score_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root="results/recovery/$1"
sha256sum recovery/analyze.py recovery/verify_wm.py scripts/score_a.sh > "$root/analysis.sha256"
python -m recovery.analyze "$root" --partial
python -m recovery.verify_wm "$root" --partial
python -m recovery.analyze "$root"
python -m recovery.verify_wm "$root"
echo "SCORING COMPLETE $root"
