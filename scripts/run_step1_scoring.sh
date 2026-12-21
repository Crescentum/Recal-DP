#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=step1_scoring
#SBATCH --output=logs/step1_scoring_%j.out
#SBATCH --error=logs/step1_scoring_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
set -u

echo "Step1 Scoring job=$SLURM_JOB_ID host=$(hostname) args=$*"

if [[ $# -gt 0 ]]; then
    python -m recovery.step1_eval_scoring "$@"
else
    # Default: evaluate all three Gate 1 diverse-candidate runs in one ~2 min job
    python -m recovery.step1_eval_scoring results/gate_tests/gate1_tool_hang_1118759
    python -m recovery.step1_eval_scoring results/gate_tests/gate1_libero4_1118760
    python -m recovery.step1_eval_scoring results/gate_tests/gate1_libero8_1118761
fi
echo "STEP 1 SCORING COMPLETE"
