#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --job-name=r3_lat_p99
#SBATCH --output=logs/r3_lat_p99_%j.out
#SBATCH --error=logs/r3_lat_p99_%j.err

set -e
export HSDP_ROOT="${HSDP_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd $HSDP_ROOT
source $HSDP_ROOT/activate_hsdp.sh
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/diffusion_policy:$PYTHONPATH"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('Node:', '$(hostname)', 'GPU:', torch.cuda.get_device_name(0))"

python scripts/bench_same_gpu_latency.py
echo "=== r3_lat_p99 COMPLETE ==="
