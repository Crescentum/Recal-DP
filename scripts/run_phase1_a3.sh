#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=06:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=p1_a3_k16
#SBATCH --output=logs/phase1_a3_%j.out
#SBATCH --error=logs/phase1_a3_%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
ulimit -c 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
set -u

# Usage: sbatch scripts/run_phase1_a3.sh <libero2|libero3|libero4|libero8|tool_hang> [extra collect_k16 args]
# Optional env vars:
#   SEED       (default: 42)
TASK="$1"
shift
if [[ $TASK == libero* ]]; then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
fi
SEED="${SEED:-42}"
CKPT_DIR="checkpoints/phase1_a3_k16_${TASK}_${SLURM_JOB_ID}"
OUT_DIR="results/phase1_dynamics/a3_k16_${TASK}_${SLURM_JOB_ID}"
mkdir -p "$CKPT_DIR" "$OUT_DIR"

echo "Phase1-A3 job=$SLURM_JOB_ID host=$(hostname) task=$TASK seed=$SEED out=$OUT_DIR"
python -m recovery.phase1_a3_horizon train_k16 "$TASK" \
    --ckpt_dir "$CKPT_DIR" --ood_ratio 0.15 --seed "$SEED"

python - "$CKPT_DIR" "$OUT_DIR" "$TASK" "$@" <<'PY'
import json
import subprocess
import sys
from pathlib import Path
root, out, task, *extra = sys.argv[1:]
arms = json.loads((Path(root) / "train_k16_summary.json").read_text())["arms"]
specs = []
for kind in ("final", "best"):
    for arm in ("clean", "ood"):
        path = Path(arms[arm][kind + "_ckpt"])
        if not path.is_file():
            raise FileNotFoundError(path)
        specs.append(f"{arm}_{kind}={path}")
if arms["clean"]["updates"] != arms["ood"]["updates"]:
    raise RuntimeError("A3 optimizer update count mismatch")
base = [sys.executable, "-m", "recovery.phase1_a3_horizon"]
subprocess.run(base + ["collect_k16", task, out, "--trigger", "falling_edge", "--k16_ckpt",
                       arms["ood"]["final_ckpt"], *extra], check=True)
subprocess.run(base + ["eval_k16", out, "--k16_models", *specs], check=True)
PY
echo "PHASE 1 A3 COMPLETE $OUT_DIR"
