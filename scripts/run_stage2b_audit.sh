#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=03:00:00
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --job-name=stage2b_audit
#SBATCH --output=logs/stage2b_audit_%j.out
#SBATCH --error=logs/stage2b_audit_%j.err
# Run from Final2 after all three collectors finish:
# sbatch scripts/run_stage2b_audit.sh <E1-dir> <E2-dir> <E3-dir>
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate_hsdp.sh
set -u
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
[[ $# -eq 3 ]] || { echo 'Expected E1 E2 E3 directories in that order' >&2; exit 2; }
python - "$@" <<'PY'
import json,sys
from pathlib import Path
from recovery.stage2b_protocol import check_cohort
for path, task in zip(sys.argv[1:], ("libero2","libero3","libero4")):
    d=Path(path)
    c=json.loads((d/"config.json").read_text())
    check_cohort(c)
    if c["task"] != task or not c["protocol"].startswith("stage2b"):
        raise ValueError(path)
    for seed in range(25,50):
        for mode in c["modes"]:
            if not (d/f"{seed}_{mode}.json").is_file():
                raise ValueError(f"Incomplete cohort {d}")
PY
out="results/stage2b_validation/audit_${SLURM_JOB_ID}"
mkdir "$out"
for d in "$@"; do
    python -m recovery.stage2b_audit replay "$d"
    python -m recovery.stage2_eval "$d" --audited
done
python -m recovery.stage2b_summary "$@" --audited --out "$out/primary.json"
for t in libero2 libero3; do
    if [[ "$t" == libero2 ]]; then d="$1"; else d="$2"; fi
    pair="checkpoints/stage2b_matched_${SLURM_JOB_ID}/$t"
    python -m recovery.stage2b_audit train "$pair" --task "$t"
    python -m recovery.stage2_eval "$d" --matched_dir "$pair"
done
python -m recovery.stage2b_summary "$1" "$2" --matched --out "$out/matched.json"

