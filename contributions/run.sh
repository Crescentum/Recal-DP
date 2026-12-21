#!/bin/bash
#SBATCH --partition=normal
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --cpus-per-task=6
#SBATCH --time=06:00:00
#SBATCH --job-name=dp_recovery
#SBATCH --output=logs/recovery_%j.out
#SBATCH --error=logs/recovery_%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
case "${1:-}" in
    verify)
        python3 -B contributions/c1.py
        python3 -B contributions/c2.py
        exit ;;
    c1|c2) ;;
    *) echo 'Usage: bash contributions/run.sh verify | sbatch contributions/run.sh c1 libero2|libero3 | sbatch contributions/run.sh c2' >&2; exit 2 ;;
esac
source ./activate_hsdp.sh
set -u
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
out="results/contributions/${1}_${SLURM_JOB_ID:?Use sbatch from repository root}"
mkdir -p results/contributions
mkdir "$out"
sha256sum recovery/{proposals,stage2_collect,stage2_eval,stage2b_audit,gate3_ood_wm}.py > "$out/sources.sha256"
if [[ $1 == c1 ]]; then
    [[ ${2:-} == libero2 || ${2:-} == libero3 ]] || exit 2
    python -m recovery.stage2_collect "$2" "$out" --trigger falling_edge --start 25 --n 25 \
        --protocol stage2b_cross_task_perturbation_v1
    python contributions/c1.py --run "$out" > "$out/c1_slip.json"
    python contributions/c1.py --run "$out" --mode clean > "$out/c1_clean.json"
    exit
fi
for task in libero2 libero3; do
    if [[ $task == libero2 ]]; then job=1121460; else job=1121461; fi
    source_dir="results/stage2b_validation/${task}_slip_$job"
    d="$out/$task"
    mkdir "$d"
    cp "$source_dir/config.json" "$source_dir"/[0-9]*.json "$source_dir"/[0-9]*.npz "$d/"
    if [[ -d "$source_dir/fifo_events" ]]; then cp -r "$source_dir/fifo_events" "$d/"; fi
    python -m recovery.stage2b_audit train "$d/pair" --task "$task"
    python -m recovery.stage2_eval "$d" --matched_dir "$d/pair"
done
python contributions/c2.py --rerun "$out" > "$out/c2.json"
