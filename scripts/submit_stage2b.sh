#!/bin/bash
# Submit all 5 Stage 2B Slurm jobs with afterok dependency management:
#   Job 1: LIBERO-2 OOD WM training (0..24 strictly) -> Job 3: LIBERO-2 Stage 2B eval (25..49, slip+clean)
#   Job 2: LIBERO-3 OOD WM training (0..24 strictly) -> Job 4: LIBERO-3 Stage 2B eval (25..49, slip+clean)
#   Job 5: LIBERO-4 EEF Impulse eval (25..49, eef_impulse+clean, frozen slip threshold & frozen OOD WM)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results/stage2b_validation

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
fi

run_sbatch() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] sbatch $*" >&2
        echo "DRY_${RANDOM}"
    else
        sbatch --parsable "$@"
    fi
}

echo "=== Submitting Stage 2B (Cross-Task & Cross-Perturbation Validation) ==="

J1=$(run_sbatch -J S2B_G3_L2 scripts/run_gate3.sh libero2 --ood_ratio 0.15 --epochs 80)
echo "Job 1 (LIBERO-2 OOD WM train, seeds 0..24)      : $J1"

J2=$(run_sbatch -J S2B_G3_L3 scripts/run_gate3.sh libero3 --ood_ratio 0.15 --epochs 80)
echo "Job 2 (LIBERO-3 OOD WM train, seeds 0..24)      : $J2"

J3=$(run_sbatch -J S2B_E1_L2 \
    --dependency="afterok:${J1}" \
    --export="ALL,OUT_ROOT=results/stage2b_validation,OUT_TAG=libero2_slip,PRIMARY_MODEL=ood_wm" \
    scripts/run_stage2.sh libero2 \
        --trigger falling_edge --start 25 --n 25 \
        --protocol stage2b_cross_task_perturbation_v1)
echo "Job 3 (E1 LIBERO-2 Slip Stage 2B, afterok:$J1)  : $J3"

J4=$(run_sbatch -J S2B_E2_L3 \
    --dependency="afterok:${J2}" \
    --export="ALL,OUT_ROOT=results/stage2b_validation,OUT_TAG=libero3_slip,PRIMARY_MODEL=ood_wm" \
    scripts/run_stage2.sh libero3 \
        --trigger falling_edge --start 25 --n 25 \
        --protocol stage2b_cross_task_perturbation_v1)
echo "Job 4 (E2 LIBERO-3 Slip Stage 2B, afterok:$J2)  : $J4"

J5=$(run_sbatch -J S2B_E3_L4I \
    --export="ALL,OUT_ROOT=results/stage2b_validation,OUT_TAG=libero4_eef_impulse,PRIMARY_MODEL=ood_wm" \
    scripts/run_stage2.sh libero4 \
        --trigger falling_edge --start 25 --n 25 \
        --perturbation eef_impulse \
        --protocol stage2b_cross_task_perturbation_v1)
echo "Job 5 (E3 LIBERO-4 EEF Impulse Stage 2B, frozen): $J5"

if [[ "$DRY_RUN" -eq 0 ]]; then
    cat > results/stage2b_validation/submitted_jobs.json <<EOF
{
  "protocol": "stage2b_cross_task_perturbation_v1",
  "submitted_at": "$(date -Is)",
  "jobs": {
    "job1_libero2_ood_wm": "$J1",
    "job2_libero3_ood_wm": "$J2",
    "job3_e1_libero2_stage2b": "$J3",
    "job4_e2_libero3_stage2b": "$J4",
    "job5_e3_libero4_eef_impulse": "$J5"
  }
}
EOF
    echo "Saved manifest -> results/stage2b_validation/submitted_jobs.json"
fi
