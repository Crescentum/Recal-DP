#!/bin/bash
# Submit Phase 1 (Dynamics Improvement) Slurm jobs:
#   - A1: Offline factual vs mismatched action sensitivity across all 6 Stage 2/2B datasets (zero sim)
#   - Optional --a3-pilot: K8 vs K16 long-horizon comparison on libero2, libero3 (requires K16 simulation)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results/phase1_dynamics

DRY_RUN=0
A3_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --a3-pilot) A3_ONLY=1 ;;
        *) echo "Unknown arg: $arg (supported: --dry-run, --a3-pilot)" >&2; exit 2 ;;
    esac
done

run_sbatch() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] sbatch $*" >&2
        echo "DRY_${RANDOM}"
    else
        sbatch --parsable "$@"
    fi
}

echo "=== Phase 1: Dynamics Improvement Submission ==="
if [[ "$A3_ONLY" -eq 1 ]]; then
    for task in libero2 libero3; do
        cache="results/phase1_dynamics/cache/$task/post_slip_frozen_dp_v3.npz"
        if [[ "$DRY_RUN" -eq 0 && ! -f "$cache" ]]; then
            echo "Missing $cache" >&2
            exit 1
        fi
    done
    for task in libero2 libero3; do
        run_sbatch -J "P1_A3_$task" scripts/run_phase1_a3.sh "$task" --start 25 --n 5
    done
    exit 0
fi
run_sbatch -J P1_A1_ALL scripts/run_phase1_a1.sh
