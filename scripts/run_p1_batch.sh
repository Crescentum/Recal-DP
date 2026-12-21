#!/usr/bin/env bash
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Submit from Final2. Each step fails closed if its inputs differ from the frozen run.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
stage=${1:?}; task=${2:?}; c1=${3:?}; c2=${4:?}
[[ "$c1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ && "$c2" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || exit 2
[[ "$task" == libero5 || "$task" == libero9 || "$task" == pair ]] || exit 2
batch="results/c2_suite/$c2/p1_schedule"
sha256sum -c "$batch/sources.sha256"
base="results/c1_suite/$c1"
dest="results/c2_suite/$c2"
check_stage() {
    bash scripts/run_p1_workflow.sh verify "$1" "$2" "$c1" "$c2"
}
case "$stage" in
calibrate)
    check_stage models "$task"
    bash scripts/run_c1_suite.sh audit "$c1" "$task"
    if [[ ! -e "$base/models/$task/calibration.json" ]]; then
        bash scripts/run_c1_suite.sh calibrate "$c1" "$task"
    fi
    check_stage calibration "$task"
    if [[ ! -e "$dest/p1_history/$task.json" ]]; then
        read -r exposed < "$batch/$task.exposure"
        bash scripts/run_p1_workflow.sh write_history "$task" "$exposed" "$(cat "$batch/$task.review")" "$c1" "$c2"
    fi
    check_stage history "$task"
    ;;
c1_collect)
    check_stage history "$task"
    bash scripts/run_c1_suite.sh collect "$c1" "$task"
    check_stage c1_collect "$task"
    ;;
c2_collect)
    check_stage history "$task"
    bash scripts/run_c2_suite.sh p1_collect "$c2" "$task" "$c1"
    check_stage c2_collect "$task"
    ;;
c2_train)
    check_stage c2_collect "$task"
    bash scripts/run_c2_suite.sh p1_train "$c2" "$task" "$c1"
    check_stage c2_train "$task"
    ;;
c1_report)
    for t in libero5 libero9; do check_stage c1_collect "$t"; done
    bash scripts/run_c1_suite.sh report "$c1" libero5_slip libero9_slip
    ;;
c2_eval)
    for t in libero5 libero9; do check_stage history "$t"; check_stage c2_train "$t"; done
    bash scripts/run_c2_suite.sh p1_eval "$c2" "$c1"
    ;;
summary)
    mapfile -t jobs < "$batch/jobs.txt"
    bash scripts/run_p1_workflow.sh summarize "$c1" "$c2" "${jobs[@]}"
    ;;
*) exit 2 ;;
esac

