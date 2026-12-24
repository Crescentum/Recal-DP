#!/usr/bin/env bash
# P1 Guarded Operator Script for LIBERO-5 & LIBERO-9 (C1 + C2).
# Enforces stage prerequisites & audit-before-collect without touching frozen C1/C2 scripts.
# Never unconditionally submits downstream GPU stages.
#
# Usage (from the repository root):
#   bash scripts/run_p1_workflow.sh check_ready [independent01] [c2_ind01]
#   bash scripts/run_p1_workflow.sh submit_calibrate <libero5|libero9> [independent01] [c2_ind01]
#   bash scripts/run_p1_workflow.sh verify <models|history|calibration|c1_collect|c2_collect|c2_train> <libero5|libero9> [independent01] [c2_ind01]
#   bash scripts/run_p1_workflow.sh write_history <libero5|libero9> <true|false> "<review_note>" [independent01] [c2_ind01]
#   bash scripts/run_p1_workflow.sh submit_c1_collect <libero5|libero9> [independent01] [c2_ind01]
#   bash scripts/run_p1_workflow.sh submit_c2_collect <libero5|libero9> [independent01] [c2_ind01]
#   bash scripts/run_p1_workflow.sh submit_c2_train   <libero5|libero9> [independent01] [c2_ind01]
#   bash scripts/run_p1_workflow.sh submit_reports    [independent01] [c2_ind01]
#   bash scripts/run_p1_workflow.sh summarize         [independent01] [c2_ind01] [key=jobid ...]

set -eo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
source scripts/activate_env.sh
set -u

export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8

action="${1:?check_ready|submit_calibrate|verify|write_history|submit_c1_collect|submit_c2_collect|submit_c2_train|submit_reports|summarize}"
shift

check_task() {
  [[ "${1:-}" =~ ^libero[59]$ ]] || {
    echo "Expected libero5 or libero9, got: ${1:-}" >&2; exit 2
  }
}

check_tags() {
  [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ && "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || exit 2
}
# Prevent duplicate manual submissions while a chain for the same stage is queued.
submit_one() {
  local label="$1" queue
  shift
  queue=$(squeue -u "$USER" -h -o '%j')
  if grep -Fxq "$label" <<<"$queue"; then
    echo "Already queued: $label" >&2; exit 2
  fi
  local opts=()
  if [[ -n "${RECAL_GRES:-}" ]]; then opts+=("--gres=$RECAL_GRES"); fi
  if [[ -n "${RECAL_PARTITION:-}" ]]; then opts+=("--partition=$RECAL_PARTITION"); fi
  sbatch "${opts[@]}" --job-name="$label" "$@"
}
if [[ "$action" == submit_* ]]; then
  exec 8>results/c1_suite/.p1_submit.lock
  flock -n 8
fi
case "$action" in
  check_ready)
    c1_tag="${1:-independent01}"
    c2_tag="${2:-c2_ind01}"
    python -m recovery.p1_workflow check_ready --c1_tag "$c1_tag" --c2_tag "$c2_tag"
    ;;

  verify)
    stage="${1:?models|history|calibration|c1_collect|c2_collect|c2_train}"
    task="${2:?libero5|libero9}"
    c1_tag="${3:-independent01}"
    c2_tag="${4:-c2_ind01}"
    check_task "$task"
    check_tags "$c1_tag" "$c2_tag"
    python -m recovery.p1_workflow verify_stage "$stage" "$task" --c1_tag "$c1_tag" --c2_tag "$c2_tag"
    ;;

  write_history)
    task="${1:?libero5|libero9}"
    exposed="${2:?true|false}"
    note="${3:?review note}"
    c1_tag="${4:-independent01}"
    c2_tag="${5:-c2_ind01}"
    check_task "$task"
    check_tags "$c1_tag" "$c2_tag"
    python -m recovery.p1_workflow write_history "$task" \
      --c1_tag "$c1_tag" --c2_tag "$c2_tag" \
      --test_exposed "$exposed" --review_note "$note"
    ;;

  submit_calibrate)
    task="${1:?libero5|libero9}"
    c1_tag="${2:-independent01}"
    c2_tag="${3:-c2_ind01}"
    check_task "$task"
    check_tags "$c1_tag" "$c2_tag"
    python -m recovery.p1_workflow verify_stage models "$task" --c1_tag "$c1_tag" --c2_tag "$c2_tag"
    test ! -e "results/c1_suite/$c1_tag/models/$task/calibration.json" || {
      echo "Already calibrated" >&2; exit 2
    }
    bash scripts/run_c1_suite.sh audit "$c1_tag" "$task"
    submit_one "p1_cal_${task}" scripts/run_c1_suite.sh calibrate "$c1_tag" "$task"
    ;;

  submit_c1_collect)
    task="${1:?libero5|libero9}"
    c1_tag="${2:-independent01}"
    c2_tag="${3:-c2_ind01}"
    check_task "$task"
    check_tags "$c1_tag" "$c2_tag"
    python -m recovery.p1_workflow verify_stage calibration "$task" --c1_tag "$c1_tag" --c2_tag "$c2_tag" >/dev/null
    python -m recovery.p1_workflow verify_stage history "$task" --c1_tag "$c1_tag" --c2_tag "$c2_tag"
    submit_one "p1_c1_${task}" scripts/run_c1_suite.sh collect "$c1_tag" "$task"
    ;;

  submit_c2_collect)
    task="${1:?libero5|libero9}"
    c1_tag="${2:-independent01}"
    c2_tag="${3:-c2_ind01}"
    check_task "$task"
    check_tags "$c1_tag" "$c2_tag"
    python -m recovery.p1_workflow verify_stage calibration "$task" --c1_tag "$c1_tag" --c2_tag "$c2_tag" >/dev/null
    submit_one "p1_c2c_${task}" scripts/run_c2_suite.sh p1_collect "$c2_tag" "$task" "$c1_tag"
    ;;

  submit_c2_train)
    task="${1:?libero5|libero9}"
    c1_tag="${2:-independent01}"
    c2_tag="${3:-c2_ind01}"
    check_task "$task"
    check_tags "$c1_tag" "$c2_tag"
    python -m recovery.p1_workflow verify_stage c2_collect "$task" --c1_tag "$c1_tag" --c2_tag "$c2_tag" >/dev/null
    submit_one "p1_c2t_${task}" scripts/run_c2_suite.sh p1_train "$c2_tag" "$task" "$c1_tag"
    ;;

  submit_reports)
    c1_tag="${1:-independent01}"
    c2_tag="${2:-c2_ind01}"
    check_tags "$c1_tag" "$c2_tag"
    for task in libero5 libero9; do
      python -m recovery.p1_workflow verify_stage c1_collect "$task" --c1_tag "$c1_tag" --c2_tag "$c2_tag" >/dev/null
      python -m recovery.p1_workflow verify_stage c2_train "$task" --c1_tag "$c1_tag" --c2_tag "$c2_tag" >/dev/null
      python -m recovery.p1_workflow verify_stage history "$task" --c1_tag "$c1_tag" --c2_tag "$c2_tag" >/dev/null
    done
    submit_one "p1_c1_rep" scripts/run_c1_suite.sh report "$c1_tag" libero5_slip libero9_slip
    submit_one "p1_c2_eval" scripts/run_c2_suite.sh p1_eval "$c2_tag" "$c1_tag"
    ;;

  summarize)
    c1_tag="${1:-independent01}"
    c2_tag="${2:-c2_ind01}"
    if (($# > 0)); then shift; fi
    if (($# > 0)); then shift; fi
    check_tags "$c1_tag" "$c2_tag"
    python -m recovery.p1_workflow summarize_p1 --c1_tag "$c1_tag" --c2_tag "$c2_tag" --job_ids "$@"
    ;;

  *)
    echo "Unknown action: $action" >&2
    exit 2
    ;;
esac
