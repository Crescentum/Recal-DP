#!/usr/bin/env bash
#SBATCH --job-name=c2_suite
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:NVIDIAGeForceRTX2080Ti:1
#SBATCH --exclude=sist_gpu60,ai_gpu19,ai_gpu20,ai_gpu24,ai_gpu25
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Usage (run from Final2 root; never auto-submits downstream jobs):
#   P0-A (offline check on dev01 using existing stage2b_matched_1123329):
#     sbatch scripts/run_c2_suite.sh p0a c2_dev01
#   P0-B (multi-seed 42,123,456 paired training on L2, L3; reuses verified seed-42 pair):
#     sbatch --job-name=c2_p0b_l2 scripts/run_c2_suite.sh p0b_train c2_dev01 libero2
#     sbatch --job-name=c2_p0b_l3 scripts/run_c2_suite.sh p0b_train c2_dev01 libero3
#     sbatch --job-name=c2_p0b_ev scripts/run_c2_suite.sh p0b_eval  c2_dev01
#   P0-C (after A/B align: collect BOTH conditions with indexed branches and verified onset):
#     sbatch --job-name=c2_p0c_cl2 scripts/run_c2_suite.sh p0c_collect c2_dev01 libero2
#     sbatch --job-name=c2_p0c_cl3 scripts/run_c2_suite.sh p0c_collect c2_dev01 libero3
#     sbatch --job-name=c2_p0c_tl2 scripts/run_c2_suite.sh p0c_train   c2_dev01 libero2
#     sbatch --job-name=c2_p0c_tl3 scripts/run_c2_suite.sh p0c_train   c2_dev01 libero3
#     sbatch --job-name=c2_p0c_ev  scripts/run_c2_suite.sh p0c_eval    c2_dev01
#   P1 (independent LIBERO-5/9 after C1 models + calibration + collect complete in <c1_tag>):
#     sbatch --job-name=c2_p1_cl5 scripts/run_c2_suite.sh p1_collect c2_ind01 libero5 independent01
#     sbatch --job-name=c2_p1_cl9 scripts/run_c2_suite.sh p1_collect c2_ind01 libero9 independent01
#     sbatch --job-name=c2_p1_tl5 scripts/run_c2_suite.sh p1_train   c2_ind01 libero5 independent01
#     sbatch --job-name=c2_p1_tl9 scripts/run_c2_suite.sh p1_train   c2_ind01 libero9 independent01
# Before p1_eval, an optional reviewed record per task can be placed under
# results/c2_suite/<tag>/p1_history/libero{5,9}.json with keys task, calibration_sha
# (SHA256 of that calibration.json), test_exposed (boolean), evidence (review notes).
# Missing history -> unverified. Prior exposure of IDs 25..49 -> replication.
#     sbatch --job-name=c2_p1_ev  scripts/run_c2_suite.sh p1_eval    c2_ind01 independent01

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs
source scripts/activate_env.sh
set -u

export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=2
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

action="${1:?p0a|p0b_train|p0b_eval|p0c_collect|p0c_train|p0c_eval|p1_collect|p1_train|p1_eval}"
tag="${2:?unique c2 cohort tag}"
[[ "$tag" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo "Invalid tag: $tag" >&2; exit 2; }
base="$PWD/results/c2_suite/$tag"
shift 2
case "$action" in
  p0a|p0b_eval|p0c_eval) [[ $# == 0 ]] || exit 2 ;;
  p0b_train|p0c_collect|p0c_train) [[ $# == 1 ]] || exit 2 ;;
  p1_collect|p1_train) [[ $# == 2 && "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || exit 2 ;;
  p1_eval) [[ $# == 1 && "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || exit 2 ;;
  *) echo "Unknown action: $action" >&2; exit 2 ;;
esac
mkdir -p "$base"

case "$action" in
  p0a)
    python -m recovery.c2_eval p0a \
      --tasks libero2 libero3 \
      --c1_runs_root "$PWD/results/c1_suite/dev01/runs" \
      --matched_root "$PWD/checkpoints/stage2b_matched_1123329" \
      --out_dir "$base/p0a"
    ;;

  p0b_train)
    task="${1:?libero2|libero3}"
    [[ "$task" =~ ^libero[23]$ ]] || { echo "P0-B supports libero2/libero3" >&2; exit 2; }
    python -m recovery.c2_train_collect train_matched "$task" \
      --post_slip_cache "$PWD/results/gate_tests/gate3_ood_wm_${task}/post_slip_rollouts_v2.npz" \
      --arms expert post_slip \
      --seeds 42 123 456 \
      --reuse_pair_dir "$PWD/checkpoints/stage2b_matched_1123329/${task}" \
      --out_root "$base/p0b_ckpts"
    ;;

  p0b_eval)
    python -m recovery.c2_eval multi_seed \
      --phase p0b \
      --tasks libero2 libero3 \
      --arms expert post_slip \
      --seeds 42 123 456 \
      --c1_runs_root "$PWD/results/c1_suite/dev01/runs" \
      --ckpt_root "$base/p0b_ckpts" \
      --out_dir "$base/p0b_eval"
    ;;

  p0c_collect)
    task="${1:?libero2|libero3}"
    [[ "$task" =~ ^libero[23]$ ]] || { echo "P0-C supports libero2/libero3" >&2; exit 2; }
    # The old Gate 3 cache has neither branch IDs nor a verified fresh-scene onset.
    python -m recovery.c2_train_collect collect_post_slip "$task" \
      --out "$base/p0c_cache/${task}/post_slip_rollouts.npz"
    python -m recovery.c2_train_collect collect_normal_explore "$task" \
      --post_slip_cache "$base/p0c_cache/${task}/post_slip_rollouts.npz" \
      --out "$base/p0c_cache/${task}/normal_explore_rollouts.npz"
    ;;

  p0c_train)
    task="${1:?libero2|libero3}"
    [[ "$task" =~ ^libero[23]$ ]] || { echo "P0-C supports libero2/libero3" >&2; exit 2; }
    python -m recovery.c2_train_collect train_matched "$task" \
      --post_slip_cache "$base/p0c_cache/${task}/post_slip_rollouts.npz" \
      --normal_explore_cache "$base/p0c_cache/${task}/normal_explore_rollouts.npz" \
      --arms expert post_slip normal_explore \
      --seeds 42 123 456 \
      --out_root "$base/p0c_ckpts"
    ;;

  p0c_eval)
    python -m recovery.c2_eval multi_seed \
      --phase p0c \
      --tasks libero2 libero3 \
      --arms expert post_slip normal_explore \
      --seeds 42 123 456 \
      --c1_runs_root "$PWD/results/c1_suite/dev01/runs" \
      --ckpt_root "$base/p0c_ckpts" \
      --out_dir "$base/p0c_eval"
    ;;

  p1_collect)
    task="${1:?libero5|libero9}"
    c1_tag="${2:?c1 independent tag e.g. independent01}"
    [[ "$task" =~ ^libero[59]$ ]] || { echo "P1 supports libero5/libero9" >&2; exit 2; }
    python -m recovery.c2_train_collect collect_post_slip "$task" \
      --model_root "$PWD/results/c1_suite/${c1_tag}/models/${task}" \
      --start 0 --stop 25 --target_slips 20 --n_branches 4 --post_steps 32 \
      --out "$base/p1_cache/${task}/post_slip_rollouts.npz"
    ;;

  p1_train)
    task="${1:?libero5|libero9}"
    c1_tag="${2:?c1 independent tag e.g. independent01}"
    [[ "$task" =~ ^libero[59]$ ]] || { echo "P1 supports libero5/libero9" >&2; exit 2; }
    python -m recovery.c2_train_collect train_matched "$task" \
      --model_root "$PWD/results/c1_suite/${c1_tag}/models/${task}" \
      --post_slip_cache "$base/p1_cache/${task}/post_slip_rollouts.npz" \
      --arms expert post_slip \
      --seeds 42 123 456 \
      --out_root "$base/p1_ckpts"
    ;;

  p1_eval)
    c1_tag="${1:?c1 independent tag e.g. independent01}"
    python -m recovery.c2_eval multi_seed \
      --phase p1 \
      --tasks libero5 libero9 \
      --arms expert post_slip \
      --seeds 42 123 456 \
      --c1_runs_root "$PWD/results/c1_suite/${c1_tag}/runs" \
      --c1_models_root "$PWD/results/c1_suite/${c1_tag}/models" \
      --ckpt_root "$base/p1_ckpts" \
      --out_dir "$base/p1_eval"
    ;;

  *)
    echo "Unknown action: $action" >&2
    exit 2
    ;;
esac
