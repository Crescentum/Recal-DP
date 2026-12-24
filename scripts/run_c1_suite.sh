#!/usr/bin/env bash
#SBATCH --job-name=c1_suite
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
source scripts/activate_env.sh
set -u
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=2
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
action="${1:?audit|train|calibrate|collect|report}"
tag="${2:?unique cohort tag}"
[[ "$tag" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || exit 2
base="$PWD/results/c1_suite/$tag"
shift 2
case "$action" in
  report)
    [[ $# -gt 0 ]] || exit 2
    dirs=()
    for name in "$@"; do
      [[ "$name" =~ ^(libero[234589]|tool_hang)_(slip|eef_impulse)$ ]] || exit 2
      dirs+=("$base/runs/$name")
    done
    python -m recovery.c1_metrics "${dirs[@]}" --out "$base/summary_$(
      IFS=-
      echo "$*"
    ).json"
    ;;
  audit | calibrate | collect)
    task="${1:?task}"
    shift
    python -m recovery.c1_experiments "$action" "$task" "$base" "$@"
    ;;
  train)
    [[ $# -ge 1 && $# -le 2 && "$1" =~ ^libero[234589]$ ]] || exit 2
    stage="${2:-all}"
    [[ "$stage" =~ ^(all|dp|encoder|wm)$ ]] || {
      echo "Expected all, dp, encoder or wm" >&2; exit 2
    }
    id="${1#libero}"
    if [[ "$1" =~ ^libero[59]$ ]]; then
      ck="$base/models/$1/checkpoints"
      lock="$ck/.lock"
    else
      # Development thresholds and C2 source controls use the common development model root.
      ck="$PWD/checkpoints"
      lock="$ck/.$1.lock"
    fi
    mkdir -p "$ck"
    exec 9>"$lock"
    flock -n 9
    [[ ! -e "$base/models/$1/calibration.json" ]] || {
      echo "Frozen run"; exit 2
    }
    dp="$ck/baseline1_dp_libero_10_task${id}_visual"
    enc="$ck/visual_stage_dp_libero_10_task${id}"
    wm="$ck/world_model_libero_10_task${id}_stage_dp_seed42"
    # A completion marker is created only after a successful training process.
    if [[ "$stage" == all || "$stage" == dp ]]; then
      if [[ -f "$dp/.done" ]]; then
        test -s "$dp/best.pt" || {
          echo "Missing completed dp checkpoint" >&2; exit 2
        }
      else
        python -m recal_dp.train_libero_baseline_dp --task_id "$id" --suite libero_10 --modality visual \
          --num_epochs 300 --batch_size 64 --num_workers 4 --eval_every 50 --seed 42 \
          --eval_episodes 20 --final_eval_episodes 25 --output_dir "$dp"
        test -s "$dp/best.pt"
        touch "$dp/.done"
      fi
    fi
    if [[ "$stage" == all || "$stage" == encoder ]]; then
      if [[ -f "$enc/.done" ]]; then
        test -s "$enc/latest.pt" || {
          echo "Missing completed enc checkpoint" >&2; exit 2
        }
      else
        [[ ! -e "$wm/.done" ]] || {
          echo "Existing WM depends on the encoder. Use a new tag." >&2; exit 2
        }
        python -m recal_dp.train_visual_stage_dp --benchmark libero --libero_suite libero_10 \
          --libero_task_id "$id" --seed 42 --num_epochs 300 --batch_size 64 --num_workers 4 \
          --stage_drop_prob 0.1 --guidance_scale 1.25 --output_dir "$enc"
        test -s "$enc/latest.pt"
        touch "$enc/.done"
      fi
    fi
    if [[ "$stage" == all || "$stage" == wm ]]; then
      [[ -f "$enc/.done" && -s "$enc/latest.pt" ]] || {
        echo "Train encoder before wm" >&2; exit 2
      }
      if [[ -f "$wm/.done" ]]; then
        test -s "$wm/best.pt" || {
          echo "Missing completed wm checkpoint" >&2; exit 2
        }
      else
        python -m recal_dp.train_world_model --benchmark libero --suite libero_10 --task_id "$id" \
          --encoder_source stage_dp --visual_ckpt "$enc/latest.pt" --epochs 120 --seed 42 --output_dir "$wm"
        test -s "$wm/best.pt"
        touch "$wm/.done"
      fi
    fi
    ;;
  *)
    echo "Unknown action $action" >&2; exit 2
    ;;
esac
