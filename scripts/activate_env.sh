#!/usr/bin/env bash
# Usage: source scripts/activate_env.sh

export RECAL_DP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HSDP_ROOT="$RECAL_DP_ROOT"

if [ -d "$RECAL_DP_ROOT/env/hsdp/bin" ]; then
    export PATH="$RECAL_DP_ROOT/env/hsdp/bin:$PATH"
fi

export PYTHONPATH="$RECAL_DP_ROOT:$RECAL_DP_ROOT/diffusion_policy:$RECAL_DP_ROOT/robomimic:$RECAL_DP_ROOT/third_party/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

# Expose torch/lib when using local env/hsdp
TORCH_LIB="$RECAL_DP_ROOT/env/hsdp/lib/python3.10/site-packages/torch/lib"
ENV_LIB="$RECAL_DP_ROOT/env/hsdp/lib"
if [ -d "$TORCH_LIB" ]; then
    CLEAN_LD=""
    if [ -n "${LD_LIBRARY_PATH:-}" ]; then
        CLEAN_LD=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -vE 'anaconda|intel|mkl' | paste -sd: -)
    fi
    export LD_LIBRARY_PATH="$TORCH_LIB:$ENV_LIB${CLEAN_LD:+:$CLEAN_LD}"
fi

# Keep caches and logs inside $RECAL_DP_ROOT
export TORCH_HOME="$RECAL_DP_ROOT/.runtime_cache/torch"
export HF_HOME="$RECAL_DP_ROOT/.runtime_cache/hf"
export WANDB_DIR="$RECAL_DP_ROOT/logs"
export WANDB_CACHE_DIR="$RECAL_DP_ROOT/.runtime_cache/wandb"
export XDG_CACHE_HOME="$RECAL_DP_ROOT/.runtime_cache/xdg"
export HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

# Headless deterministic rendering via OSMesa
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
if [ -f "/opt/apps/lmod/lmod/init/bash" ]; then
    export MODULEPATH="/etc/modulefiles/sist:/public/software/sist-rocky9/modulefiles:${MODULEPATH:-}"
    source /opt/apps/lmod/lmod/init/bash
    module load osmesa/25.0.7 2>/dev/null || true
    if [ -d "$TORCH_LIB" ]; then
        export LD_LIBRARY_PATH="$TORCH_LIB:$ENV_LIB:$LD_LIBRARY_PATH"
    fi
fi

# Self-contained LIBERO config (avoids writing to ~/.libero)
export LIBERO_CONFIG_PATH="$RECAL_DP_ROOT/.runtime_cache/libero"
mkdir -p "$LIBERO_CONFIG_PATH"
if [ ! -f "$LIBERO_CONFIG_PATH/config.yaml" ] && [ -d "$RECAL_DP_ROOT/third_party/LIBERO/libero/libero" ]; then
cat << EOF_LCFG > "$LIBERO_CONFIG_PATH/config.yaml"
benchmark_root: $RECAL_DP_ROOT/third_party/LIBERO/libero/libero
bddl_files: $RECAL_DP_ROOT/third_party/LIBERO/libero/libero/bddl_files
init_states: $RECAL_DP_ROOT/third_party/LIBERO/libero/libero/init_files
datasets: $RECAL_DP_ROOT/data/libero
assets: $RECAL_DP_ROOT/third_party/LIBERO/libero/libero/assets
EOF_LCFG
fi

echo "[Recal-DP] Environment activated: $(command -v python3 || command -v python) | ROOT=$RECAL_DP_ROOT | MUJOCO_GL=$MUJOCO_GL"
