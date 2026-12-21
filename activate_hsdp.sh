#!/usr/bin/env bash
# Usage: source activate_hsdp.sh

export HSDP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HSDP_ROOT/env/hsdp/bin:/opt/slurm/26.05.4/bin:$PATH"
export PYTHONPATH="$HSDP_ROOT/diffusion_policy:$HSDP_ROOT/robomimic:$HSDP_ROOT:$PYTHONPATH"
export PYTHONPATH="$HSDP_ROOT:$HSDP_ROOT/third_party/LIBERO:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1

# Clean LD_LIBRARY_PATH and expose torch/lib + env/lib so oneMKL dynamic dispatcher finds libtorch_cpu.so
TORCH_LIB="$HSDP_ROOT/env/hsdp/lib/python3.10/site-packages/torch/lib"
ENV_LIB="$HSDP_ROOT/env/hsdp/lib"
CLEAN_LD=""
if [ -n "$LD_LIBRARY_PATH" ]; then
    CLEAN_LD=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -vE 'anaconda|intel|mkl' | paste -sd: -)
fi
export LD_LIBRARY_PATH="$TORCH_LIB:$ENV_LIB${CLEAN_LD:+:$CLEAN_LD}"

# Keep ALL caches, logs, and artifacts strictly inside $HSDP_ROOT
export TORCH_HOME="$HSDP_ROOT/.runtime_cache/torch"
export HF_HOME="$HSDP_ROOT/.runtime_cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export WANDB_DIR="$HSDP_ROOT/logs"
export WANDB_CACHE_DIR="$HSDP_ROOT/.runtime_cache/wandb"
export XDG_CACHE_HOME="$HSDP_ROOT/.runtime_cache/xdg"
export HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# Headless rendering via OSMesa (works reliably across login nodes and restricted SLURM GPU nodes)
export MUJOCO_GL="osmesa"
export PYOPENGL_PLATFORM="osmesa"
if [ -f "/opt/apps/lmod/lmod/init/bash" ]; then
    export MODULEPATH="/etc/modulefiles/sist:/public/software/sist-rocky9/modulefiles:$MODULEPATH"
    source /opt/apps/lmod/lmod/init/bash
    module load osmesa/25.0.7 2>/dev/null || true
    export LD_LIBRARY_PATH="$TORCH_LIB:$ENV_LIB:$LD_LIBRARY_PATH"
fi

echo "[HS-DP] Environment activated: $(which python) | HSDP_ROOT=$HSDP_ROOT | MUJOCO_GL=$MUJOCO_GL"

# Self-contained LIBERO config (avoids writing to ~/.libero or interactive prompt)
export LIBERO_CONFIG_PATH="$HSDP_ROOT/.runtime_cache/libero"
mkdir -p "$LIBERO_CONFIG_PATH"
if [ ! -f "$LIBERO_CONFIG_PATH/config.yaml" ] && [ -d "$HSDP_ROOT/third_party/LIBERO/libero/libero" ]; then
cat << EOF_LCFG > "$LIBERO_CONFIG_PATH/config.yaml"
benchmark_root: $HSDP_ROOT/third_party/LIBERO/libero/libero
bddl_files: $HSDP_ROOT/third_party/LIBERO/libero/libero/bddl_files
init_states: $HSDP_ROOT/third_party/LIBERO/libero/libero/init_files
datasets: $HSDP_ROOT/data/libero
assets: $HSDP_ROOT/third_party/LIBERO/libero/libero/assets
EOF_LCFG
fi
