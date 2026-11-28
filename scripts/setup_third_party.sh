#!/usr/bin/env bash
# Clones upstream diffusion_policy & robomimic v0.4.0, applies MuJoCo 3.1 + Gym 0.23 compat patches,
# and installs them in editable mode. Run once after cloning this repository.
set -e

HSDP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HSDP_ROOT"

if [ ! -d "diffusion_policy/.git" ]; then
    git clone --depth 1 https://github.com/real-stanford/diffusion_policy.git
fi
if git -C diffusion_policy apply --check "$HSDP_ROOT/patches/diffusion_policy_mujoco3_compat.patch" 2>/dev/null; then
    git -C diffusion_policy apply "$HSDP_ROOT/patches/diffusion_policy_mujoco3_compat.patch"
    echo "[OK] Applied diffusion_policy_mujoco3_compat.patch"
else
    echo "[SKIP] Patch already applied to diffusion_policy"
fi

if [ ! -d "robomimic/.git" ]; then
    git clone --depth 1 --branch v0.4.0 https://github.com/ARISE-Initiative/robomimic.git
fi

mkdir -p "$HSDP_ROOT/data"
ln -sfn "$HSDP_ROOT/data" "$HSDP_ROOT/diffusion_policy/data"

pip install --no-deps -e "$HSDP_ROOT/robomimic"
pip install --no-deps -e "$HSDP_ROOT/diffusion_policy"
echo "[DONE] Third-party repositories ready!"
