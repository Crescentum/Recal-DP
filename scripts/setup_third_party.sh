#!/usr/bin/env bash
# Clones upstream diffusion_policy, robomimic v0.4.0, and LIBERO, applies
# MuJoCo 3.1 / Gym 0.23 / PyTorch 2.6+ compatibility patches, and installs
# all three in editable mode. Run once after cloning this repository.
set -e

HSDP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HSDP_ROOT"

# 1. Diffusion Policy (+ MuJoCo 3.1 / Gym 0.23 patch)
if [ ! -d "diffusion_policy/.git" ]; then
    git clone --depth 1 https://github.com/real-stanford/diffusion_policy.git
fi
if git -C diffusion_policy apply --check "$HSDP_ROOT/patches/diffusion_policy_mujoco3_compat.patch" 2>/dev/null; then
    git -C diffusion_policy apply "$HSDP_ROOT/patches/diffusion_policy_mujoco3_compat.patch"
    echo "[OK] Applied diffusion_policy_mujoco3_compat.patch"
else
    echo "[SKIP] Patch already applied to diffusion_policy"
fi

# 2. Robomimic v0.4.0 (native DeepMind MuJoCo 3 support)
if [ ! -d "robomimic/.git" ]; then
    git clone --depth 1 --branch v0.4.0 https://github.com/ARISE-Initiative/robomimic.git
fi

# 3. LIBERO (+ PyTorch 2.6+ weights_only=False compat patch)
mkdir -p "$HSDP_ROOT/third_party"
if [ ! -d "third_party/LIBERO/libero" ]; then
    curl -fL --retry 5 --retry-delay 3 -C - \
        -o "$HSDP_ROOT/third_party/libero_master.tar.gz" \
        "https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/tar.gz/refs/heads/master"
    tar -xzf "$HSDP_ROOT/third_party/libero_master.tar.gz" -C "$HSDP_ROOT/third_party"
    mv "$HSDP_ROOT/third_party/LIBERO-master" "$HSDP_ROOT/third_party/LIBERO"
    rm -f "$HSDP_ROOT/third_party/libero_master.tar.gz"
fi
if patch -d "$HSDP_ROOT/third_party/LIBERO" -p1 --dry-run -s < "$HSDP_ROOT/patches/libero_torch26_compat.patch" 2>/dev/null; then
    patch -d "$HSDP_ROOT/third_party/LIBERO" -p1 < "$HSDP_ROOT/patches/libero_torch26_compat.patch"
    echo "[OK] Applied libero_torch26_compat.patch"
else
    echo "[SKIP] Patch already applied to LIBERO"
fi

mkdir -p "$HSDP_ROOT/data" "$HSDP_ROOT/data/libero"
ln -sfn "$HSDP_ROOT/data" "$HSDP_ROOT/diffusion_policy/data"

pip install --no-deps -e "$HSDP_ROOT/robomimic"
pip install --no-deps -e "$HSDP_ROOT/diffusion_policy"
pip install --no-deps --no-build-isolation -e "$HSDP_ROOT/third_party/LIBERO"
echo "[DONE] Third-party repositories (diffusion_policy, robomimic, LIBERO) ready!"
