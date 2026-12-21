#!/usr/bin/env bash
# Run inside a Python 3.10 environment with PyTorch and requirements installed.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"

checkout() {
    local repo="$1" dest="$2" revision="$3" patch_file="${4:-}"
    if [[ ! -e "$dest" ]]; then
        git init -q "$dest"
        git -C "$dest" remote add origin "https://github.com/$repo.git"
        git -C "$dest" fetch --depth=1 origin "$revision"
        git -C "$dest" checkout --detach FETCH_HEAD
    fi
    if [[ ! -d "$dest/.git" || "$(git -C "$dest" rev-parse HEAD)" != "$revision" ]]; then
        echo "Expected $dest at $revision. Preserve existing work and use a clean checkout." >&2
        exit 1
    fi
    if [[ -n "$patch_file" ]]; then
        local patch="$root/patches/$patch_file"
        if git -C "$dest" apply --check --whitespace=nowarn "$patch" 2>/dev/null; then
            git -C "$dest" apply --whitespace=nowarn "$patch"
        elif ! git -C "$dest" apply --reverse --check --whitespace=nowarn "$patch"; then
            echo "Incompatible source for $patch_file" >&2
            exit 1
        fi
    fi
}
mkdir -p third_party data/libero logs results/c1_suite
checkout real-stanford/diffusion_policy diffusion_policy 5ba07ac6661db573af695b419a7947ecb704690f diffusion_policy_mujoco3_compat.patch
checkout ARISE-Initiative/robomimic robomimic 7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9
checkout Lifelong-Robot-Learning/LIBERO third_party/LIBERO 8f1084e3132a39270c3a13ebe37270a43ece2a01 libero_torch26_compat.patch
python -m pip install --no-deps --no-build-isolation -e ./robomimic -e ./diffusion_policy -e ./third_party/LIBERO
