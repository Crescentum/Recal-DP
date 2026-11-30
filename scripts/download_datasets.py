#!/usr/bin/env python3
"""
High-speed resumable mirror downloader for Diffusion Policy Robomimic datasets (Square & Can, PH & MH).
Uses curl -C - for automatic byte-level resume on hf-mirror.com.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HSDP_ROOT = os.environ.get("HSDP_ROOT", str(Path(__file__).resolve().parents[1]))
DATA_ROOT = os.path.join(HSDP_ROOT, "data", "robomimic", "datasets")
HF_LOWDIM_BASE = "https://hf-mirror.com/datasets/chenhaojun/dp-data-robomimic/resolve/main/datasets"

DATASETS = [
    ("square", "ph"),
    ("square", "mh"),
    ("can", "ph"),
    ("can", "mh"),
]


def download_file(url: str, dst: str):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 10 * 1024 * 1024:
        print(f"[SKIP] Already exists: {dst} ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)
        return
    tmp = dst + ".part"
    print(f"[DOWNLOAD] {url} -> {dst}", flush=True)
    cmd = [
        "curl", "-sSL", "-C", "-",
        "--retry", "15", "--retry-delay", "2", "--retry-all-errors",
        "--connect-timeout", "20", "--speed-time", "30", "--speed-limit", "1024",
        "-o", tmp, url
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp, dst)
    print(f"[DONE] {dst} ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)


def render_image_hdf5(task: str, dtype: str):
    low_dim_path = os.path.join(DATA_ROOT, task, dtype, "low_dim.hdf5")
    img_path = os.path.join(DATA_ROOT, task, dtype, "image.hdf5")
    if os.path.exists(img_path) and os.path.getsize(img_path) > 10 * 1024 * 1024:
        print(f"[SKIP] Image dataset already exists: {img_path}", flush=True)
        return
    cmd = [
        sys.executable, "-m", "robomimic.scripts.dataset_states_to_obs",
        "--dataset", low_dim_path,
        "--output_name", "image.hdf5",
        "--done_mode", "2",
        "--camera_names", "agentview", "robot0_eye_in_hand",
        "--camera_height", "84",
        "--camera_width", "84",
        "--exclude-next-obs",
    ]
    print("[RENDER]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["square", "can", "tool_hang"])
    parser.add_argument("--dtypes", nargs="+", default=["ph", "mh"])
    parser.add_argument("--render-image", action="store_true",
                        help="Render 84x84 image.hdf5 from states on a GPU node")
    args = parser.parse_args()

    for task, dtype in DATASETS:
        if task not in args.tasks or dtype not in args.dtypes:
            continue
        url = f"{HF_LOWDIM_BASE}/{task}/{dtype}/low_dim.hdf5"
        dst = os.path.join(DATA_ROOT, task, dtype, "low_dim.hdf5")
        download_file(url, dst)
        if args.render_image:
            render_image_hdf5(task, dtype)


if __name__ == "__main__":
    main()
