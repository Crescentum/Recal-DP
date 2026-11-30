#!/usr/bin/env python3
"""Resumable downloader for LIBERO benchmark HDF5 datasets via HuggingFace mirror.

Usage:
    python scripts/download_libero.py --suite libero_10
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "libero"
DEFAULT_MIRROR = "https://hf-mirror.com"
REPO_ID = "yifengzhu-hf/LIBERO-datasets"


def list_suite_files(mirror: str, suite: str) -> List[Dict]:
    api_url = f"{mirror.rstrip('/')}/api/datasets/{REPO_ID}/tree/main/{suite}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "HS-DP-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    return [it for it in items if it.get("type") == "file" and it["path"].endswith(".hdf5")]


def download_one(mirror: str, item: Dict, out_root: Path) -> Tuple[str, int, str]:
    rel_path = item["path"]
    expected_size = int(item.get("size", 0))
    dst = out_root / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")

    if dst.exists() and (expected_size == 0 or dst.stat().st_size == expected_size):
        return (rel_path, dst.stat().st_size, "SKIP (already complete)")

    url = f"{mirror.rstrip('/')}/datasets/{REPO_ID}/resolve/main/{rel_path}"
    cmd = [
        "curl",
        "-fL",
        "--silent",
        "--show-error",
        "--retry",
        "8",
        "--retry-delay",
        "3",
        "-C",
        "-",
        "-o",
        str(part),
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed downloading {rel_path}: {res.stderr.strip()}")

    actual_size = part.stat().st_size
    if expected_size > 0 and actual_size != expected_size:
        raise RuntimeError(
            f"Size mismatch for {rel_path}: got {actual_size}, expected {expected_size}"
        )
    part.rename(dst)
    return (rel_path, actual_size, "DOWNLOADED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download LIBERO HDF5 datasets.")
    parser.add_argument(
        "--suite",
        type=str,
        default="libero_10",
        choices=["libero_10", "libero_spatial", "libero_object", "libero_goal", "libero_90"],
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mirror", type=str, default=DEFAULT_MIRROR)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    items = list_suite_files(args.mirror, args.suite)
    total_gb = sum(int(it.get("size", 0)) for it in items) / (1024**3)
    print(f"[LIBERO] Suite '{args.suite}': {len(items)} HDF5 files ({total_gb:.2f} GB) -> {args.out_dir / args.suite}")

    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(download_one, args.mirror, it, args.out_dir): it["path"] for it in items}
        for fut in concurrent.futures.as_completed(futs):
            path, size, status = fut.result()
            completed += 1
            print(f"[{completed}/{len(items)}] {status:23s} | {size/1024/1024:7.1f} MB | {path}", flush=True)

    print(f"[LIBERO] All {len(items)} files for '{args.suite}' verified complete.")


if __name__ == "__main__":
    main()
