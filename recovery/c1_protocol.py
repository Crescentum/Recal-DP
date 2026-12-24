"""Collection invariants shared by C1 simulation and offline validation."""

import hashlib
import json
from pathlib import Path

import numpy as np

from recovery.proposals import DIVERSE_SPECS

NAMES = [name for name, _ in DIVERSE_SPECS]
CONTROLS = ["forward_open", "forward_keep", "pause_keep", "reverse_keep"]
NEW = {"libero5", "libero9"}
DEV = {"libero2", "libero3", "libero4", "libero8", "tool_hang"}
VERSION = "c1_fresh_v2"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def cohort(task):
    require(task in NEW | DEV, "Unsupported task")
    if task == "tool_hang":
        return list(range(600000, 600030))
    return list(range(25, 41 if task in {"libero4", "libero8"} else 50))


def obs_sha256(obs):
    h = hashlib.sha256()
    if isinstance(obs, dict):
        for key in sorted(obs):
            h.update(key.encode("utf-8"))
            h.update(np.ascontiguousarray(obs[key]).tobytes())
    else:
        h.update(np.ascontiguousarray(obs).tobytes())
    return h.hexdigest()


def command_metadata(last_cmd, fallback=None):
    """Use the commanded reference before any environment override."""
    ref = np.asarray(last_cmd if last_cmd is not None else fallback, dtype=np.float64)
    require(ref.shape == (7,) and np.isfinite(ref).all(), "Invalid reference command")
    return dict(
        last_cmd=None if last_cmd is None else ref.tolist(),
        reference_cmd=ref.tolist(),
        reference_source="last_cmd" if last_cmd is not None else "dp0",
        grip_distinct=float(ref[6]) > 0.0,
        translation_distinct=float(np.linalg.norm(ref[:3])) >= 0.05,
    )


def bit(x):
    require(type(x) in (int, bool) and x in (0, 1), "Nonbinary outcome")
    return int(x)


def decode(row, mechanism=True):
    fifo = bit(row["continued"]["success"])
    fork = row["intervention"] is not None
    if not fork:
        require(
            not any(row.get(k) for k in ("dp12_candidates", "div12_candidates", "controls")),
            "Unexpected branches without intervention",
        )
        return fifo, [fifo] * 12, [fifo] * 12, dict.fromkeys(CONTROLS, fifo)
    d, v = row["dp12_candidates"], row["div12_candidates"]
    require(
        row["verified"] is True
        and [x["name"] for x in d] == [f"dp_{i}" for i in range(12)]
        and [x["name"] for x in v] == NAMES,
        "Incomplete or misordered fork",
    )
    dp, div = [[bit(x["success"]) for x in pool] for pool in (d, v)]
    require(
        dp[:2] == div[:2] and all(v[i]["shared_with"] == f"dp12_{i}" for i in (0, 1)),
        "Mismatched shared DP draws",
    )
    if row["queue"] == 0:
        require(fifo == dp[0], "Empty FIFO must coincide with DP0")
    controls = {k: bit(row["controls"][k]["success"]) for k in CONTROLS} if mechanism else {}
    return fifo, dp, div, controls


def check_record(path, config, seed, mode):
    r = read(path)
    require(
        (r["task"], r["seed"], r["mode"], r["trigger_mode"], r["threshold"], r["perturbation"])
        == (
            config["task"],
            seed,
            mode,
            "falling_edge",
            config["frozen_threshold"],
            "none" if mode == "clean" else config["perturbation"],
        ),
        f"Metadata mismatch {path}",
    )
    require(r["config_sha"] == fingerprint(config) and r["reset"] and r["prefix"], f"Provenance {path}")
    if r["intervention"] is not None:
        info = command_metadata(r["last_cmd"], r["reference_cmd"])
        require(all(r[key] == value for key, value in info.items()), f"Invalid command metadata {path}")
        require(
            r["state_sha256"]
            and r["tail_rng_sha256"]
            and 0 <= r["queue"] <= 8
            and digest(path.with_suffix(".npz")) == r["npz_sha256"],
            f"Corrupt branch data {path}",
        )
    decode(r)
    return r


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()
