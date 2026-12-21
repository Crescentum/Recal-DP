"""Paired execution with a common simulator snapshot and continuation RNG."""
from collections import deque
import hashlib
from typing import Dict, Optional

import numpy as np
import torch

from recovery.collect import KS, branch, step
from recovery.proposals import DIVERSE_SPECS, sample_dp12_and_diverse12
from recovery.transitions import record_event
from scripts.settled_replay import ForkState


def execute_shared_fork(
    env,
    policy,
    model,
    hist,
    states,
    q: deque,
    last_cmd: Optional[np.ndarray],
    remaining: int,
    encoder,
    device: torch.device,
    seed: int,
    row: dict,
) -> dict:
    """Execute shared-ForkState DP-12, Diverse-12 (reusing dp_0 & dp_1), and Continued FIFO."""
    visual = encoder is not None
    snap = ForkState(env)
    row["state_sha256"] = hashlib.sha256(snap.read_state()).hexdigest()
    row["queue"] = len(q)

    act_std = model.act_std.cpu().numpy()
    dp12, div12, before_rng, tail_rng = sample_dp12_and_diverse12(
        policy, hist, q, last_cmd, act_std, seed, device
    )

    dp12_arr = np.stack(dp12, axis=0)   # (12, 8, 7)
    div12_arr = np.stack(div12, axis=0)  # (12, 8, 7)
    assert np.array_equal(dp12_arr[:2], div12_arr[:2]), "dp_0/dp_1 sharing invariant violated"

    v0, p0 = states[0]
    v, p = states[1]
    origin = np.concatenate((v, p)).astype(np.float32)
    data: Dict[str, np.ndarray] = {
        "context": np.concatenate((v0, p0, v, p)).astype(np.float32),
        "dp12_actions": dp12_arr,
        "div12_actions": div12_arr,
        "pending": np.zeros((8, 7), dtype=np.float32),
    }
    if q:
        data["pending"][: len(q)] = np.stack(list(q), axis=0)

    state_dim = origin.shape[0]
    for k in KS:
        sc = torch.cat(
            [getattr(model, f"d_exo_std_{k}"), getattr(model, f"d_prop_std_{k}")]
        ).cpu().numpy()
        data[f"scale{k}"] = sc
        data[f"dp12_target{k}"] = np.full((12, state_dim), np.nan, dtype=np.float32)
        data[f"div12_target{k}"] = np.full((12, state_dim), np.nan, dtype=np.float32)

    # Exact 1-step physics replay verification before trusting any counterfactual branches
    probe = dp12[0][0]
    step(env, probe, visual)
    expected = snap.read_state()
    snap.restore()
    step(env, probe, visual)
    if expected != snap.read_state():
        raise RuntimeError(f"Physics replay mismatch at seed={seed}")
    row["verified"] = True

    # 1. Execute all 12 standard DP draws (DP-12)
    row["dp12_candidates"] = []
    for i, chunk in enumerate(dp12):
        snap.restore()
        res, realized = branch(env, policy, hist, chunk, tail_rng, remaining, encoder, device, capture=True)
        if visual and i == 0 and not q:
            record_event(env, res)
        res["name"] = f"dp_{i}"
        row["dp12_candidates"].append(res)
        for k, x in realized.items():
            data[f"dp12_target{k}"][i] = (x - origin) / data[f"scale{k}"]

    # 2. Assemble Diverse-12: reuse exact dp_0 & dp_1 outcomes/targets, execute 10 remaining diverse branches
    row["div12_candidates"] = []
    for i in range(2):
        shared_res = dict(row["dp12_candidates"][i])
        shared_res["name"] = DIVERSE_SPECS[i][0]
        shared_res["family"] = DIVERSE_SPECS[i][1]
        shared_res["shared_with"] = f"dp12_{i}"
        row["div12_candidates"].append(shared_res)
        for k in KS:
            data[f"div12_target{k}"][i] = data[f"dp12_target{k}"][i].copy()

    for i in range(2, len(div12)):
        snap.restore()
        res, realized = branch(env, policy, hist, div12[i], tail_rng, remaining, encoder, device, capture=True)
        res["name"] = DIVERSE_SPECS[i][0]
        res["family"] = DIVERSE_SPECS[i][1]
        res["shared_with"] = None
        row["div12_candidates"].append(res)
        for k, x in realized.items():
            data[f"div12_target{k}"][i] = (x - origin) / data[f"scale{k}"]

    # 3. Independent real FIFO continuation (never feeds future replanned actions back into scoring!)
    if q:
        snap.restore()
        cont, _ = branch(env, policy, hist, list(q), before_rng, remaining, encoder, device, capture=False)
        if visual:
            record_event(env, cont)
        row["continued"] = cont
    else:
        row["continued"] = {k: v for k, v in row["dp12_candidates"][0].items() if k != "name"}
        row["continued"]["shared_with"] = "dp12_0"

    row["dp12_oracle"] = any(c["success"] for c in row["dp12_candidates"])
    row["div12_oracle"] = any(c["success"] for c in row["div12_candidates"])
    return data
