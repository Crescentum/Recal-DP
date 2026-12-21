"""Strict replay audit; verify remaining seeds even after a mismatch."""
import sys
import json
import random
from pathlib import Path

import numpy as np
import torch

from recovery.stage2b_protocol import (check_cohort, digest, observed_event,
                                       apply_event_sidecar)
from recovery.collect import write_json
from recovery.stage2_collect import collect_one, load_visual, load_world_model


def replay(directory, device):
    cfg = json.loads((directory / "config.json").read_text())
    check_cohort(cfg)
    if not cfg["protocol"].startswith("stage2b"):
        raise ValueError("Only Stage 2B visual cohorts supported")
    task, mode = cfg["task"], cfg["perturbation"]
    pending = []
    for seed in range(cfg["start"], cfg["start"] + cfg["n"]):
        source = directory / f"{seed}_{mode}.json"
        row = json.loads(source.read_text())
        apply_event_sidecar(directory, row)
        if observed_event(row) is None:
            pending.append((source, row))
    print("Censored FIFO records:", [r["seed"] for _,r in pending])
    if not pending:
        return
    (directory / "fifo_events").mkdir(exist_ok=True)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    env, ctrl, enc, path = load_visual(int(task[-1]), mode, True, True, device)
    try:
        model, _ = load_world_model(str(path), device)
        for source, old in pending:
            if old["seed"] > cfg["start"]:
                previous = old["seed"] - 1
                prior = json.loads((directory / f"{previous}_clean.json").read_text())
                warm, _ = collect_one(task, "clean", cfg["trigger"], previous, env, ctrl.policy,
                                       enc, model, device, perturbation_override=mode,
                                       fifo_replay=prior if prior["intervention"] is not None else None)
                print("Previous clean",previous,warm["continued"],flush=True)
            try:
                new, _ = collect_one(task, mode, cfg["trigger"], old["seed"], env, ctrl.policy,
                                     enc, model, device, perturbation_override=mode, fifo_replay=old)
            except ValueError as err:
                if "replay" not in str(err):
                    raise
                print(f"UNRESOLVED: {err}",flush=True)
                continue
            event = {k: new["continued"][k] for k in
                     ("scheduled_onset", "actual_perturbation_step", "actual_perturbed")}
            write_json(directory / "fifo_events" / source.name,
                       dict(source_sha256=digest(source), event=event))
    finally:
        env.close()
    missing = [r["seed"] for p,r in pending if not (directory/"fifo_events"/p.name).exists()]
    if missing:
        raise ValueError(f"FIFO replay mismatches: {missing}")



if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    replay(Path(sys.argv[1]),torch.device("cuda:0"))
