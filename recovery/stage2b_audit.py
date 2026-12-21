"""Optional post-collection audit. Never modifies original rollouts or primary weights."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from recovery.stage2b_protocol import (check_cohort, digest, observed_event,
                                       read_segments, apply_event_sidecar)
from recovery.collect import write_json
from recovery.gate3_ood_wm import train_ood_wm, ROOT
from recovery.stage2_collect import collect_one, load_visual, load_world_model


def validate_pair(task, clean, ood):
    for key in ("seed", "init_sha256", "updates", "epoch", "batch_size", "selection",
                "n_clean_tr", "ood_seeds", "validation_ood_seeds", "encoder_ckpt"):
        if key not in clean or clean[key] != ood[key]:
            raise ValueError(f"Unmatched {key}")
    if (clean["tag"] != f"{task}_post_slip_ood_dyn" or clean["tag"] != ood["tag"]
            or clean["matched_arm"] != "clean" or ood["matched_arm"] != "ood"
            or clean["selection"] != "fixed_final" or clean["epoch"] != 80
            or clean["batch_size"] != 512 or clean["updates"] <= 0
            or clean["train_ood_seeds"] or clean["ood_ratio"] != 0
            or ood["ood_ratio"] != 77/512 or not ood["train_ood_seeds"]
            or set(ood["train_ood_seeds"]) & set(ood["validation_ood_seeds"])):
        raise ValueError("Not a matched Stage 2B comparison")


def train_pair(task, directory, device):
    if task not in ("libero2", "libero3"):
        raise ValueError("E3 must retain the frozen L4 model")
    path = ROOT / f"results/gate_tests/gate3_ood_wm_{task}/post_slip_rollouts_v2.npz"
    segments = read_segments(path, task, 0, 25, 20, 4, 32)
    directory.mkdir(parents=True, exist_ok=False)
    meta = []
    for arm in ("clean", "ood"):
        ckpt = train_ood_wm(task, segments, directory / f"{arm}.pt", device,
                            epochs=80, seed=42, matched_arm=arm)
        data = torch.load(ckpt, map_location="cpu", weights_only=False)
        meta.append(data)
    validate_pair(task, *meta)
    write_json(directory / "pair.json", dict(
        task=task, source_sha256=digest(path), init_sha256=meta[0]["init_sha256"],
        updates=meta[0]["updates"], selection="fixed_final", epoch=80,
        weights={arm: digest(directory / f"{arm}.pt") for arm in ("clean","ood")}))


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
            new, _ = collect_one(task, mode, cfg["trigger"], old["seed"], env, ctrl.policy,
                                 enc, model, device, perturbation_override=mode, fifo_replay=old)
            event = {k: new["continued"][k] for k in
                     ("scheduled_onset", "actual_perturbation_step", "actual_perturbed")}
            write_json(directory / "fifo_events" / source.name,
                       dict(source_sha256=digest(source), event=event))
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "replay"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--task", choices=("libero2","libero3"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    if args.action == "train":
        train_pair(args.task, args.directory, device)
    else:
        replay(args.directory, device)


if __name__ == "__main__":
    main()

