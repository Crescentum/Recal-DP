"""Fork-anchored transitions for A3. No simulated outcomes used at inference."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from recovery.gate3_ood_wm import collect_post_slip_rollouts
from recovery.stage2b_protocol import read_segments

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("libero2", "libero3", "libero4", "libero8", "tool_hang")


def cache_path(task):
    return ROOT / "results/phase1_dynamics/cache" / task / "post_slip_frozen_dp_v3.npz"


def config(task):
    if task not in TASKS:
        raise ValueError(task)
    start, stop = (500000, 500100) if task == "tool_hang" else (0, 25)
    return start, stop, 20, 4, 32


def load_cached_post_slip_segments(path, task):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Run python -m recovery.phase1_cache {task} first. Missing {path}")
    with np.load(path, allow_pickle=False) as z:
        if ("config_json" not in z or str(z.get("protocol", "")) != "phase1_frozen_dp_v3"):
            raise ValueError("Expected v3 post-slip cache with real history and frozen DP continuation")
        segments = read_segments(path, task, *config(task))
        seen = set()
        refs = {}
        for i, s in enumerate(segments):
            key = s["seed"], int(z[f"branch_{i}"])
            if key in seen or not 0 <= key[1] < config(task)[3]:
                raise ValueError(f"Invalid branch {key}")
            seen.add(key)
            for k in ("exo", "prop"):
                prev = z[f"prev_{k}_{i}"]
                if prev.shape != s[k][0].shape or not np.isfinite(prev).all():
                    raise ValueError(f"Invalid {k} history at {i}")
                s["prev_" + k] = prev
            if len(s["action"]) < 17:
                raise ValueError(f"Missing K16 endpoint at {i}")
            context = np.concatenate([s["prev_exo"], s["prev_prop"], s["exo"][0], s["prop"][0]])
            if not np.allclose(refs.setdefault(s["seed"], context), context, atol=1e-5, rtol=0):
                raise ValueError(f"Inconsistent fork history at {i}")
        if any(sum(s["seed"] == seed for s in segments) < 2 for seed in refs):
            raise ValueError("Each fork must contain at least two complete branches")
    return segments


def clean_targets(batch, horizons):
    # Clean windows share a target timestamp. Fork transitions share a start timestamp.
    if "v_next" in batch:
        for prefix in ("v", "p"):
            target = batch.pop(prefix + "_next")
            for k in horizons:
                batch[f"{prefix}_next_{k}"] = target
    return batch


class ForkTransitions(Dataset):
    """Use exactly t=0 for each horizon. Store the previous state separately."""
    def __init__(self, segments, horizons):
        self.segments = segments
        self.horizons = tuple(horizons)

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, index):
        s = self.segments[index]
        out = {}
        for k in self.horizons:
            for name, field in (("v", "exo"), ("p", "prop")):
                out[f"{name}_prev_{k}"] = torch.from_numpy(s["prev_" + field])
                out[f"{name}_curr_{k}"] = torch.from_numpy(s[field][0])
                out[f"{name}_next_{k}"] = torch.from_numpy(s[field][k])
            out[f"acts_{k}"] = torch.from_numpy(s["action"][:k])
        return out


def prepare_cache(task, path, device):
    if not path.exists():
        torch.manual_seed(42)
        np.random.seed(42)
        start, stop, target, branches, steps = config(task)
        collect_post_slip_rollouts(task, start_seed=start, max_seed_exclusive=stop,
                                   target_slips=target, n_branches=branches, post_steps=steps,
                                   cache_path=path, device=device, phase1=True)
    return load_cached_post_slip_segments(path, task)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    task = parser.parse_args().task
    path = cache_path(task)
    segments = prepare_cache(task, path, torch.device("cuda:0"))
    print(f"Verified {len(segments)} branches across {len({s['seed'] for s in segments})} forks in {path}")


if __name__ == "__main__":
    main()

