"""Strict repeated-reset Oracle experiments. Each arm has its own simulator rollout."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from hs_dp.eval_stage_correction import TASKS, load_lowdim, load_visual, rollout, summarize
from scripts.audit_stage_pairs import audit


class StepLog:
    def __init__(self):
        self.frames = []
        self.commands = []

    def __call__(self, obs, action):
        frame = obs if isinstance(obs, dict) else {"obs": obs}
        self.frames.append({k: hashlib.sha256(np.ascontiguousarray(v)).digest()
                            for k, v in frame.items()})
        self.commands.append(action.copy())


def verify(a, b, left, right, rule):
    """Check every frame up to the intervention and every preceding action."""
    seed = a["seed"]
    for t in range(min(len(left.frames), len(right.frames))):
        if a["events"] and t > a["events"][0]["t"]:
            break
        for k, digest in left.frames[t].items():
            if digest != right.frames[t][k]:
                raise ValueError(f"seed={seed} first mismatch t={t} field={k}")
        if a["events"] and t == a["events"][0]["t"]:
            break
        if not np.array_equal(left.commands[t], right.commands[t]):
            raise ValueError(f"seed={seed} first mismatch t={t} action")
    if a["perturbation_step"] != b["perturbation_step"] or len(a["events"]) != len(b["events"]):
        raise ValueError(f"seed={seed} onset or trigger count mismatch")
    changed = False
    delta = None
    if a["events"]:
        x, y = a["events"][0], b["events"][0]
        if len(a["events"]) != 1 or x["delay"] != 8 or x["t"] != y["t"]:
            raise ValueError(f"seed={seed} timing mismatch")
        expected = (max(x["floor"], x["before"] - 1) if rule == "forced"
                    else x["candidate"])
        if x["before"] != x["after"] or y["after"] != expected:
            raise ValueError(f"seed={seed} invalid stage transition")
        changed = y["before"] != y["after"]
        if changed:
            cutoff = x["t"]
            delta = float(np.linalg.norm(left.commands[cutoff] - right.commands[cutoff]))
    if not changed and a != b:
        raise ValueError(f"seed={seed} no-op rows differ")
    return delta


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    tmp.replace(path)


def run_pair(base, rule, env, ctrl, device, root):
    seed = base["start"]
    dest = root / rule / str(seed)
    dest.mkdir(parents=True, exist_ok=False)
    records = []
    traces = []
    for arm in ("abort", "correct"):
        cfg = dict(base, rule=rule, variant="stage_oracle_" + arm)
        if cfg["task"].startswith("libero"):
            env.env.seed(seed)
        else:
            # Use reset() in both arms. Never mix it with the cached reset_to().
            env.env.seed_state_map.pop(seed, None)
        traces.append(StepLog())
        row = rollout(cfg, seed, device, env, ctrl, None, None, observer=traces[-1])
        records.append(row)
        save(dest / (cfg["variant"] + ".json"),
             dict(config=cfg, episodes=[row], summary=summarize([row])))
        print(rule, seed, arm, row["steps"], row["success"], row["events"], flush=True)
    delta = verify(*records, *traces, rule)
    save(dest / "verified.json", dict(seed=seed, first_action_l2=delta))
    stats = audit(root / rule)
    save(root / rule / "summary.json", stats)
    print("VERIFIED", rule, seed, "first_action_l2", delta, stats, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["libero4", "libero8", "tool_hang"])
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--rule", choices=["posterior", "forced", "both"], default="forced")
    args = p.parse_args()
    visual = args.task.startswith("libero")
    start = 25 if visual else 300000
    if args.n < 1 or (visual and args.n > 25):
        p.error("invalid count")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda:0")
    pert, nom, _ = TASKS[args.task]
    limit = nom + 150
    if visual:
        env, ctrl, _, _ = load_visual(int(args.task[-1]), pert, False, False, device)
    else:
        env, ctrl, _, _ = load_lowdim(args.task, pert, limit, False, device)
    try:
        if visual and start + args.n > len(env.init_states):
            raise ValueError("Refusing to wrap initial states")
        rules = ["posterior", "forced"] if args.rule == "both" else [args.rule]
        for seed in range(start, start + args.n):
            from scripts.settled_replay import SettledReplay
            paired_env = SettledReplay(env) if visual else env
            for rule in rules:
                base = dict(task=args.task, perturbation=pert, limit=limit, start=seed, n=1,
                            min_mass=.4, signal=None, threshold=None, protocol="settled_replay_v3" if visual else "paired_reset_v2")
                run_pair(base, rule, paired_env, ctrl, device, args.out)
    finally:
        if visual:
            env.close()
    print("COMPLETE", args.out)


if __name__ == "__main__":
    main()
