"""Audit paired Abort vs Correction runs. Never combine unpaired results."""
import json
from pathlib import Path
import sys


def audit(root):
    rows = {}
    base = None
    for path in sorted(root.glob("*/stage_*_abort.json")):
        a = json.loads(path.read_text())
        b = json.loads(path.with_name(path.name.replace("_abort", "_correct")).read_text())
        cfg = a["config"]
        if dict(cfg, variant=cfg["variant"].replace("_abort", "_correct")) != b["config"]:
            raise ValueError(f"Arm configuration mismatch in {path}")
        common = {k: v for k, v in cfg.items() if k not in ("n", "start")}
        if base is None:
            base = common
        if base != common:
            raise ValueError("Mixed configurations")
        seeds = list(range(cfg["start"], cfg["start"] + cfg["n"]))
        for data in (a, b):
            if [r["seed"] for r in data["episodes"]] != seeds:
                raise ValueError(f"Incomplete arm: {path.parent}")
        for x, y in zip(a["episodes"], b["episodes"]):
            seed = x["seed"]
            if seed in rows or x["noise_seed"] != y["noise_seed"]:
                raise ValueError(f"Invalid seed pairing at {seed}")
            # Before the first real stage change the entire intervention history
            # must match. Later WM alarms may legitimately diverge.
            changed = False
            for i, event in enumerate(y["events"]):
                if i >= len(x["events"]) or dict(event, after=event["before"]) != x["events"][i]:
                    raise ValueError(f"Pre-intervention mismatch at {seed}, event {i}")
                if event["after"] != event["before"]:
                    changed = True
                    break
            if not changed and x != y:
                raise ValueError(f"No-op trajectory mismatch at {seed}")
            if "_oracle_" in cfg["variant"] and x["perturbation_step"] != y["perturbation_step"]:
                raise ValueError(f"Oracle onset mismatch at {seed}")
            rows[seed] = x, y, changed
    if not rows:
        raise ValueError("No pairs found")
    delta = [int(y["success"]) - int(x["success"]) for x, y, _ in rows.values()]
    def arm_stats(index):
        arm = [pair[index] for pair in rows.values()]
        alarms = [e for r in arm for e in r["events"]]
        return dict(
            perturbed=sum(r["perturbed"] for r in arm),
            recovered=sum(r["perturbed"] and r["success"] for r in arm),
            triggered_episodes=sum(bool(r["events"]) for r in arm),
            pre_or_no_slip_episodes=sum(any(e["delay"] is None or e["delay"] < 0
                                             for e in r["events"]) for r in arm),
            events=len(alarms),
            at_floor=sum(e["before"] == e["floor"] for e in alarms),
            below_threshold=sum(e["before"] > e["floor"] and e["candidate"] == e["before"]
                                for e in alarms),
            nonempty_aborts=sum(e["dropped"] > 0 for e in alarms),
            discarded_actions=sum(e["dropped"] for e in alarms),
        )

    return dict(abort=arm_stats(0), correction=arm_stats(1), n=len(rows), changed=sum(c for x, y, c in rows.values()),
                abort_success=sum(x["success"] for x, y, c in rows.values()),
                correction_success=sum(y["success"] for x, y, c in rows.values()),
                wins=delta.count(1), losses=delta.count(-1), ties=delta.count(0),
                delta_pp=round(sum(delta) * 100 / len(rows), 2))


if __name__ == "__main__":
    print("PAIRS", audit(Path(sys.argv[1])))
