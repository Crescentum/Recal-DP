"""Frozen C1 analyses. Candidate coverage is an oracle, never an online selector."""
import argparse
import json
import math
from pathlib import Path

from recovery.c1_protocol import (CONTROLS, DEV, NEW, NAMES, VERSION, check_record, cohort,
                                  decode, digest, fingerprint, read, require)

REV = "prim_reverse_cmd"
PAUSE = "prim_pause_settle"
BUDGETS = (2, 4, 8, 12)
# Nested order chosen once. Report the exact uniform-subset expectation alongside.
ORDER = [0, 11, 2, 6, 1, 5, 8, 10, 3, 4, 7, 9]
FAMILIES = {
    "dp_base": [0, 1], "explore": [2, 3, 4, 5], "physical": list(range(6, 12)),
    "noise": [2, 3, 4], "repel": [5], "lift_retreat": [6, 7],
    "regrasp": [8], "xy": [9], "pause": [10], "reverse": [11],
}


def paired(a, b):
    require(len(a) == len(b) and len(a), "Missing paired outcomes")
    wins = sum(x > y for x, y in zip(a, b))
    losses = sum(x < y for x, y in zip(a, b))
    m = wins + losses
    p = min(1., 2 * sum(math.comb(m, i) for i in range(min(wins, losses)+1)) / 2**m)
    return dict(n=len(a), wins=wins, losses=losses, delta_pp=100*(wins-losses)/len(a),
                mcnemar_exact_p=p)


def uniform_oracle(pool, k, fifo):
    """P(any successful branch) for a uniform size-k subset without replacement."""
    require(0 < k <= len(pool), "Invalid budget")
    return 1. if fifo else 1 - math.comb(len(pool)-sum(pool), k)/math.comb(len(pool), k)


def episode(row, mechanism):
    fifo, dp, div, ctrl = decode(row, mechanism)
    outcomes = dict(FIFO=fifo, reverse_open=div[11], pause_open=div[10])
    if mechanism:
        outcomes.update(ctrl)
    expected = {}
    for k in BUDGETS:
        for label, pool in (("dp", dp), ("div", div)):
            expected[f"{label}{k}"] = uniform_oracle(pool, k, fifo)
        outcomes[f"dp{k}"] = max([fifo]+dp[:k])
        outcomes[f"div{k}"] = max([fifo]+[div[i] for i in ORDER[:k]])
        outcomes[f"dp{k-1}_reverse"] = max([fifo, div[11]]+dp[:k-1])
    for name, ids in FAMILIES.items():
        keep = [div[i] for i in range(12) if i not in ids]
        outcomes[f"without_{name}"] = max([fifo]+keep)
        # Fill removed slots with different DP draws; never reuse dp_0 or dp_1.
        outcomes[f"replace_{name}"] = max([fifo]+keep+dp[2:2+len(ids)])
        outcomes[f"only_{name}"] = max([fifo]+[div[i] for i in ids])
    return outcomes, expected


def analyze(rows, mechanism=True):
    require(rows, "Empty cohort")
    keys = [(r["task"], r["seed"]) for r in rows]
    require(len(set(keys)) == len(rows), "Repeated initial states; split perturbations")
    require(len(set(r["mode"] for r in rows)) == 1, "Mixed modes")
    samples = [episode(r, mechanism) for r in rows]
    vec = {k: [x[k] for x, _ in samples] for k in samples[0][0]}
    n = len(rows)
    def compare(a, b):
        return paired(vec[a], vec[b])
    stats = dict(n=n, triggers=sum(r["intervention"] is not None for r in rows),
                 successes={k: sum(x) for k, x in vec.items()},
                 primary=compare("div12", "dp12"), reverse_vs_fifo=compare("reverse_open", "FIFO"),
                 uniform_subset_expected_success_rate={
                     k: sum(x[k] for _, x in samples)/n for k in samples[0][1]},
                 budgets={}, families={})
    for k in BUDGETS:
        stats["budgets"][k] = dict(vs_dp=compare(f"div{k}", f"dp{k}"),
                                   vs_dp_plus_reverse=compare(f"div{k}", f"dp{k-1}_reverse"))
    require(vec["div2"] == vec["dp1_reverse"], "Frozen K=2 controls must coincide")
    stats["budgets"][2]["dp_plus_reverse_identical_by_design"] = True
    for name in FAMILIES:
        stats["families"][name] = dict(
            unique_rescues=compare("div12", "without_"+name)["wins"],
            vs_equal_budget_replacement=compare("div12", "replace_"+name))
    if mechanism:
        strata = {"all": list(range(n)), "fork": [], "in_override": [], "outside_override": [],
                  "grip_distinct": [], "translation_distinct": []}
        for i, r in enumerate(rows):
            if r["intervention"] is None:
                continue
            strata["fork"].append(i)
            strata["in_override" if r["override_remaining"] > 0 else "outside_override"].append(i)
            for key in ("grip_distinct", "translation_distinct"):
                if r[key]:
                    strata[key].append(i)
        stats["mechanism"] = {}
        for label, idx in strata.items():
            if not idx:
                continue
            contrasts = {}
            for g in ("open", "keep"):
                for direction in ("pause", "forward"):
                    a, b = "reverse_"+g, direction+"_"+g
                    contrasts[a+"_vs_"+b] = paired([vec[a][i] for i in idx], [vec[b][i] for i in idx])
            for direction in ("reverse", "pause", "forward"):
                contrasts[direction+"_open_vs_keep"] = paired(
                    [vec[direction+"_open"][i] for i in idx], [vec[direction+"_keep"][i] for i in idx])
            stats["mechanism"][label] = dict(n=len(idx), comparisons=contrasts,
                successes={k: sum(vec[k][i] for i in idx) for k in
                           ["FIFO", "reverse_open", "pause_open"]+CONTROLS})
        stats["actual_event_fifo"] = sum(r["continued"]["actual_perturbation_step"] >= 0 for r in rows)
    return stats


def load_group(directory):
    cfg = read(directory/"config.json")
    task = cfg["task"]
    seeds = cohort(task)
    require(cfg["protocol"] == VERSION and cfg["seeds"] == seeds and cfg["trigger"] == "falling_edge"
            and cfg["diverse_names"] == NAMES and cfg["modes"] == [cfg["perturbation_key"], "clean"],
            f"Incompatible cohort {directory}")
    require(cfg["renderer"] == "osmesa" and cfg["perturbation_key"] in ("slip","eef_impulse")
            and (cfg["perturbation_key"] != "eef_impulse" or task == "libero4")
            and cfg["perturbation"] == ("late_slip" if task == "tool_hang" else cfg["perturbation_key"]),
            "Invalid renderer or intervention")
    if task in NEW:
        lock = directory.parent.parent/"models"/task/"calibration.json"
        require(digest(lock) == cfg["calibration_sha"], "Calibration changed")
        cal = read(lock)
        require(cal["task"] == task and cal["ids"] == list(range(25))
                and cal["threshold"] == cfg["frozen_threshold"] and cal["weights"] == cfg["weights"]
                and cal["source_sha"] == cfg["source_sha"], "Calibration metadata mismatch")
    result = {}
    for name, mode in zip(("perturbed", "clean"), cfg["modes"]):
        result[name] = [check_record(directory/f"{s}_{mode}.json", cfg, s, mode) for s in seeds]
    for a, b in zip(result["perturbed"], result["clean"]):
        require(a["reset"] == b["reset"], f"Unpaired starts {directory}, {a['seed']}")
    return cfg, result


def report(dirs):
    groups, tasks, signatures = [], [], set()
    for d in dirs:
        cfg, rows = load_group(d)
        groups.append(rows)
        tasks.append(cfg["task"])
        signatures.add((cfg["protocol"], cfg["perturbation_key"], cfg["source_sha"], cfg["renderer"]))
    require(len(set(tasks)) == len(tasks) and len(signatures) == 1, "Mixed protocols or repeated tasks")
    require(not (set(tasks) & NEW and set(tasks) & DEV), "Development and held-out tasks cannot be pooled")
    out = dict(protocol=VERSION, tasks={}, pooled={}, independent_pair_complete=set(tasks)==NEW)
    for mode in ("perturbed", "clean"):
        for task, group in zip(tasks, groups):
            out["tasks"].setdefault(task, {})[mode] = analyze(group[mode])
        out["pooled"][mode] = analyze([r for group in groups for r in group[mode]])
    return out


def legacy():
    ROOT = Path(__file__).resolve().parents[1]
    RUNS = {
        "L2": "stage2b_validation/libero2_slip_1121460",
        "L3": "stage2b_validation/libero3_slip_1121461",
        "L4_impulse": "stage2b_validation/libero4_eef_impulse_1121462",
        "L4_slip": "stage2_validation/libero4_1121253",
        "L8": "stage2_validation/libero8_1121254",
        "ToolHang": "stage2_validation/tool_hang_1121252",
    }
    out = {}
    for name, rel in RUNS.items():
        d = ROOT/"results"/rel
        cfg = read(d/"config.json")
        seeds = list(range(cfg["start"], cfg["start"]+cfg["n"]))
        if name == "L4_impulse":
            seeds = list(range(25, 41))
        out[name] = {}
        for mode in cfg["modes"]:
            rows = [read(d/f"{s}_{mode}.json") for s in seeds]
            require(all((r["task"], r["seed"], r["mode"]) == (cfg["task"], s, mode)
                        for s, r in zip(seeds, rows)), "Legacy metadata mismatch")
            out[name][mode] = analyze(rows, mechanism=False)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dirs", nargs="*", type=Path)
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    require(bool(args.dirs) != args.legacy, "Choose --legacy or completed C1 task directories")
    payload = json.dumps(legacy() if args.legacy else report(args.dirs), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            f.write(payload+"\n")
    else:
        print(payload)
