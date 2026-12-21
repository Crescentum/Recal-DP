"""Read-only paper checks. Python 3.10+, no external packages or scheduler."""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
CHECKSUMS = ROOT / "docs" / "checksums"
TASKS = ("libero5", "libero9")
SEEDS = ("42", "123", "456")
IDS = set(range(25, 50))
ARMS = ("expert", "post_slip")
NAMES = ("dp_0", "dp_1", "noisy_s04_a", "noisy_s04_open", "noisy_s08_a",
         "neg_fifo_repel", "prim_retreat_open", "prim_lift_hold", "prim_descend_grasp",
         "prim_retract_xy", "prim_pause_settle", "prim_reverse_cmd")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    # Git may check out text as CRLF on Windows. The manifests use LF.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_files(root, manifest):
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        path = (root / name).resolve()
        require(path.is_relative_to(root) and name not in seen, name)
        require(digest(path) == expected, f"Changed file: {name}")
        seen.add(name)
    require(seen, "No entries in manifest")
    return len(seen)


def p_exact(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n)


def bit(outcome):
    value = outcome["success"]
    require(type(value) is bool or (type(value) is int and value in (0, 1)), "Bad success value")
    return int(value)


def outcomes(row):
    fifo = bit(row["continued"])
    if row["intervention"] is None:
        require(not row.get("dp12_candidates") and not row.get("div12_candidates"), "Unexpected fork")
        return dict(fifo=fifo, dp=fifo, diverse=fifo, reverse=fifo, pause=fifo)
    dp, mix = row["dp12_candidates"], row["div12_candidates"]
    require(row["verified"] and [r["name"] for r in dp] == [f"dp_{j}" for j in range(12)],
            "Unverified or incomplete policy branch")
    require(tuple(r["name"] for r in mix) == NAMES, "Diverse pool order")
    a, b = list(map(bit, dp)), list(map(bit, mix))
    require(a[:2] == b[:2], "Shared policy draws disagree")
    return dict(fifo=fifo, dp=max([fifo]+a), diverse=max([fifo]+b), reverse=b[11], pause=b[10])


def initial_states(folder, task, mode):
    rows = {}
    for path in sorted(folder.glob(f"*_{mode}.json")):
        r = load(path)
        i = r["seed"]
        require((r["task"], r["mode"], path.name) == (task, mode, f"{i}_{mode}.json")
                and i not in rows, str(path))
        rows[i] = r
    require(rows.keys() == IDS, f"{task} {mode}: expected states 25..49")
    return rows


def coverage(rows):
    counts = Counter()
    for row in rows.values():
        o = outcomes(row)
        counts.update(o)
        counts["wins"] += int(o["diverse"] > o["dp"])
        counts["losses"] += int(o["diverse"] < o["dp"])
    return dict(counts, n=len(rows), p=p_exact(counts["wins"], counts["losses"]))


def prediction(rows, saved):
    # Pair by task, initial state and training seed, never by list position.
    eligible = {i for i, r in rows.items() if r["intervention"] is not None
                and r["onset"] >= 0 and r["intervention"] >= r["onset"]
                and r["override_remaining"] == 0}
    means, chosen = {}, {}
    require(saved.keys() == set(SEEDS), "Training seed mismatch")
    for arm in ARMS:
        values = {i: [] for i in eligible}
        totals = []
        for seed in SEEDS:
            episodes = saved[seed][arm]["perturbed"]["per_episode"]
            require(len(episodes) == len(IDS) and {e["seed"] for e in episodes} == IDS,
                    f"Wrong C2 episode set: {arm} {seed}")
            for e in episodes:
                i = e["seed"]
                require(e["intervention"] == rows[i]["intervention"]
                        and e["fifo_success"] == bit(rows[i]["continued"]), f"Unmatched fork {i}")
                require((e["stratum"] == "main_post_override") == (i in eligible), f"Timing {i}")
                if i in eligible:
                    require(e["div12_exo_k8_n_valid"] == 12, f"Partial endpoint set {i}")
                    v = e["div12_exo_k8_rel_diff_mse"]
                    require(math.isfinite(v) and v >= 0, "Invalid error")
                    values[i].append(v)
            totals.append(sum(e["top1_13_success"] for e in episodes))
        means[arm] = fmean(fmean(v) for v in values.values())
        chosen[arm] = fmean(totals) / len(IDS)
    pct = 100 * (1 - means["post_slip"] / means["expert"])
    return dict(means, n=len(eligible), reduction_pct=pct, selection=chosen)


def summarize(base):
    c1 = base/"c1_suite"/"independent01"
    c2 = base/"c2_suite"/"c2_ind01"
    ref = load(c1/"summary_libero5_slip-libero9_slip.json")
    report = load(c2/"p1_eval"/"c2_p1_report.json")
    summary = load(c2/"p1_summary"/"p1_final_summary.json")
    require(summary["inputs_sha256"] == {
        "c1_summary": digest(c1/"summary_libero5_slip-libero9_slip.json"),
        "c2_report": digest(c2/"p1_eval"/"c2_p1_report.json"),
    }, "Summary input digests disagree")
    for task in TASKS:
        history = digest(c2/"p1_history"/f"{task}.json")
        for obj in (summary, report):
            require(obj["exposure_audit"][task]["review_sha256"] == history,
                    f"{task} history digest mismatch")
    contrast = report["contrasts"]["post_slip_vs_expert"]["perturbed__main_post_override"]
    primary = contrast["div12_exo_k8_rel_diff_mse"]
    results, pooled = {}, {}
    for task in TASKS:
        folder = c1/"runs"/f"{task}_slip"
        data = {}
        for mode, key in (("slip","perturbed"), ("clean","clean")):
            rows = initial_states(folder, task, mode)
            data[mode] = coverage(rows)
            correct = ref["tasks"][task][key]["successes"]
            for name, label in (("fifo","FIFO"), ("dp","dp12"), ("diverse","div12"),
                                ("reverse","reverse_open"), ("pause","pause_open")):
                require(data[mode][name] == correct[label], f"{task}/{mode}/{name}")
            if mode == "slip":
                pooled.update({(task,i): r for i,r in rows.items()})
                d = prediction(rows, report["per_task_per_seed"][task])
                expected = primary["per_task"][task]
                # Per-episode values in the exported report have six decimal places.
                require(d["n"] == expected["n_initial_states"] and
                        abs(d["reduction_pct"] - expected["rel_reduction_pct"]) < 0.0002,
                        f"{task}: prediction reduction mismatch")
                data["prediction"] = d
        results[task] = data
    totals = coverage(pooled)
    require(totals["p"] == ref["pooled"]["perturbed"]["primary"]["mcnemar_exact_p"],
            "Pooled exact test mismatch")
    reduction = fmean(d["prediction"]["reduction_pct"] for d in results.values())
    require(abs(reduction - primary["equal_task_weighted"]["rel_reduction_pct"]) < 0.0002,
            "Equal-task reduction mismatch")
    return dict(tasks=results, pooled_slip=totals, mean_reduction_pct=reduction)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["summary", "verify", "map"], default="summary", nargs="?")
    cli.add_argument("--json", action="store_true", help="Emit machine-readable output")
    args = cli.parse_args()
    if args.command == "map":
        print((ROOT/"docs"/"CODE_MAP.md").read_text(encoding="utf-8"))
        return
    portable = (ROOT/"evidence"/"c1_suite").is_dir()
    data = ROOT/("evidence" if portable else "results")
    counts = {}
    if args.command == "verify":
        counts["frozen_sources"] = check_files(ROOT, CHECKSUMS / "p1_sources.sha256")
        if portable:
            counts["archive_entries"] = check_files(ROOT, CHECKSUMS / "MANIFEST.sha256")
    result = summarize(data)
    if args.json:
        print(json.dumps(dict(result, checked=counts), indent=2))
        return
    print("Recorded P1 results | no simulator, model inference or submissions")
    for task, rec in result["tasks"].items():
        a, b = rec["slip"], rec["prediction"]
        print(f"{task}  n={a['n']}  FIFO={a['fifo']}  DP+FIFO={a['dp']}  Diverse+FIFO={a['diverse']}"
              f"  K8 forks={b['n']}  error reduction={b['reduction_pct']:.2f}%")
    t = result["pooled_slip"]
    print(f"C1 oracle coverage: {t['dp']}/{t['n']} -> {t['diverse']}/{t['n']}"
          f"  wins/losses={t['wins']}/{t['losses']}  exact p={t['p']:.8f}")
    print(f"C2 action difference error: {result['mean_reduction_pct']:.2f}% mean task reduction")
    if counts:
        print("Verified:", counts)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError) as exc:
        sys.exit(f"Check failed: {exc}")
