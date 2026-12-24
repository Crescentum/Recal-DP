"""Read-only verification of archived outcomes. Only --bootstrap needs NumPy."""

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
NAMES = (
    "dp_0",
    "dp_1",
    "noisy_s04_a",
    "noisy_s04_open",
    "noisy_s08_a",
    "neg_fifo_repel",
    "prim_retreat_open",
    "prim_lift_hold",
    "prim_descend_grasp",
    "prim_retract_xy",
    "prim_pause_settle",
    "prim_reverse_cmd",
)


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
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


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
    require(
        row["verified"] and [r["name"] for r in dp] == [f"dp_{j}" for j in range(12)],
        "Unverified or incomplete policy branch",
    )
    require(tuple(r["name"] for r in mix) == NAMES, "Diverse pool order")
    a, b = list(map(bit, dp)), list(map(bit, mix))
    require(a[:2] == b[:2], "Shared policy draws disagree")
    return dict(fifo=fifo, dp=max([fifo] + a), diverse=max([fifo] + b), reverse=b[11], pause=b[10])


def initial_states(folder, task, mode):
    rows = {}
    for path in sorted(folder.glob(f"*_{mode}.json")):
        r = load(path)
        i = r["seed"]
        require(
            (r["task"], r["mode"], path.name) == (task, mode, f"{i}_{mode}.json") and i not in rows, str(path)
        )
        rows[i] = r
    require(rows.keys() == IDS, f"{task} {mode}: expected states 25..49")
    return rows


def coverage(rows):
    counts = Counter()
    for row in rows.values():
        o = outcomes(row)
        counts.update(o)
        counts["alarms"] += int(row["intervention"] is not None)
        counts["wins"] += int(o["diverse"] > o["dp"])
        counts["losses"] += int(o["diverse"] < o["dp"])
    return dict(counts, n=len(rows), p=p_exact(counts["wins"], counts["losses"]))


def prediction(rows, saved, arms=ARMS):
    # Pair by task, initial state and training seed, never by list position.
    eligible = {
        i
        for i, r in rows.items()
        if r["intervention"] is not None
        and r["onset"] >= 0
        and r["intervention"] >= r["onset"]
        and r["override_remaining"] == 0
    }
    means, factual, chosen, vectors = {}, {}, {}, {}
    require(saved.keys() == set(SEEDS), "Training seed mismatch")
    require(eligible, "No post-override forks")
    for arm in arms:
        values = {i: [] for i in sorted(eligible)}
        singles = []
        totals = []
        for seed in SEEDS:
            episodes = saved[seed][arm]["perturbed"]["per_episode"]
            require(
                len(episodes) == len(IDS) and {e["seed"] for e in episodes} == IDS,
                f"Wrong C2 episode set: {arm} {seed}",
            )
            for e in episodes:
                i = e["seed"]
                require(
                    e["intervention"] == rows[i]["intervention"]
                    and e["fifo_success"] == bit(rows[i]["continued"]),
                    f"Unmatched fork {i}",
                )
                require((e["stratum"] == "main_post_override") == (i in eligible), f"Timing {i}")
                if i in eligible:
                    require(e["div12_exo_k8_n_valid"] == 12, f"Partial endpoint set {i}")
                    v = e["div12_exo_k8_rel_diff_mse"]
                    require(math.isfinite(v) and v >= 0, "Invalid error")
                    values[i].append(v)
                    single = e["div12_exo_k8_factual_mse"]
                    require(math.isfinite(single) and single >= 0, "Invalid factual MSE")
                    singles.append(single)
                require(e["top1_13_success"] in (0, 1), "Invalid selection")
            totals.append(sum(e["top1_13_success"] for e in episodes))
        vectors[arm] = values
        factual[arm] = fmean(singles)
        means[arm] = fmean(fmean(v) for v in values.values())
        chosen[arm] = fmean(totals) / len(IDS)
    pct = 100 * (1 - means["post_slip"] / means["expert"])
    result = dict(means, n=len(eligible), reduction_pct=pct, selection=chosen, factual_mse=factual)
    if "normal_explore" in means:
        result["vs_normal_pct"] = 100 * (1 - means["post_slip"] / means["normal_explore"])
        result["normal_vs_expert_pct"] = 100 * (1 - means["normal_explore"] / means["expert"])
    return result, vectors


def development(base):
    archive = load(base / "development.json")
    ranges = {
        "libero2_slip": (25, 50),
        "libero3_slip": (25, 50),
        "libero4_slip": (25, 41),
        "libero4_eef_impulse": (25, 41),
        "libero2_slip_pilot": (25, 50),
        "libero3_slip_pilot": (25, 50),
        "libero8_slip": (25, 41),
        "tool_hang_slip": (600000, 600030),
    }
    require(archive["runs"].keys() == ranges.keys(), "Development run list changed")
    results, estimates, vectors = {}, {}, {}
    for name, bounds in ranges.items():
        source = archive["runs"][name]
        rows = {}
        for item in source["rows"]:
            i = item["seed"]
            require(i not in rows, f"{name}: duplicate state {i}")
            row = dict(item, continued={"success": item["fifo"]})
            size = 0 if item["intervention"] is None else 12
            for key in ("dp12", "div12"):
                require(len(item[key]) == size, f"{name}/{i}: invalid {key} branch count")
                row[key + "_candidates"] = [
                    {"name": NAMES[j] if key == "div12" else f"dp_{j}", "success": value}
                    for j, value in enumerate(item[key])
                ]
            rows[i] = row
        require(rows.keys() == set(range(*bounds)), f"{name}: missing or extra states")
        results[name] = dict(coverage(rows), protocol=source["protocol"])
        if name in ("libero2_slip", "libero3_slip"):
            task = name.split("_")[0]
            saved = {
                seed: {arm: {"perturbed": {"per_episode": records}} for arm, records in arms.items()}
                for seed, arms in archive["predictions"][task].items()
            }
            estimates[task], vectors[task] = prediction(rows, saved, ARMS + ("normal_explore",))
    means = {
        key: fmean(v[key] for v in estimates.values())
        for key in (
            "expert",
            "normal_explore",
            "post_slip",
            "reduction_pct",
            "vs_normal_pct",
            "normal_vs_expert_pct",
        )
    }
    return dict(coverage=results, prediction=estimates, equal_task=means), vectors


def intervals(vectors, reference):
    # Reuse the same training-seed pairing, RNG and resample order as C2 evaluation.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from recovery.bootstrap import paired_seed_averaged_bootstrap

    def arm(key):
        return {t: v[key] for t, v in vectors.items()}

    stats = paired_seed_averaged_bootstrap(arm(reference), arm("post_slip"), n_boot=10000, seed=0)
    return {
        k: {f: v[f] for f in ("diff_b_minus_a", "diff_ci95")}
        for k, v in dict(stats["per_task"], equal_task=stats["equal_task_weighted"]).items()
    }


def summarize(base, bootstrap=False):
    c1 = base / "c1_suite" / "independent01"
    c2 = base / "c2_suite" / "c2_ind01"
    ref = load(c1 / "summary_libero5_slip-libero9_slip.json")
    report = load(c2 / "p1_eval" / "c2_p1_report.json")
    summary = load(c2 / "p1_summary" / "p1_final_summary.json")
    require(
        summary["inputs_sha256"]
        == {
            "c1_summary": digest(c1 / "summary_libero5_slip-libero9_slip.json"),
            "c2_report": digest(c2 / "p1_eval" / "c2_p1_report.json"),
        },
        "Summary input digests disagree",
    )
    for task in TASKS:
        history = digest(c2 / "p1_history" / f"{task}.json")
        for obj in (summary, report):
            require(
                obj["exposure_audit"][task]["review_sha256"] == history, f"{task} history digest mismatch"
            )
    contrast = report["contrasts"]["post_slip_vs_expert"]["perturbed__main_post_override"]
    primary = contrast["div12_exo_k8_rel_diff_mse"]
    results, pooled, vectors = {}, {}, {}
    for task in TASKS:
        folder = c1 / "runs" / f"{task}_slip"
        data = {}
        for mode, key in (("slip", "perturbed"), ("clean", "clean")):
            rows = initial_states(folder, task, mode)
            data[mode] = coverage(rows)
            correct = ref["tasks"][task][key]["successes"]
            for name, label in (
                ("fifo", "FIFO"),
                ("dp", "dp12"),
                ("diverse", "div12"),
                ("reverse", "reverse_open"),
                ("pause", "pause_open"),
            ):
                require(data[mode][name] == correct[label], f"{task}/{mode}/{name}")
            if mode == "slip":
                pooled.update({(task, i): r for i, r in rows.items()})
                d, vectors[task] = prediction(rows, report["per_task_per_seed"][task])
                expected = primary["per_task"][task]
                # Per-episode values in the exported report have six decimal places.
                require(
                    d["n"] == expected["n_initial_states"]
                    and abs(d["reduction_pct"] - expected["rel_reduction_pct"]) < 0.0002,
                    f"{task}: prediction reduction mismatch",
                )
                data["prediction"] = d
        results[task] = data
    totals = coverage(pooled)
    require(
        totals["p"] == ref["pooled"]["perturbed"]["primary"]["mcnemar_exact_p"], "Pooled exact test mismatch"
    )
    reduction = fmean(d["prediction"]["reduction_pct"] for d in results.values())
    require(
        abs(reduction - primary["equal_task_weighted"]["rel_reduction_pct"]) < 0.0002,
        "Equal-task reduction mismatch",
    )
    dev, dev_vectors = development(base)
    result = dict(
        tasks=results,
        pooled_slip=totals,
        mean_reduction_pct=reduction,
        development=dev,
        selection={a: fmean(d["prediction"]["selection"][a] for d in results.values()) for a in ARMS},
    )
    if bootstrap:
        result["intervals"] = intervals(vectors, "expert")
        dev["vs_normal_intervals"] = intervals(dev_vectors, "normal_explore")
        dev["vs_expert_intervals"] = intervals(dev_vectors, "expert")
        for task, stats in result["intervals"].items():
            saved = primary["equal_task_weighted"] if task == "equal_task" else primary["per_task"][task]
            require(
                max(abs(a - b) for a, b in zip(stats["diff_ci95"], saved["diff_ci95"])) < 2e-6,
                f"{task}: bootstrap mismatch",
            )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["summary", "verify", "map"], default="summary", nargs="?")
    cli.add_argument("--json", action="store_true", help="Emit machine-readable output")
    cli.add_argument("--bootstrap", action="store_true", help="Recompute paired C2 95%% intervals with NumPy")
    args = cli.parse_args()
    if args.command == "map":
        print((ROOT / "docs" / "CODE_MAP.md").read_text(encoding="utf-8"))
        return
    data = ROOT / "evidence"
    counts = {}
    if args.command == "verify":
        counts["frozen_sources"] = check_files(ROOT, CHECKSUMS / "p1_sources.sha256")
        counts["archive_entries"] = check_files(ROOT, CHECKSUMS / "MANIFEST.sha256")
    result = summarize(data, args.bootstrap)
    if args.json:
        print(json.dumps(dict(result, checked=counts), indent=2))
        return
    print("Recorded P1 results | no simulator, model inference or submissions")
    for task, rec in result["tasks"].items():
        a, b = rec["slip"], rec["prediction"]
        print(
            f"{task}  n={a['n']}  FIFO={a['fifo']}  DP+FIFO={a['dp']}  Diverse+FIFO={a['diverse']}"
            f"  K8 forks={b['n']}  error reduction={b['reduction_pct']:.2f}%"
        )
    t = result["pooled_slip"]
    print(
        f"C1 oracle coverage: {t['dp']}/{t['n']} -> {t['diverse']}/{t['n']}"
        f"  wins/losses={t['wins']}/{t['losses']}  exact p={t['p']:.8f}"
    )
    print(f"C2 action difference error: {result['mean_reduction_pct']:.2f}% mean task reduction")
    print(
        f"Online 5-NN: expert={result['selection']['expert']:.1%}, "
        f"post-slip={result['selection']['post_slip']:.1%}, reverse-open={t['reverse'] / t['n']:.1%}"
    )
    dev = result["development"]
    print("Development coverage | reported separately by protocol")
    for name, row in dev["coverage"].items():
        print(
            f"{name}  n={row['n']}  FIFO={row['fifo']}  DP+FIFO={row['dp']}  "
            f"Diverse+FIFO={row['diverse']}  gain={100 * (row['diverse'] - row['dp']) / row['n']:g} pp"
        )
    for task, v in dev["prediction"].items():
        print(
            f"{task}  n={v['n']}  expert={v['expert']:.4f}  normal={v['normal_explore']:.4f}  "
            f"post-slip={v['post_slip']:.4f}  reduction vs normal={v['vs_normal_pct']:.2f}%"
        )
    means = dev["equal_task"]
    print(
        f"Post-slip reduction: vs expert={means['reduction_pct']:.2f}%, vs normal={means['vs_normal_pct']:.2f}%"
    )
    if args.bootstrap:
        for cohort, table in (
            ("P1 vs expert", result["intervals"]),
            ("Dev vs normal", dev["vs_normal_intervals"]),
            ("Dev vs expert", dev["vs_expert_intervals"]),
        ):
            for name, entry in table.items():
                lo, hi = entry["diff_ci95"]
                print(f"{cohort} {name}: delta={entry['diff_b_minus_a']:.4f}, 95% CI [{lo:.3f}, {hi:.3f}]")
    if counts:
        print("Verified:", counts)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError, ImportError) as exc:
        sys.exit(f"Check failed: {exc}")
