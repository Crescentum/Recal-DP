"""Combine E1/E2 held-out tests and E3's primary stratum; never pool E3 with E1/E2."""
import argparse
import json
from pathlib import Path

from recovery.stage2b_protocol import check_cohort
from recovery.stage2_eval import exact_mcnemar_p
from recovery.collect import write_json

BASELINES = {
    "vanilla": "ours_vs_B0_vanilla",
    "abort": "ours_vs_B1_abort",
    "noise": "ours_vs_B2_noise",
    "dp12_ood": "ours_vs_B5_dp12_ood_heterogeneity",
    "clean_wm": "ours_vs_A1_clean_wm_ood_calibration",
    "no_fifo": "ours_vs_A2_no_fifo_retention",
}


def extract(report, kind):
    cfg = report["config"]
    check_cohort(cfg)
    task = cfg["task"]
    if (not cfg["protocol"].startswith("stage2b") or not report["complete"]
            or report.get("analysis") != kind
            or report["frozen_scoring"]["primary"] != dict(
                space="exo", horizon=8, criterion="global_knn", k_nn=5,
                pool=13, margin=0.0, model="ood_wm")):
        raise ValueError(f"Wrong analysis, incomplete report or changed scoring: {task}")
    if task == "libero4":
        if kind != "primary":
            raise ValueError("No matched E3 retraining")
        conditions = report["strata"]["primary_25_40"]["conditions"]
        expected = 16
    else:
        conditions = report["conditions"]
        expected = 25
    pert, clean = conditions[cfg["perturbation"]], conditions["clean"]
    if pert["n_episodes"] != expected or clean["n_episodes"] != expected:
        raise ValueError(f"Wrong cohort size for {task}")
    return pert, clean


def paired(conditions, name):
    n = sum(c["n_episodes"] for c in conditions)
    pairs = [c["key_paired_ablations"][BASELINES[name]]["wins_losses"] for c in conditions]
    wins, losses = map(sum, zip(*pairs))
    return dict(n=n, wins=wins, losses=losses, delta_pp=round(100*(wins-losses)/n, 3),
                mcnemar_p=round(exact_mcnemar_p(wins,losses), 6))


def summarize(reports, matched=False):
    kind = "matched_fixed_epoch" if matched else "primary"
    cohorts = {r["config"]["task"]: extract(r, kind) for r in reports}
    required = {"libero2","libero3"} if matched else {"libero2","libero3","libero4"}
    if set(cohorts) != required or len(reports) != len(required):
        raise ValueError("Missing or duplicate task")
    pert, clean = zip(cohorts["libero2"], cohorts["libero3"])
    contrasts = {name: paired(pert,name) for name in BASELINES}
    nominal = paired(clean,"vanilla")
    checks = dict(both_tasks_positive=all(paired([x],"vanilla")["delta_pp"] > 0 for x in pert),
                  mean_gain_ge_10pp=contrasts["vanilla"]["delta_pp"] >= 10,
                  clean_delta_ge_minus_2pp=nominal["delta_pp"] >= -2)
    for name in ("abort","noise","dp12_ood","clean_wm"):
        checks["beats_"+name] = contrasts[name]["delta_pp"] > 0
    result = dict(analysis=kind, cross_task=dict(comparisons=contrasts, clean=nominal,
                  checks=checks, passed=all(checks.values())), tasks={})
    for task,(p,c) in cohorts.items():
        table = p["primary_rule_exo_k8_table"]
        result["tasks"][task] = dict(
            n=p["n_episodes"], successes={x["method"]:x["successes"] for x in table},
            clean_vs_vanilla=paired([c],"vanilla"), vs_vanilla=paired([p],"vanilla"),
            wm_diagnostics=p["wm_diagnostics"], utilization=p["recovery_utilization_primary"],
            oracle_headroom_pp=p["oracle_headroom_diverse12_pp"],
            fifo_events_pending=p["fifo_event_unknown_seeds"],
            diagnostic_coverage_complete=not p["fifo_event_unknown_seeds"],
            post_pert_trigger_recall=p["post_pert_trigger_recall"])
    if not matched:
        e3 = cohorts["libero4"][0]
        comparisons = {k: paired([e3],k) for k in ("vanilla","clean_wm","noise")}
        rules = dict(gain_ge_10pp=comparisons["vanilla"]["delta_pp"] >= 10,
                     beats_clean=comparisons["clean_wm"]["delta_pp"] > 0,
                     beats_noise=comparisons["noise"]["delta_pp"] > 0)
        result["cross_perturbation"] = dict(cohort="primary_25_40", comparisons=comparisons,
                                          checks=rules, passed=all(rules.values()))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directories", nargs="+",type=Path)
    p.add_argument("--matched",action="store_true")
    p.add_argument("--audited",action="store_true")
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    filename = ("stage2_matched_eval_report.json" if args.matched else
                "stage2_audited_eval_report.json" if args.audited else "stage2_eval_report.json")
    reports = [json.loads((d/filename).read_text()) for d in args.directories]
    result = summarize(reports,args.matched)
    result["sources"] = [str(d/filename) for d in args.directories]
    if args.out:
        write_json(args.out,result)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()

