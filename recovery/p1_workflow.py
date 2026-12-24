"""P1 Workflow Gatekeeper, History Audit Writer, Event Funnel, and Unified C1+C2 Summary.

Implements the P1 experimental governance layer for LIBERO-5 and LIBERO-9 WITHOUT
modifying any frozen C1 (`source_sha`) or C2 (`training.json`) hashed modules.

Subcommands:
  1. `check_ready`   : Inspect prerequisite checkpoints (.done, baseline eval counts 0..19 / 0..24,
                       300-ep encoder, 120-ep WM formal encoder path), historical file clues,
                       existing artifacts, and emit exact next safe stage commands.
  2. `write_history` : After calibration completes, record human-reviewed exposure audit into
                       `results/c2_suite/<c2_tag>/p1_history/libero{5,9}.json` matching the
                       exact schema validated by `recovery.c2_eval.exposure_audit`. Never
                       fabricates clean audits and refuses overwrite.
  3. `verify_stage`  : Verify a completed stage (`calibration`, `c1_collect`, `c2_collect`,
                       `c2_train`) and print exact denominators, exclusion reasons, and event funnels.
  4. `summarize_p1`  : Combine completed C1 (`summary_libero5_slip-libero9_slip.json`) and
                       C2 (`c2_p1_report.json`) outputs with event funnels, C1/C2 gates,
                       independent downstream 5NN metrics, and provenance into an immutable
                       `p1_final_summary.{json,md}`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from recovery.c1_metrics import report as c1_report
from recovery.c1_protocol import digest as file_sha256
from recovery.c1_protocol import read as read_json
from recovery.c1_protocol import require
from recovery.c2_eval import check_arrays, check_pair_files, exposure_audit, load_c1_run_for_c2
from recovery.c2_metrics import (
    classify_fork_stratum,
    evaluate_c2_decision_gate,
    verify_matched_arm_metas,
)
from recovery.c2_train_collect import checked_cache, frozen_weights, resolve_task_checkpoints


def publish(path, text):
    """Atomic create, even if two CLI invocations race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        try:
            tmp.write(text)
            tmp.close()
            os.link(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def write_json(path, payload):
    publish(path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def valid_tag(tag):
    require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", tag)), "Invalid cohort tag")
    return tag


ROOT = Path(__file__).resolve().parents[1]
P1_TASKS = ("libero5", "libero9")
TASK_KEYWORDS = {
    "libero5": ("libero5", "task5", "libero_t5", "black_book", "caddy", "study_scene1"),
    "libero9": ("libero9", "task9", "libero_t9", "microwave", "yellow_and_white_mug", "kitchen_scene6"),
}


# ---------------------------------------------------------------------------
# 1. Prerequisite Model & History Readiness Checks
# ---------------------------------------------------------------------------


def scan_historical_clues(
    task: str,
    roots: Sequence[Path],
    exclude_subpaths: Sequence[Path] = (),
    limit: Optional[int] = None,
) -> List[str]:
    """Scan historical result/log trees for filename clues referencing `task`."""
    require(task in TASK_KEYWORDS, f"Unsupported P1 task: {task}")
    kws = TASK_KEYWORDS[task]
    excl = [p.resolve() for p in exclude_subpaths]
    matches: List[str] = []
    for base in roots:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rp = p.resolve()
            if any(rp == e or e in rp.parents for e in excl):
                continue
            rel = str(p.relative_to(base)).lower()
            if any(k in rel for k in kws) or re.search(
                rf"(?:^|[/_-])(?:l|t|libero_|task_){task[-1]}(?![0-9])", rel
            ):
                matches.append(str(p))
                if limit and len(matches) >= limit:
                    return matches
    return matches


def check_task_models_ready(task: str, model_root: Path) -> dict:
    """Strictly verify all 3 P1 prerequisite models, .done markers, eval ranges, and formal encoder path."""
    require(task in P1_TASKS, f"Unsupported P1 task: {task}")
    tid = int(task[-1])
    ckpts = resolve_task_checkpoints(task, model_root)
    errors: List[str] = []
    details: Dict[str, dict] = {}

    for label, path in ckpts.items():
        done_p = path.parent / ".done"
        entry = {
            "path": str(path),
            "exists": path.is_file(),
            "done_marker": done_p.is_file(),
            "sha256": file_sha256(path) if path.is_file() else None,
        }
        if not path.is_file():
            errors.append(f"Missing {label} checkpoint: {path}")
        if not done_p.is_file():
            errors.append(f"Missing {label} .done marker: {done_p}")
        details[label] = entry

    # Inspect baseline DP checkpoint args & logs.jsonl eval bounds (0..19 periodic, 0..24 final)
    dp_p = ckpts["dp"]
    if dp_p.is_file():
        dp_ckpt = torch.load(dp_p, map_location="cpu", weights_only=False)
        a = dp_ckpt.get("args", {})
        ev_ep = a.get("eval_episodes")
        fin_ep = a.get("final_eval_episodes")
        details["dp"].update(
            {
                "epoch": dp_ckpt.get("epoch"),
                "task_id": a.get("task_id"),
                "suite": a.get("suite"),
                "modality": a.get("modality"),
                "eval_episodes": ev_ep,
                "final_eval_episodes": fin_ep,
                "best_eval_sr": dp_ckpt.get("eval", {}).get("success_rate"),
            }
        )
        if a.get("task_id") != tid or a.get("suite") != "libero_10" or a.get("modality") != "visual":
            errors.append(
                f"Baseline DP identity mismatch: task_id={a.get('task_id')}, suite={a.get('suite')}, mod={a.get('modality')}"
            )
        if (ev_ep, fin_ep, a.get("seed"), a.get("num_epochs"), a.get("eval_every")) != (20, 25, 42, 300, 50):
            errors.append(
                f"Invalid baseline training or evaluation schedule: eval={ev_ep}, final_eval={fin_ep}"
            )
        logs_p = dp_p.parent / "logs.jsonl"
        if logs_p.is_file():
            max_logged_eval = 0
            logged = []
            for line in logs_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "eval_episodes" in rec:
                    logged.append((rec["epoch"], rec["eval_episodes"]))
                    max_logged_eval = max(max_logged_eval, int(rec["eval_episodes"]))
            if logged != [(e, 20 if e < 300 else 25) for e in range(50, 301, 50)]:
                errors.append("Incomplete or changed baseline evaluation schedule")
            details["dp"]["max_logged_eval_episodes"] = max_logged_eval
            if max_logged_eval > 25:
                errors.append(
                    f"Baseline DP logs.jsonl shows eval_episodes={max_logged_eval} > 25 (test exposure!)"
                )

        else:
            errors.append("Missing DP logs.jsonl")
        del dp_ckpt

    # Inspect Stage-DP visual encoder
    enc_p = ckpts["encoder"]
    if enc_p.is_file():
        enc_ckpt = torch.load(enc_p, map_location="cpu", weights_only=False)
        a = enc_ckpt.get("args", {})
        details["encoder"].update(
            {
                "epoch": enc_ckpt.get("epoch"),
                "libero_task_id": a.get("libero_task_id"),
                "libero_suite": a.get("libero_suite"),
                "num_epochs": a.get("num_epochs"),
            }
        )
        if a.get("libero_task_id") != tid or a.get("libero_suite") != "libero_10":
            errors.append(f"Encoder task mismatch: {a.get('libero_task_id')} / {a.get('libero_suite')}")
        if enc_ckpt.get("epoch") != 300 or a.get("num_epochs") != 300 or a.get("seed") != 42:
            errors.append(
                f"Encoder not at final epoch: epoch={enc_ckpt.get('epoch')} vs num_epochs={a.get('num_epochs')}"
            )

        del enc_ckpt

    # Inspect Expert World Model (MUST reference formal encoder path, NOT a staging path!)
    wm_p = ckpts["wm"]
    if wm_p.is_file():
        wm_ckpt = torch.load(wm_p, map_location="cpu", weights_only=False)
        enc_ref = wm_ckpt.get("encoder_ckpt")
        details["wm"].update(
            {
                "epoch": wm_ckpt.get("epoch"),
                "tag": wm_ckpt.get("tag"),
                "encoder_ckpt": enc_ref,
                "best_val_mse": wm_ckpt.get("best_val_mse"),
            }
        )
        if wm_ckpt.get("tag") != f"libero_10_task{tid}_stage_dp":
            errors.append(f"WM tag mismatch: {wm_ckpt.get('tag')}")
        # best.pt is selected during training. The completed run may have peaked before epoch 120.
        if not 1 <= int(wm_ckpt.get("epoch", 0)) <= 120 or wm_ckpt.get("encoder_source") != "stage_dp":
            errors.append("Invalid WM epoch or encoder source")
        if not enc_ref:
            errors.append("WM checkpoint missing encoder_ckpt provenance")
        else:
            ref_resolved = Path(enc_ref).resolve()
            formal_resolved = enc_p.resolve()
            details["wm"]["encoder_path_matches_formal"] = bool(ref_resolved == formal_resolved)
            if ref_resolved != formal_resolved:
                errors.append(
                    f"WM references non-formal encoder path (possible staging path!): {ref_resolved} != {formal_resolved}"
                )

    return {
        "task": task,
        "model_root": str(model_root),
        "ready": len(errors) == 0,
        "errors": errors,
        "models": details,
    }


# ---------------------------------------------------------------------------
# 2. Event Funnel & Stage Verifiers
# ---------------------------------------------------------------------------


def compute_c1_event_funnel(pert_rows: Sequence[dict], clean_rows: Sequence[dict]) -> dict:
    """Compute the exact Section 4 event funnel from loaded C1 run rows (no zero-imputation)."""
    n_pert = len(pert_rows)
    n_clean = len(clean_rows)

    actual_slip = sum(int(r["continued"].get("actual_perturbation_step", -1)) >= 0 for r in pert_rows)
    triggered = 0
    post_ov = 0
    in_ov = 0
    early_pre = 0
    no_alarm = 0
    valid_k8_post_ov = 0
    valid_k8_all_alarm = 0
    incomplete_k8_branches_post_ov = 0
    incomplete_k8_branches_all_alarm = 0

    for r in pert_rows:
        st = classify_fork_stratum(r, is_clean=False)
        if st == "no_fork":
            no_alarm += 1
            continue
        triggered += 1
        n_valid_k8 = int(np.isfinite(r["data"]["div12_target8"]).all(axis=1).sum())
        n_inc = 12 - n_valid_k8
        incomplete_k8_branches_all_alarm += n_inc
        if n_valid_k8 >= 2:
            valid_k8_all_alarm += 1
        if st == "main_post_override":
            post_ov += 1
            incomplete_k8_branches_post_ov += n_inc
            if n_valid_k8 >= 2:
                valid_k8_post_ov += 1
        elif st == "in_override":
            in_ov += 1
        elif st == "early_pre_onset":
            early_pre += 1

    clean_alarms = sum(r.get("intervention") is not None for r in clean_rows)
    clean_fifo_ok = sum(int(r["continued"]["success"]) for r in clean_rows)
    pert_fifo_ok = sum(int(r["continued"]["success"]) for r in pert_rows)

    return {
        "perturbed": {
            "total_episodes": n_pert,
            "fifo_successes": pert_fifo_ok,
            "actual_slip": actual_slip,
            "alarm_triggered": triggered,
            "no_alarm": no_alarm,
            "post_override": post_ov,
            "in_override": in_ov,
            "early_pre_onset": early_pre,
            "valid_k8_ge2_post_override": valid_k8_post_ov,
            "valid_k8_ge2_all_alarm": valid_k8_all_alarm,
            "incomplete_k8_branches_post_override": incomplete_k8_branches_post_ov,
            "incomplete_k8_branches_all_alarm": incomplete_k8_branches_all_alarm,
        },
        "clean": {
            "total_episodes": n_clean,
            "fifo_successes": clean_fifo_ok,
            "false_alarms": clean_alarms,
        },
    }


def verify_calibration_artifact(task: str, model_root: Path) -> dict:
    cal_p = model_root / "calibration.json"
    require(cal_p.is_file(), f"Missing calibration.json: {cal_p}")
    cal = read_json(cal_p)
    weights = frozen_weights(task, model_root)
    from recovery.c1_experiments import calibration_record, source_hash

    require(
        calibration_record(task, cal["records"], weights, source_hash()) == cal,
        "Calibration records or protocol changed",
    )
    require(cal.get("task") == task and cal.get("ids") == list(range(25)), "Invalid calibration task or IDs")
    require(cal.get("weights") == weights, "Calibration weights mismatch")
    require(
        int(cal.get("usable_slip", 0)) > 0 and float(cal.get("threshold", 0.0)) > 0.0,
        "No usable slip events or invalid threshold",
    )
    return {
        "task": task,
        "calibration_path": str(cal_p),
        "calibration_sha": file_sha256(cal_p),
        "threshold": float(cal["threshold"]),
        "usable_slip": int(cal["usable_slip"]),
        "clean_success": int(cal["clean_success"]),
        "clean_alarm": int(cal["clean_alarm"]),
        "recipe": cal.get("recipe"),
    }


def write_history_audit_record(
    task: str,
    c1_base: Path,
    c2_base: Path,
    test_exposed: bool,
    review_note: str,
    scan_roots: Sequence[Path],
    allow_post_collect_review: bool = False,
) -> Path:
    """Write immutable, schema-verified `p1_history/{task}.json` after calibration."""
    require(task in P1_TASKS, f"Unsupported P1 task: {task}")
    require(isinstance(test_exposed, bool), "test_exposed must be a boolean")
    require(
        isinstance(review_note, str) and len(review_note.strip()) >= 8,
        "Provide a concrete non-empty --review_note",
    )

    model_root = c1_base / "models" / task
    readiness = check_task_models_ready(task, model_root)
    require(readiness["ready"], f"Models not ready for {task}: {readiness['errors']}")
    cal_info = verify_calibration_artifact(task, model_root)

    run_dir = c1_base / "runs" / f"{task}_slip"
    run_preexisted = run_dir.exists() and any(run_dir.iterdir())
    require(not run_preexisted or test_exposed, "Retrospective review cannot certify independent holdout")
    if run_preexisted and not allow_post_collect_review:
        raise ValueError(
            f"C1 test episodes already exist at {run_dir}! History review must occur BEFORE test collection "
            "(pass --allow_post_collect_review only if explicitly documenting a retrospective review)."
        )

    out_path = c2_base / "p1_history" / f"{task}.json"
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing history audit: {out_path}")

    hits = scan_historical_clues(task, scan_roots, exclude_subpaths=[c1_base, c2_base])
    dp_d = readiness["models"]["dp"]
    evidence_str = (
        f"Reviewed {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} | "
        f"baseline_dp_eval=0..{dp_d['eval_episodes'] - 1} (final 0..{dp_d['final_eval_episodes'] - 1}) | "
        f"calibration=0..24 (usable_slip={cal_info['usable_slip']}, tau={cal_info['threshold']}) | "
        f"historical_file_hits={len(hits)} | c1_test_preexisted={run_preexisted} | "
        f"reviewer_note: {review_note.strip()}"
    )

    payload = {
        "task": task,
        "calibration_sha": cal_info["calibration_sha"],
        "test_exposed": bool(test_exposed),
        "evidence": evidence_str,
        "reviewed_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_eval_counts": [dp_d["eval_episodes"], dp_d["final_eval_episodes"]],
        "historical_file_hits": hits,
        "c1_test_preexisted": run_preexisted,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, payload)

    # Immediately cross-verify using c2_eval.exposure_audit to guarantee 100% schema compatibility
    verified = exposure_audit(
        task,
        cal_info["calibration_sha"],
        (dp_d["eval_episodes"], dp_d["final_eval_episodes"]),
        out_path.parent,
    )
    require(
        verified["status"] in ("reviewed_unexposed", "replication"), f"Unexpected exposure status: {verified}"
    )
    return out_path


# ---------------------------------------------------------------------------
# 3. Pre-Registered Section 4 C1 Replication Gate & Unified P1 Summary
# ---------------------------------------------------------------------------


def verify_history(task, c1_base, c2_base):
    cal = verify_calibration_artifact(task, c1_base / "models" / task)
    d = c2_base / "p1_history"
    record = read_json(d / f"{task}.json")
    require(
        record.get("baseline_eval_counts") == [20, 25]
        and (record.get("c1_test_preexisted") is False or record.get("test_exposed") is True),
        "Invalid pre-collection history review",
    )
    audit = exposure_audit(task, cal["calibration_sha"], (20, 25), d)
    require(audit["status"] in ("replication", "reviewed_unexposed"), "Missing history audit")
    return audit


def verify_cache(task, c2_base, weights):
    path = c2_base / "p1_cache" / task / "post_slip_rollouts.npz"
    segs, meta = checked_cache(path, task, weights)
    ids = sorted({int(s["seed"]) for s in segs})
    rows = meta["seed_records"]
    by_seed = {r["seed"]: r for r in rows if r["collected"]}
    require(
        meta["seed_bounds"] == [0, 25]
        and meta["target_slips"] == 20
        and meta["n_branches"] == 4
        and meta["post_steps"] == 32
        and meta["n_segments"] == len(segs)
        and 2 <= len(ids) == meta["collected_slips"] <= 20
        and sorted(by_seed) == ids
        and [r["seed"] for r in rows] == list(range(len(rows)))
        and len(rows) <= 25
        and (len(rows) == 25 or len(ids) == 20),
        "Wrong or partial P1 collection",
    )
    for i in ids:
        r = by_seed[i]
        lengths = [len(s["action"]) for s in segs if s["seed"] == i]
        require(
            r["n_branches"] == len(lengths)
            and r["branch_lengths"] == lengths
            and r["onset_step"] >= 0
            and r["fork_step"] == r["onset_step"] + 8,
            "Incorrect P1 fork ledger",
        )
    return segs, meta


def verify_training(task, c2_base, weights):
    from recovery import c2_train_collect

    segs, meta = verify_cache(task, c2_base, weights)
    tdir = c2_base / "p1_ckpts" / task
    manifest = read_json(tdir / "training.json")
    require(
        manifest["trainer"] == file_sha256(c2_train_collect.__file__)
        and manifest["post_slip"] == meta["cache_sha256"]
        and manifest["normal_explore"] is None
        and manifest["budget"] is None,
        "Stale training configuration or cache",
    )
    out = []
    for seed in (42, 123, 456):
        paths = {a: tdir / f"seed_{seed}" / f"{a}.pt" for a in ("expert", "post_slip")}
        metas = {a: torch.load(path, map_location="cpu", weights_only=False) for a, path in paths.items()}
        prov = verify_matched_arm_metas(task, seed, metas)
        require(prov["ood_seeds"] == sorted({int(s["seed"]) for s in segs}), "Seed manifest mismatch")
        out.append(check_pair_files(task, paths, prov, metas, "p1", weights))
    return out


def validate_reports(c1_base, c2_base, c1_sum, c2_rep):
    # Rebuild the oracle table from the same C1 cohort and bind C2 to the actual caches and weights.
    expected = c1_report([c1_base / "runs" / f"{t}_slip" for t in P1_TASKS])
    require(c1_sum == json.loads(json.dumps(expected)), "C1 summary differs from paired raw results")
    require(
        c2_rep.get("phase") == "p1"
        and c2_rep.get("protocol") == "c2_eval_p1_v2"
        and sorted(c2_rep["tasks"]) == list(P1_TASKS),
        "Wrong C2 cohort",
    )
    independent = True
    main = c2_rep["contrasts"]["post_slip_vs_expert"]["perturbed__main_post_override"]
    rel, fac = [main["div12_exo_k8_" + k] for k in ("rel_diff_mse", "factual_mse")]
    factual, r2 = {}, {}
    for task in P1_TASKS:
        audit = verify_history(task, c1_base, c2_base)
        require(audit == c2_rep["exposure_audit"][task], "Stale history audit")
        independent &= audit["status"] == "reviewed_unexposed"
        cfg = read_json(c1_base / "runs" / f"{task}_slip" / "config.json")
        compat = c2_rep["compatibility_audits"][task]
        require(
            compat["verified"]
            and all(
                compat[k] == cfg[k]
                for k in ("protocol", "renderer", "weights", "source_sha", "calibration_sha")
            ),
            "Wrong C2 model or run",
        )
        prov = verify_training(task, c2_base, cfg["weights"])
        require(prov == c2_rep["matched_training_provenance"][task], "C2 training provenance changed")
        seeds = c2_rep["per_task_per_seed"][task]
        require(
            set(seeds) == {"42", "123", "456"}
            and all(set(a) == {"expert", "post_slip"} for a in seeds.values()),
            "Missing P1 arm or seed",
        )
        for a in seeds.values():
            for ev in a.values():
                require(
                    all(
                        ev[k]["downstream_global_5nn_exo_k8"]["n_episodes"] == 25
                        for k in ("perturbed", "clean")
                    ),
                    "Incomplete Top-1 cohort",
                )
        stats = [
            seeds[str(seed)]["post_slip"]["perturbed"]["strata"]["main_post_override"]["dynamics"]["div12"][
                "k8"
            ]["exo"]
            for seed in (42, 123, 456)
        ]
        factual[task] = bool(
            np.mean([x["factual_mse"] for x in stats]) < np.mean([x["all_mismatch_mse"] for x in stats])
        )
        vals = [x["pooled_ratio_rel_diff_r2"] for x in stats]
        r2[task] = float(np.mean(vals)) if None not in vals else None
        for b in (rel, fac):
            require(
                b["n_boot"] == 10000 and b["per_task"][task]["n_training_seeds"] == 3,
                "Wrong bootstrap cohort",
            )
    gate = evaluate_c2_decision_gate(rel, fac, factual, r2)
    gate.update(primary_contrast="post_slip_vs_expert", confirmatory=independent)
    require(
        gate == c2_rep["decision_gate"]
        and c2_rep["cohort_type"] == ("independent_new" if independent else "replication"),
        "Decision or independence mismatch",
    )


def evaluate_p1_c1_gate(c1_summary: dict, tasks: Sequence[str] = P1_TASKS) -> dict:
    """Evaluate Section 4 pre-registered C1 coverage replication standard on LIBERO-5 + LIBERO-9."""
    require(
        c1_summary.get("independent_pair_complete") is True, "C1 summary is not a complete independent pair"
    )
    per_task = {}
    for t in tasks:
        p = c1_summary["tasks"][t]["perturbed"]
        pri = p["primary"]
        per_task[t] = {
            "n": p["n"],
            "triggers": p["triggers"],
            "fifo": p["successes"]["FIFO"],
            "dp12": p["successes"]["dp12"],
            "div12": p["successes"]["div12"],
            "wins": pri["wins"],
            "losses": pri["losses"],
            "delta_pp": round(float(pri["delta_pp"]), 3),
            "mcnemar_exact_p": round(float(pri["mcnemar_exact_p"]), 6),
        }
    pooled_p = c1_summary["pooled"]["perturbed"]
    pooled_pri = pooled_p["primary"]

    require(
        set(tasks) == set(P1_TASKS)
        and set(c1_summary["tasks"]) == set(tasks)
        and pooled_p["n"] == 50
        and all(v["n"] == 25 for v in per_task.values()),
        "C1 gate requires the full 25+25 cohort",
    )
    both_positive = all(per_task[t]["delta_pp"] > 0.0 for t in tasks)
    pooled_positive = float(pooled_pri["delta_pp"]) > 0.0
    pooled_sig = float(pooled_pri["mcnemar_exact_p"]) < 0.05

    if both_positive and pooled_sig:
        verdict = "STRONG_REPLICATION"
        claim_scope = "both_tasks_positive_and_pooled_mcnemar_p_lt_0.05"
    elif pooled_positive and all(per_task[t]["delta_pp"] >= 0.0 for t in tasks):
        verdict = "DIRECTIONAL_EVIDENCE_ONLY"
        claim_scope = "pooled_gain_without_both_positive_and_significant_pool"
    else:
        verdict = "NOT_SUPPORTED"
        claim_scope = "c1_coverage_gain_not_replicated"

    return {
        "verdict": verdict,
        "claim_scope": claim_scope,
        "criteria": {
            "both_tasks_delta_gt_0": both_positive,
            "pooled_delta_gt_0": pooled_positive,
            "pooled_delta_ge_15pp_descriptive": float(pooled_pri["delta_pp"]) >= 15,
            "pooled_mcnemar_p_lt_0.05": pooled_sig,
        },
        "per_task": per_task,
        "pooled": {
            "n": pooled_p["n"],
            "triggers": pooled_p["triggers"],
            "fifo": pooled_p["successes"]["FIFO"],
            "dp12": pooled_p["successes"]["dp12"],
            "div12": pooled_p["successes"]["div12"],
            "wins": pooled_pri["wins"],
            "losses": pooled_pri["losses"],
            "delta_pp": round(float(pooled_pri["delta_pp"]), 3),
            "mcnemar_exact_p": round(float(pooled_pri["mcnemar_exact_p"]), 6),
        },
    }


def build_p1_final_summary(
    c1_base: Path,
    c2_base: Path,
    out_dir: Path,
    job_ids: Optional[Dict[str, str]] = None,
) -> dict:
    """Assemble the complete Section 4 unified P1 summary from frozen C1 + C2 reports."""
    c1_sum_p = c1_base / "summary_libero5_slip-libero9_slip.json"
    c2_rep_p = c2_base / "p1_eval" / "c2_p1_report.json"
    require(c1_sum_p.is_file(), f"Missing C1 summary: {c1_sum_p}")
    require(c2_rep_p.is_file(), f"Missing C2 P1 report: {c2_rep_p}")

    c1_sum = read_json(c1_sum_p)
    c2_rep = read_json(c2_rep_p)
    require(set(c2_rep.get("tasks", [])) == set(P1_TASKS), "C2 report does not cover libero5 + libero9")

    validate_reports(c1_base, c2_base, c1_sum, c2_rep)
    c1_gate = evaluate_p1_c1_gate(c1_sum, P1_TASKS)
    c2_gate = c2_rep["decision_gate"]

    # Compute exact event funnels & collect provenance across both tasks
    funnels: Dict[str, dict] = {}
    calibrations: Dict[str, dict] = {}
    c2_caches: Dict[str, dict] = {}
    for t in P1_TASKS:
        run_dir = c1_base / "runs" / f"{t}_slip"
        _, pert_rows, clean_rows, _ = load_c1_run_for_c2(run_dir)
        funnels[t] = compute_c1_event_funnel(pert_rows, clean_rows)
        n = funnels[t]["perturbed"]["valid_k8_ge2_post_override"]
        primary = c2_rep["contrasts"]["post_slip_vs_expert"]["perturbed__main_post_override"]
        require(
            n > 0
            and all(
                primary["div12_exo_k8_" + key]["per_task"][t]["n_initial_states"] == n
                for key in ("rel_diff_mse", "factual_mse")
            ),
            "C2 primary fork count mismatch",
        )
        calibrations[t] = verify_calibration_artifact(t, c1_base / "models" / t)
        meta_p = c2_base / "p1_cache" / t / "post_slip_rollouts.meta.json"
        if meta_p.is_file():
            m = read_json(meta_p)
            c2_caches[t] = {
                "collected_slips": m.get("collected_slips"),
                "n_segments": m.get("n_segments"),
                "cache_sha256": m.get("cache_sha256"),
                "excluded_seeds": [
                    {"seed": rec["seed"], "reason": rec.get("reason")}
                    for rec in m.get("seed_records", [])
                    if not rec.get("collected")
                ],
            }

    # Pooled event funnel
    pooled_funnel = {
        "perturbed": {
            k: sum(funnels[t]["perturbed"][k] for t in P1_TASKS) for k in funnels[P1_TASKS[0]]["perturbed"]
        },
        "clean": {k: sum(funnels[t]["clean"][k] for t in P1_TASKS) for k in funnels[P1_TASKS[0]]["clean"]},
    }

    summary = {
        "protocol": "p1_unified_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tasks": list(P1_TASKS),
        "cohort_type": c2_rep.get("cohort_type"),
        "confirmatory": bool(c2_gate.get("confirmatory", False)),
        "exposure_audit": c2_rep.get("exposure_audit"),
        "c1_coverage_gate": c1_gate,
        "c2_dynamics_gate": c2_gate,
        "event_funnels": {**funnels, "pooled": pooled_funnel},
        "calibrations": calibrations,
        "c2_dev_caches": c2_caches,
        "c1_supplementary": {
            "budgets_pooled": c1_sum["pooled"]["perturbed"].get("budgets"),
            "uniform_subset_expected_sr_pooled": c1_sum["pooled"]["perturbed"].get(
                "uniform_subset_expected_success_rate"
            ),
            "families_pooled": c1_sum["pooled"]["perturbed"].get("families"),
            "mechanism_pooled": c1_sum["pooled"]["perturbed"].get("mechanism"),
            "clean_pooled": {
                "n": c1_sum["pooled"]["clean"]["n"],
                "triggers": c1_sum["pooled"]["clean"]["triggers"],
                "successes": c1_sum["pooled"]["clean"]["successes"],
            },
        },
        "downstream_by_task_seed": {
            t: {
                s: {
                    a: {k: v[k]["downstream_global_5nn_exo_k8"] for k in ("perturbed", "clean")}
                    for a, v in arms.items()
                }
                for s, arms in seeds.items()
            }
            for t, seeds in c2_rep["per_task_per_seed"].items()
        },
        "c2_primary_contrast": c2_rep["contrasts"].get("post_slip_vs_expert", {}),
        "inputs_sha256": {
            "c1_summary": file_sha256(c1_sum_p),
            "c2_report": file_sha256(c2_rep_p),
        },
        "job_ids": job_ids or {},
    }

    # Format concise Markdown summary covering every Section 4 table
    def pct(x):
        return "N/A" if x is None else f"{x:+.2f}%"

    md = [
        f"# P1 独立验证汇总报告（LIBERO-5 & LIBERO-9｜`{summary['cohort_type']}`）",
        "",
        f"- **历史暴露审查状态**：`{summary['cohort_type']}`（`confirmatory={summary['confirmatory']}`）",
        f"- **C1 候选覆盖判定**：`{c1_gate['verdict']}`（`{c1_gate['claim_scope']}`）",
        f"- **C2 动作后果判定**：`{c2_gate['verdict']}`（`{c2_gate['claim_scope']}`）",
        "",
        "## 1. C1 候选覆盖主表（Slip 全部 25 回合/任务，Diverse-12+FIFO vs DP-12+FIFO）",
        "| Task | N | Triggers | FIFO | DP-12+FIFO | Diverse-12+FIFO | Wins/Losses | Δ (pp) | Exact McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in P1_TASKS:
        v = c1_gate["per_task"][t]
        md.append(
            f"| {t} | {v['n']} | {v['triggers']} | {v['fifo']} | {v['dp12']} | {v['div12']} | "
            f"{v['wins']}/{v['losses']} | {v['delta_pp']:+.2f} | {v['mcnemar_exact_p']:.4f} |"
        )
    vp = c1_gate["pooled"]
    md.append(
        f"| **Pooled** | {vp['n']} | {vp['triggers']} | {vp['fifo']} | {vp['dp12']} | {vp['div12']} | "
        f"{vp['wins']}/{vp['losses']} | **{vp['delta_pp']:+.2f}** | **{vp['mcnemar_exact_p']:.4f}** |"
    )

    md.extend(
        [
            "",
            "## 2. 事件漏斗表（总回合 → 实际滑落 → 触发 → 覆盖期内外 → 有效 K8 ≥ 2）",
            "| Task | Total | Actual Slip | Alarm | Post-Ov | In-Ov | Early | No-Alarm | Valid K8 (Post-Ov) | Incomplete K8 Br (Post-Ov) | Clean Alarms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label in (*P1_TASKS, "pooled"):
        f_p = summary["event_funnels"][label]["perturbed"]
        f_c = summary["event_funnels"][label]["clean"]
        md.append(
            f"| {label} | {f_p['total_episodes']} | {f_p['actual_slip']} | {f_p['alarm_triggered']} | "
            f"{f_p['post_override']} | {f_p['in_override']} | {f_p['early_pre_onset']} | {f_p['no_alarm']} | "
            f"{f_p['valid_k8_ge2_post_override']} | {f_p['incomplete_k8_branches_post_override']} | {f_c['false_alarms']}/{f_c['total_episodes']} |"
        )

    rel_b = (
        summary["c2_primary_contrast"]
        .get("perturbed__main_post_override", {})
        .get("div12_exo_k8_rel_diff_mse")
    )
    fac_b = (
        summary["c2_primary_contrast"]
        .get("perturbed__main_post_override", {})
        .get("div12_exo_k8_factual_mse")
    )
    if rel_b and fac_b:
        md.extend(
            [
                "",
                "## 3. C2 动作后果预测主表（Post-Override，Diverse-12，Exo K8，3 种子均值 + 10,000 次分层配对 Bootstrap）",
                "| Task | N_forks | RelDiff MSE (Expert → Post-Slip) | Δ & 95% CI | Rel Reduction | Single-Action MSE (Expert → Post-Slip) |",
                "|---|---:|---|---|---:|---|",
            ]
        )
        for t in P1_TASKS:
            rt = rel_b["per_task"][t]
            ft = fac_b["per_task"][t]
            md.append(
                f"| {t} | {rt['n_initial_states']} | {rt['mean_a']:.4f} → {rt['mean_b']:.4f} | "
                f"{rt['diff_b_minus_a']:+.4f} {rt['diff_ci95']} | {pct(rt['rel_reduction_pct'])} | "
                f"{ft['mean_a']:.4f} → {ft['mean_b']:.4f} |"
            )
        eq = rel_b["equal_task_weighted"]
        eqf = fac_b["equal_task_weighted"]
        md.append(
            f"| **Equal-Task Mean** | {eq['total_initial_states']} | {eq['mean_a']:.4f} → {eq['mean_b']:.4f} | "
            f"{eq['diff_b_minus_a']:+.4f} {eq['diff_ci95']} | **{pct(eq['rel_reduction_pct'])}** | "
            f"{eqf['mean_a']:.4f} → {eqf['mean_b']:.4f} |"
        )

    md.extend(
        [
            "",
            "## 4. 下游在线选择独立汇报（固定全局 5NN 13-way；不从覆盖上限或 MSE 推导）",
            "| Task | Train Seed | Arm | Slip Top-1 / N | Clean Top-1 / N | Mixed Forks (Post-Ov) | Pair Acc (Post-Ov) |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for t in P1_TASKS:
        for s_str, by_arm in sorted(c2_rep["per_task_per_seed"][t].items(), key=lambda x: int(x[0])):
            for arm, ev in by_arm.items():
                dp = ev["perturbed"]["downstream_global_5nn_exo_k8"]
                dc = ev["clean"]["downstream_global_5nn_exo_k8"]
                md.append(
                    f"| {t} | {s_str} | {arm} | {dp['top1_13way_successes']}/{dp['n_episodes']} | "
                    f"{dc['top1_13way_successes']}/{dc['n_episodes']} | {dp['n_mixed_forks_main_post_override']} | "
                    f"{dp['pair_acc_12_main_post_override']} |"
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "p1_final_summary.json"
    mp = out_dir / "p1_final_summary.md"
    if jp.exists() or mp.exists():
        raise FileExistsError(f"Refusing to overwrite existing P1 final summary in {out_dir}")
    write_json(jp, summary)
    publish(mp, "\n".join(md) + "\n")
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoints
# ---------------------------------------------------------------------------


def cmd_check_ready(args) -> None:
    c1_base = ROOT / "results/c1_suite" / args.c1_tag
    c2_base = ROOT / "results/c2_suite" / args.c2_tag
    scan_roots = [
        ROOT / "results",
        ROOT / "logs",
        *map(Path, filter(None, os.getenv("RECAL_HISTORY_DIRS", "").split(os.pathsep))),
    ]
    out = {"c1_tag": args.c1_tag, "c2_tag": args.c2_tag, "tasks": {}}

    for task in args.tasks:
        mroot = c1_base / "models" / task
        m_chk = check_task_models_ready(task, mroot)
        cal_p = mroot / "calibration.json"
        hist_p = c2_base / "p1_history" / f"{task}.json"
        c1_run = c1_base / "runs" / f"{task}_slip"
        c2_cache = c2_base / "p1_cache" / task / "post_slip_rollouts.npz"
        c2_train = c2_base / "p1_ckpts" / task / "training.json"
        clues = scan_historical_clues(task, scan_roots, exclude_subpaths=[c1_base, c2_base])

        st = {
            "models_ready": m_chk["ready"],
            "model_errors": m_chk["errors"],
            "models": m_chk["models"],
            "calibration_exists": cal_p.is_file(),
            "history_audit_exists": hist_p.is_file(),
            "c1_collect_started": c1_run.exists() and any(c1_run.glob("*_*.json")),
            "c2_collect_done": c2_cache.is_file() and c2_cache.with_suffix(".meta.json").is_file(),
            "c2_train_manifest_exists": c2_train.is_file(),
            "historical_file_clues": clues,
        }
        if not m_chk["ready"]:
            st["next_action"] = f"Wait/finish prerequisite training for {task} ({m_chk['errors']})"
        elif not cal_p.is_file():
            st["next_action"] = f"Check Slurm, then submit_calibrate {task} {args.c1_tag} {args.c2_tag}"
        elif not hist_p.is_file():
            st["next_action"] = "Review historical records and bind the review to calibration before testing."
        else:
            verify_history(task, c1_base, c2_base)
            st["c1_records"] = len(list(c1_run.glob("*_*.json")))
            st["c2_complete_pairs"] = sum(
                (c2_train.parent / f"seed_{s}" / "pair.json").is_file() for s in (42, 123, 456)
            )
            st["next_action"] = "Check queued jobs and verify artifacts before submitting missing stages."
        out["tasks"][task] = st

    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_write_history(args) -> None:
    c1_base = ROOT / "results/c1_suite" / args.c1_tag
    c2_base = ROOT / "results/c2_suite" / args.c2_tag
    scan_roots = [
        ROOT / "results",
        ROOT / "logs",
        *map(Path, filter(None, os.getenv("RECAL_HISTORY_DIRS", "").split(os.pathsep))),
    ]
    exposed = args.test_exposed.lower() == "true"
    p = write_history_audit_record(
        args.task,
        c1_base,
        c2_base,
        test_exposed=exposed,
        review_note=args.review_note,
        scan_roots=scan_roots,
        allow_post_collect_review=args.allow_post_collect_review,
    )
    print(f"[P1-History] Verified & written -> {p}", flush=True)


def cmd_verify_stage(args) -> None:
    c1_base = ROOT / "results/c1_suite" / args.c1_tag
    c2_base = ROOT / "results/c2_suite" / args.c2_tag
    task = args.task
    mroot = c1_base / "models" / task

    if args.stage == "models":
        info = check_task_models_ready(task, mroot)
        require(info["ready"], str(info["errors"]))
        print(json.dumps(info, indent=2))
        return
    if args.stage == "history":
        print(json.dumps(verify_history(task, c1_base, c2_base), indent=2))
        return
    if args.stage == "calibration":
        info = verify_calibration_artifact(task, mroot)
        print(json.dumps(info, indent=2))
    elif args.stage == "c1_collect":
        run_dir = c1_base / "runs" / f"{task}_slip"
        cfg, pert_rows, clean_rows, _ = load_c1_run_for_c2(run_dir)
        from recal_dp.models.forward_world_model import load_world_model

        verify_history(task, c1_base, c2_base)
        require(cfg["task"] == task, "Mismatched C1 task")
        detector, _ = load_world_model(str(resolve_task_checkpoints(task, mroot)["wm"]), torch.device("cpu"))
        for row in pert_rows + clean_rows:
            if "data" in row:
                check_arrays(row["data"], detector)
        funnel = compute_c1_event_funnel(pert_rows, clean_rows)
        print(
            json.dumps(
                {
                    "task": task,
                    "protocol": cfg["protocol"],
                    "n_slip": len(pert_rows),
                    "n_clean": len(clean_rows),
                    "funnel": funnel,
                },
                indent=2,
            )
        )
    elif args.stage == "c2_collect":
        weights = frozen_weights(task, mroot)
        cache_p = c2_base / "p1_cache" / task / "post_slip_rollouts.npz"
        segs, meta = verify_cache(task, c2_base, weights)
        uniq_seeds = sorted({int(s["seed"]) for s in segs})
        require(
            len(uniq_seeds) >= 2,
            f"Need >=2 valid slip initial states for train/val split, got {len(uniq_seeds)}",
        )
        max_h = 8
        n_win = sum(max(0, len(s["action"]) - max_h - 1) for s in segs)
        print(
            json.dumps(
                {
                    "task": task,
                    "cache": str(cache_p),
                    "cache_sha256": file_sha256(cache_p),
                    "n_valid_seeds": len(uniq_seeds),
                    "valid_seeds": uniq_seeds,
                    "n_segments": len(segs),
                    "n_k8_windows": n_win,
                    "excluded": [r for r in meta.get("seed_records", []) if not r.get("collected")],
                },
                indent=2,
            )
        )
    elif args.stage == "c2_train":
        weights = frozen_weights(task, mroot)
        print(json.dumps(verify_training(task, c2_base, weights), indent=2))


def cmd_summarize_p1(args) -> None:
    c1_base = ROOT / "results/c1_suite" / args.c1_tag
    c2_base = ROOT / "results/c2_suite" / args.c2_tag
    out_dir = args.out_dir or (c2_base / "p1_summary")
    jmap = {}
    for item in args.job_ids:
        k, v = item.split("=", 1)
        jmap[k] = v
    summ = build_p1_final_summary(c1_base, c2_base, out_dir, job_ids=jmap)
    print(
        f"[P1-Summary] cohort={summ['cohort_type']} | C1={summ['c1_coverage_gate']['verdict']} | "
        f"C2={summ['c2_dynamics_gate']['verdict']} -> {out_dir / 'p1_final_summary.md'}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="P1 Workflow Gatekeeper, History Audit, Verifier & Unified Summary"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("check_ready")
    pr.add_argument("--tasks", nargs="+", choices=P1_TASKS, default=list(P1_TASKS))
    pr.add_argument("--c1_tag", default="independent01")
    pr.add_argument("--c2_tag", default="c2_ind01")

    ph = sub.add_parser("write_history")
    ph.add_argument("task", choices=P1_TASKS)
    ph.add_argument("--c1_tag", default="independent01")
    ph.add_argument("--c2_tag", default="c2_ind01")
    ph.add_argument("--test_exposed", choices=("true", "false"), required=True)
    ph.add_argument("--review_note", type=str, required=True)
    ph.add_argument("--allow_post_collect_review", action="store_true")

    pv = sub.add_parser("verify_stage")
    pv.add_argument(
        "stage", choices=("models", "history", "calibration", "c1_collect", "c2_collect", "c2_train")
    )
    pv.add_argument("task", choices=P1_TASKS)
    pv.add_argument("--c1_tag", default="independent01")
    pv.add_argument("--c2_tag", default="c2_ind01")

    ps = sub.add_parser("summarize_p1")
    ps.add_argument("--c1_tag", default="independent01")
    ps.add_argument("--c2_tag", default="c2_ind01")
    ps.add_argument("--out_dir", type=Path, default=None)
    ps.add_argument("--job_ids", nargs="*", default=[], help="Optional key=jobid provenance tags")

    args = p.parse_args()
    valid_tag(args.c1_tag)
    valid_tag(args.c2_tag)
    if args.cmd == "check_ready":
        cmd_check_ready(args)
    elif args.cmd == "write_history":
        cmd_write_history(args)
    elif args.cmd == "verify_stage":
        cmd_verify_stage(args)
    else:
        cmd_summarize_p1(args)


if __name__ == "__main__":
    main()
