"""C2 Unified Offline Evaluator (P0-A, P0-B, P0-C, and P1).

Pure offline evaluation on frozen C1 OSMesa runs (`c1_fresh_v2`).
ZERO new simulation. Never modifies existing C1 configs, manifests, or checkpoints.
Never uses test success rate to select prediction checkpoints.

Subcommands:
  - `p0a`        : Re-verify existing matched `stage2b_matched_1123329` pairs on
                   `results/c1_suite/dev01/runs/libero{2,3}_slip` (seed=42).
  - `multi_seed` : Evaluate multi-seed matched cohorts for P0-B (expert vs post_slip),
                   P0-C (expert vs post_slip vs normal_explore), or P1 (libero5, libero9).
                   Computes seed-averaged per-initial-state paired bootstrap CIs,
                   C1 subgroup & named-pair diagnostics, Clean side effects, and the
                   pre-registered Section 4 decision gate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from recal_dp.models.forward_world_model import load_world_model
from recovery.c2_metrics import (
    C1_SUBGROUPS,
    DEV_TASKS,
    HORIZONS,
    NAMED_PAIRS,
    NAMES,
    NEW_TASKS,
    PERTURBED_STRATA,
    aggregate_fork_dicts,
    classify_fork_stratum,
    compute_fork_dynamics_metrics,
    compute_subgroup_and_pair_diagnostics,
    evaluate_c2_decision_gate,
    exact_mcnemar,
    file_sha256,
    paired_seed_averaged_bootstrap,
    require,
    verify_matched_arm_metas,
    verify_run_and_model_compatibility,
)
from recovery.gate2_manifold import build_expert_bank, concordance, knn_distance, resolve_wm_path, save_json
from recovery.phase1_a1_action_sensitivity import predict_horizon_batch
from recovery.proposals import build_causal_fifo_proxy
from recovery.c1_metrics import load_group
from recovery.c2_train_collect import frozen_weights, locked, resolve_task_checkpoints
from recovery.stage2_eval import select_from_scores

ROOT = Path(__file__).resolve().parents[1]


def load_c1_run_for_c2(run_dir: Path):
    """Validate all paired C1 records, including the frozen P1 calibration."""
    cfg, groups = load_group(run_dir)
    require(
        cfg["modes"] == ["slip", "clean"]
        and cfg["seeds"] == list(range(25, 50))
        and cfg["max_wait"] == 8
        and cfg["nominal"] == 520,
        "Wrong C1 sampling protocol",
    )
    if cfg["task"] in DEV_TASKS:
        from recal_dp.eval_stage_correction import TASKS

        require(cfg["frozen_threshold"] == TASKS[cfg["task"]][2], "Detector threshold changed")
    first = None
    for rows in groups.values():
        for r in rows:
            r["baseline"] = int(r["continued"]["success"])
            if r["intervention"] is None:
                continue
            require(
                r["override_remaining"] == (max(0, r["onset"] + 8 - r["intervention"]) if r["onset"] >= 0 else 0),
                "Inconsistent intervention timing",
            )
            path = run_dir / f"{r['seed']}_{r['mode']}.npz"
            with np.load(path, allow_pickle=False) as z:
                r["data"] = {k: z[k] for k in z.files}
            if first is None:
                first = r["data"]
            for pool in ("dp12", "div12"):
                r["y_" + pool] = np.array([int(c["success"]) for c in r[pool + "_candidates"]])
    return cfg, groups["perturbed"], groups["clean"], first


def check_arrays(d, det_wm):
    dim = det_wm.exo_dim + det_wm.prop_dim
    for key, shape in (
        ("context", (2 * dim,)),
        ("pending", (8, 7)),
        ("dp12_actions", (12, 8, 7)),
        ("div12_actions", (12, 8, 7)),
    ):
        require(d[key].shape == shape and np.isfinite(d[key]).all(), f"Invalid {key}")
    require(np.array_equal(d["dp12_actions"][:2], d["div12_actions"][:2]), "Shared draws changed")
    for k in HORIZONS:
        sc = torch.cat([getattr(det_wm, f"d_exo_std_{k}"), getattr(det_wm, f"d_prop_std_{k}")]).cpu().numpy()
        require(np.array_equal(d[f"scale{k}"], sc) and (sc > 0).all(), f"Bad scale at K{k}")
        for pool in ("dp12", "div12"):
            y = d[f"{pool}_target{k}"]
            require(
                y.shape == (12, dim) and (np.isfinite(y).all(1) | np.isnan(y).all(1)).all(),
                f"Invalid {pool} target K{k}",
            )
        require(
            np.array_equal(d[f"dp12_target{k}"][:2], d[f"div12_target{k}"][:2], equal_nan=True),
            "Shared targets changed",
        )


def check_pair_files(task, paths, prov, metas, phase, weights):
    folder = paths["expert"].parent
    pair = json.loads((folder / "pair.json").read_text())
    hashes = {a: file_sha256(path) for a, path in paths.items()}
    require(prov["encoder_sha256"] == weights["encoder"], "Predictor encoder mismatch")
    if phase == "p0a":
        src = ROOT / f"results/gate_tests/gate3_ood_wm_{task}/post_slip_rollouts_v2.npz"
        require(
            pair["weights"] == {"clean": hashes["expert"], "ood": hashes["post_slip"]}
            and pair["source_sha256"] == file_sha256(src)
            and all(pair[k] == prov[k] for k in ("task", "epoch", "selection", "updates", "init_sha256")),
            "Historical weight, source or pair mismatch",
        )
    else:
        info = json.loads((folder.parent / "training.json").read_text())
        require(
            all(pair.get(k) == v for k, v in prov.items())
            and pair["weights"] == hashes
            and info["weights"] == weights
            and info["task"] == task
            and info["split_seed"] == 42
            and info["arms"] == sorted(paths)
            and info["post_slip"] == pair["post_slip_source_sha256"]
            and info["normal_explore"] == pair.get("normal_explore_source_sha256"),
            "Training manifest or checkpoint mismatch",
        )
        if phase == "p0c":
            require(
                pair["budget_balanced"]
                and info["budget"]["common_matched_seeds"] == prov["ood_seeds"]
                and info["post_slip"] != info["normal_explore"],
                "Unmatched exploration budgets",
            )
        for name, m in metas.items():
            if "reused_from" in pair:
                require(phase == "p0b" and prov["seed"] == 42, "Invalid historical reuse")
            else:
                key = "normal_explore" if name == "normal_explore" else "post_slip"
                require(m["extra_source_sha256"] == info[key], "Wrong training cache")
    return dict(
        prov,
        weights=hashes,
        post_slip_sha256=pair.get("source_sha256", pair.get("post_slip_source_sha256")),
        normal_explore_sha256=pair.get("normal_explore_source_sha256"),
    )


def build_expert_bank_from_root(
    task: str, det_wm, model_root: Path, device: torch.device
) -> Dict[str, torch.Tensor]:
    """Build clean expert bank using the task's frozen visual encoder (works for both DEV and P1 NEW tasks)."""
    if task not in NEW_TASKS:
        return build_expert_bank(task, det_wm, device)
    import triton  # noqa: F401
    from recal_dp.train_world_model import load_libero_visual_episodes, split_episodes

    tid = int(task[-1])
    enc_ckpt = str(model_root / f"checkpoints/visual_stage_dp_libero_10_task{tid}/latest.pt")
    eps, _, _, _ = load_libero_visual_episodes(
        ROOT, "libero_10", tid, "stage_dp", device, visual_ckpt_override=enc_ckpt
    )
    tr_eps, _ = split_episodes(eps, val_ratio=0.1, seed=42)
    exo = np.concatenate([e["exo"] for e in tr_eps], axis=0).astype(np.float32)
    prop = np.concatenate([e["prop"] for e in tr_eps], axis=0).astype(np.float32)
    if len(exo) > 20000:
        idx = np.random.default_rng(42).choice(len(exo), size=20000, replace=False)
        exo, prop = exo[idx], prop[idx]
    exo_n = (exo - det_wm.exo_mean.cpu().numpy()) / det_wm.exo_std.cpu().numpy()
    prop_n = (prop - det_wm.prop_mean.cpu().numpy()) / det_wm.prop_std.cpu().numpy()
    return {
        "exo": torch.from_numpy(exo_n).to(device),
        "prop": torch.from_numpy(prop_n).to(device),
        "joint": torch.from_numpy(np.concatenate([exo_n, prop_n], axis=-1)).to(device),
    }


def _slice_space(arr: np.ndarray, exo_dim: int, space: str) -> np.ndarray:
    if space == "exo":
        return arr[:, :exo_dim]
    if space == "prop":
        return arr[:, exo_dim:]
    return arr


@torch.no_grad()
def evaluate_one_model_on_rows(
    model,
    det_wm,
    bank: Dict[str, torch.Tensor],
    rows: List[dict],
    is_clean: bool,
    device: torch.device,
    k_nn: int = 5,
) -> dict:
    """Evaluate one predictor WM on all episodes of a single condition (`slip` or `clean`)."""
    exo_dim, prop_dim = det_wm.exo_dim, det_wm.prop_dim
    exo_mean = det_wm.exo_mean.cpu().numpy()
    exo_std = det_wm.exo_std.cpu().numpy()
    scale8 = torch.cat([det_wm.d_exo_std_8, det_wm.d_prop_std_8]).cpu().numpy()

    strata_names = ("clean_alarm",) if is_clean else PERTURBED_STRATA
    # Collect fork metrics by (stratum, pool, k, space)
    dyn_store: Dict[str, Dict[str, Dict[int, Dict[str, List[Tuple[int, dict]]]]]] = {
        st: {pool: {k: {sp: [] for sp in ("exo", "prop", "joint")} for k in HORIZONS} for pool in ("div12", "dp12")}
        for st in strata_names
    }
    incomplete_counts: Dict[str, Dict[str, Dict[int, dict]]] = {
        st: {
            pool: {k: {"n_forks_total": 0, "n_incomplete_branches": 0, "n_excluded_forks_lt2": 0} for k in HORIZONS}
            for pool in ("div12", "dp12")
        }
        for st in strata_names
    }
    subgroup_store: Dict[str, Dict[str, Dict[str, List[dict]]]] = {
        st: {sp: {g: [] for g in C1_SUBGROUPS} for sp in ("exo", "joint")} for st in strata_names
    }
    pair_store: Dict[str, Dict[str, Dict[str, List[dict]]]] = {
        st: {sp: {pn: [] for pn in NAMED_PAIRS} for sp in ("exo", "joint")} for st in strata_names
    }

    n_eps = len(rows)
    fifo_vec = np.array([int(r["baseline"]) for r in rows], dtype=np.int64)
    top1_13_vec = fifo_vec.copy()
    top1_12_vec = fifo_vec.copy()
    pair_accs_all: List[float] = []
    pair_accs_main: List[float] = []
    per_episode_details: List[dict] = []

    for idx, r in enumerate(rows):
        seed = int(r["seed"])
        st = classify_fork_stratum(r, is_clean=is_clean)
        ep_info = {
            "seed": seed,
            "stratum": st,
            "fork": st != "no_fork",
            "onset": int(r.get("onset", -1)),
            "intervention": r.get("intervention"),
            "override_remaining": r.get("override_remaining"),
            "fifo_success": int(r["baseline"]),
        }
        if st == "no_fork":
            ep_info["top1_13_success"] = int(r["baseline"])
            per_episode_details.append(ep_info)
            continue

        d = r["data"]
        ctx = d["context"]
        origin = ctx[exo_dim + prop_dim :]
        target_strata = (
            ("clean_alarm",) if is_clean else (("all_alarm", st) if st != "all_alarm" else ("all_alarm",))
        )

        # 1. Dynamics evaluation on div12 and dp12 across K in (1, 4, 8)
        for pool in ("div12", "dp12"):
            acts = d[f"{pool}_actions"]
            for k in HORIZONS:
                tgt = d[f"{pool}_target{k}"]
                valid_mask = np.isfinite(tgt).all(axis=1)
                n_inc = int((~valid_mask).sum())
                pred = predict_horizon_batch(model, ctx, acts, k=k, device=device)
                require(np.isfinite(pred).all(), "Nonfinite dynamics prediction")

                for t_st in target_strata:
                    incomplete_counts[t_st][pool][k]["n_forks_total"] += 1
                    incomplete_counts[t_st][pool][k]["n_incomplete_branches"] += n_inc
                    if int(valid_mask.sum()) < 2:
                        incomplete_counts[t_st][pool][k]["n_excluded_forks_lt2"] += 1

                for sp in ("exo", "prop", "joint"):
                    p_sp = _slice_space(pred, exo_dim, sp)
                    t_sp = _slice_space(tgt, exo_dim, sp)
                    fm = compute_fork_dynamics_metrics(p_sp, t_sp, valid_mask)
                    if fm is not None:
                        for t_st in target_strata:
                            dyn_store[t_st][pool][k][sp].append((seed, fm))
                        if pool == "div12" and k == 8 and sp == "exo":
                            ep_info["div12_exo_k8_rel_diff_mse"] = round(fm["rel_diff_mse"], 6)
                            ep_info["div12_exo_k8_factual_mse"] = round(fm["factual_mse"], 6)
                            ep_info["div12_exo_k8_n_valid"] = fm["n_valid_candidates"]

                    # C1 subgroup & named-pair diagnostics at K8 on div12
                    if pool == "div12" and k == 8 and sp in ("exo", "joint"):
                        diag = compute_subgroup_and_pair_diagnostics(p_sp, t_sp, valid_mask)
                        for t_st in target_strata:
                            for gname, gm in diag["subgroups"].items():
                                subgroup_store[t_st][sp][gname].append(gm)
                            for pname, pm in diag["named_pairs"].items():
                                pair_store[t_st][sp][pname].append(pm)

        # 2. Secondary downstream check: fixed global 5NN exo_k8 (13-way + 12-way Pair Accuracy)
        fifo_a8 = build_causal_fifo_proxy(d["pending"], r["queue"], d["dp12_actions"][0])[None, :, :]
        acts13 = np.concatenate([d["div12_actions"], fifo_a8], axis=0)
        pred13 = predict_horizon_batch(model, ctx, acts13, k=8, device=device)
        pred_st13 = origin[None, :] + pred13 * scale8[None, :]
        exo_norm13 = ((pred_st13[:, :exo_dim] - exo_mean) / exo_std).astype(np.float32)
        dist13 = knn_distance(torch.from_numpy(exo_norm13).to(device), bank["exo"], k_nn=k_nn)

        require(np.isfinite(dist13).all(), "Invalid expert distances")
        y12 = r["y_div12"]
        y13 = np.concatenate([y12, [int(r["baseline"])]])
        c13 = select_from_scores(-dist13, use_13way=True, margin_std=0.0)
        c12 = int(np.argmin(dist13[:12]))
        top1_13_vec[idx] = int(y13[c13])
        top1_12_vec[idx] = int(y12[c12])
        ep_info["top1_13_chosen"] = "commit_fifo" if c13 == 12 else NAMES[c13]
        ep_info["top1_13_success"] = int(y13[c13])

        pa = concordance(y12, -dist13[:12])
        if pa is not None:
            pair_accs_all.append(pa)
            if st == "main_post_override":
                pair_accs_main.append(pa)
        per_episode_details.append(ep_info)

    # Pack aggregated summaries + per-initial-state maps for paired bootstrap
    strata_summary = {}
    per_state_maps = {}
    for st in strata_names:
        strata_summary[st] = {
            "dynamics": {},
            "incomplete_audit": incomplete_counts[st],
            "c1_subgroups_k8": {},
            "named_pairs_k8": {},
        }
        per_state_maps[st] = {}
        for pool in ("div12", "dp12"):
            strata_summary[st]["dynamics"][pool] = {}
            per_state_maps[st][pool] = {}
            for k in HORIZONS:
                strata_summary[st]["dynamics"][pool][f"k{k}"] = {}
                per_state_maps[st][pool][f"k{k}"] = {}
                for sp in ("exo", "prop", "joint"):
                    items = dyn_store[st][pool][k][sp]
                    strata_summary[st]["dynamics"][pool][f"k{k}"][sp] = aggregate_fork_dicts([m for _, m in items])
                    per_state_maps[st][pool][f"k{k}"][sp] = {
                        "rel_diff_mse": {s: m["rel_diff_mse"] for s, m in items},
                        "factual_mse": {s: m["factual_mse"] for s, m in items},
                        "all_mismatch_mse": {s: m["all_mismatch_mse"] for s, m in items},
                    }
        for sp in ("exo", "joint"):
            strata_summary[st]["c1_subgroups_k8"][sp] = {
                gname: {
                    "n_forks": len(mlist),
                    "total_pairs": int(sum(m["n_valid_pairs"] for m in mlist)),
                    "factual_mse": round(float(np.mean([m["factual_mse"] for m in mlist])), 6) if mlist else None,
                    "rel_diff_mse": round(float(np.mean([m["rel_diff_mse"] for m in mlist])), 6) if mlist else None,
                    "const_pred_rel_diff_mse": round(
                        float(np.mean([m["const_pred_rel_diff_mse"] for m in mlist])), 6
                    )
                    if mlist
                    else None,
                    "pooled_ratio_rel_diff_r2": (
                        round(
                            1.0
                            - float(np.mean([m["rel_diff_mse"] for m in mlist]))
                            / float(np.mean([m["const_pred_rel_diff_mse"] for m in mlist])),
                            6,
                        )
                        if mlist and float(np.mean([m["const_pred_rel_diff_mse"] for m in mlist])) > 1e-12
                        else None
                    ),
                }
                for gname, mlist in subgroup_store[st][sp].items()
            }
            strata_summary[st]["named_pairs_k8"][sp] = {
                pname: {
                    "n_valid_forks": len(plist),
                    "pair_names": list(plist[0]["pair_names"])
                    if plist
                    else [NAMES[NAMED_PAIRS[pname][0]], NAMES[NAMED_PAIRS[pname][1]]],
                    "rel_diff_mse": round(float(np.mean([p["rel_diff_mse"] for p in plist])), 6) if plist else None,
                    "const_pred_rel_diff_mse": round(
                        float(np.mean([p["const_pred_rel_diff_mse"] for p in plist])), 6
                    )
                    if plist
                    else None,
                }
                for pname, plist in pair_store[st][sp].items()
            }

    downstream = {
        "n_episodes": n_eps,
        "fifo_successes": int(fifo_vec.sum()),
        "top1_13way_successes": int(top1_13_vec.sum()),
        "top1_12way_successes": int(top1_12_vec.sum()),
        "top1_13way_vs_fifo": exact_mcnemar(top1_13_vec.tolist(), fifo_vec.tolist()),
        "pair_acc_12_all_alarm": round(float(np.mean(pair_accs_all)), 4) if pair_accs_all else None,
        "n_mixed_forks_all_alarm": len(pair_accs_all),
        "pair_acc_12_main_post_override": round(float(np.mean(pair_accs_main)), 4) if pair_accs_main else None,
        "n_mixed_forks_main_post_override": len(pair_accs_main),
        "_top1_13_vec": top1_13_vec.tolist(),
        "_fifo_vec": fifo_vec.tolist(),
    }

    return {
        "strata": strata_summary,
        "downstream_global_5nn_exo_k8": downstream,
        "per_episode": per_episode_details,
        "_per_state": per_state_maps,
    }


def _strip_private(obj):
    if isinstance(obj, dict):
        return {str(k): _strip_private(v) for k, v in obj.items() if not (isinstance(k, str) and k.startswith("_"))}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def _collect_seed_averaged_maps(
    task_evals: Dict[str, Dict[int, Dict[str, dict]]],
    condition: str,
    stratum: str,
    pool: str,
    k_key: str,
    space: str,
    metric: str,
    arm: str,
) -> Dict[str, Dict[int, List[float]]]:
    """Build `{task: {init_seed: [val_seed42, val_seed123, ...]}}` for paired_seed_averaged_bootstrap."""
    out: Dict[str, Dict[int, List[float]]] = {}
    for task, by_tr_seed in task_evals.items():
        tr_seeds = sorted(by_tr_seed.keys())
        init_keys = sorted(
            by_tr_seed[tr_seeds[0]][arm][condition]["_per_state"][stratum][pool][k_key][space][metric].keys()
        )
        require(
            all(
                sorted(by_tr_seed[ts][arm][condition]["_per_state"][stratum][pool][k_key][space][metric])
                == init_keys
                for ts in tr_seeds
            ),
            "State masks changed across training seeds",
        )
        if not init_keys:
            continue
        out[task] = {
            s: [
                by_tr_seed[ts][arm][condition]["_per_state"][stratum][pool][k_key][space][metric][s]
                for ts in tr_seeds
            ]
            for s in init_keys
        }
    return out


def exposure_audit(task, calibration_sha, evaluation_counts, audit_dir):
    """Historical test usage cannot be inferred from the task name or split alone."""
    counts = list(evaluation_counts)
    require(
        len(counts) == 2 and all(type(n) is int and 0 < n <= 25 for n in counts),
        "Baseline evaluation used test IDs or has invalid counts",
    )
    audit = dict(
        task=task,
        suite="libero_10",
        calibration_sha=calibration_sha,
        periodic_eval_ids=list(range(counts[0])),
        final_eval_ids=list(range(counts[1])),
        calibration_ids=list(range(25)),
        test_ids=list(range(25, 50)),
        status="unverified",
    )
    path = audit_dir / f"{task}.json"
    if path.is_file():
        record = json.loads(path.read_text())
        require(
            record.get("task") == task
            and record.get("calibration_sha") == calibration_sha
            and type(record.get("test_exposed")) is bool
            and isinstance(record.get("evidence"), str)
            and record["evidence"].strip(),
            "Missing or mismatched history review",
        )
        audit.update(
            status="replication" if record["test_exposed"] else "reviewed_unexposed",
            evidence=record["evidence"],
            review_sha256=file_sha256(path),
        )
    return audit


def _evaluate_cohort_core(
    task_entries: List[dict],
    arm_contrasts: List[Tuple[str, str]],
    out_dir: Path,
    phase_label: str,
    n_boot: int,
    device: torch.device,
) -> dict:
    """Core multi-task / multi-seed C2 evaluation driver."""
    tasks = [e["task"] for e in task_entries]
    require(len(set(tasks)) == len(tasks), "Duplicate tasks in evaluation cohort")
    require(
        not (set(tasks) & DEV_TASKS and set(tasks) & NEW_TASKS), "Development and held-out tasks cannot be pooled!"
    )

    expected_tasks = NEW_TASKS if phase_label == "p1" else {"libero2", "libero3"}
    require(set(tasks) == expected_tasks, f"Incorrect cohort for {phase_label}")
    expected_seeds = {42} if phase_label == "p0a" else {42, 123, 456}
    expected_arms = {"expert", "post_slip"} | ({"normal_explore"} if phase_label == "p0c" else set())
    signatures = set()
    exposure = {}
    task_evals: Dict[str, Dict[int, Dict[str, dict]]] = {}
    compat_audits: Dict[str, dict] = {}
    provenance_audits: Dict[str, List[dict]] = {}

    for entry in task_entries:
        task = entry["task"]
        run_dir: Path = entry["run_dir"]
        model_root: Path = entry["model_root"]
        seed_ckpts: Dict[int, Dict[str, Path]] = entry["seed_ckpts"]

        cfg, pert_rows, clean_rows, sample_npz = load_c1_run_for_c2(run_dir)
        require(cfg["task"] == task, f"Run dir task mismatch: {cfg['task']} vs {task}")

        signatures.add((cfg["source_sha"], cfg["protocol"], cfg["renderer"]))
        require(len(signatures) == 1, "Inconsistent C1 sources")
        require(
            set(seed_ckpts) == expected_seeds and all(set(v) == expected_arms for v in seed_ckpts.values()),
            "Incomplete training cohort",
        )
        weights = frozen_weights(task, model_root)
        require(all(cfg["weights"][k] == v for k, v in weights.items()), "C1 frozen weights changed")
        if task in NEW_TASKS:
            require(
                file_sha256(model_root / "calibration.json") == cfg["calibration_sha"],
                "Wrong P1 model root or calibration file",
            )
            dp_args = torch.load(
                resolve_task_checkpoints(task, model_root)["dp"], map_location="cpu", weights_only=False
            )["args"]
            require(
                dp_args["task_id"] == int(task[-1])
                and dp_args["suite"] == "libero_10"
                and dp_args["modality"] == "visual",
                "Wrong P1 baseline",
            )
            exposure[task] = exposure_audit(
                task,
                cfg["calibration_sha"],
                (dp_args["eval_episodes"], dp_args["final_eval_episodes"]),
                out_dir.parent / "p1_history",
            )
        det_wm_path = (
            model_root / f"checkpoints/world_model_libero_10_task{task[-1]}_stage_dp_seed42/best.pt"
            if task in NEW_TASKS
            else resolve_wm_path(task, None)
        )
        det_wm, det_meta = load_world_model(str(det_wm_path), device)
        require(det_meta["tag"] == f"libero_10_task{task[-1]}_stage_dp", "Wrong detector")
        for row in pert_rows + clean_rows:
            if "data" in row:
                check_arrays(row["data"], det_wm)

        all_loaded_models = {}
        all_loaded_metas = {}
        provenance_audits[task] = []
        task_evals[task] = {}

        for tr_seed, arm_paths in sorted(seed_ckpts.items()):
            arm_metas = {}
            for aname, ckpt_p in sorted(arm_paths.items()):
                require(ckpt_p.is_file(), f"Missing checkpoint {ckpt_p}")
                m, meta = load_world_model(str(ckpt_p), device)
                arm_metas[aname] = meta
                all_loaded_models[f"s{tr_seed}_{aname}"] = m
                all_loaded_metas[f"s{tr_seed}_{aname}"] = meta

            prov = verify_matched_arm_metas(task, tr_seed, arm_metas)
            provenance_audits[task].append(check_pair_files(task, arm_paths, prov, arm_metas, phase_label, weights))
        compat_audits[task] = verify_run_and_model_compatibility(
            cfg, det_wm, det_meta, all_loaded_models, all_loaded_metas, sample_npz=sample_npz
        )

        compat_audits[task].update(
            source_sha=cfg["source_sha"], weights=weights, calibration_sha=cfg.get("calibration_sha")
        )
        require(
            any(
                classify_fork_stratum(r, False) == "main_post_override"
                and np.isfinite(r["data"]["div12_target8"]).all(1).sum() >= 2
                for r in pert_rows
            ),
            f"{task}: insufficient post-override K8 targets for the main comparison",
        )
        bank = build_expert_bank_from_root(task, det_wm, model_root, device)
        for tr_seed, arm_paths in sorted(seed_ckpts.items()):
            task_evals[task][tr_seed] = {}
            for aname in arm_paths:
                m = all_loaded_models[f"s{tr_seed}_{aname}"]
                pert_res = evaluate_one_model_on_rows(m, det_wm, bank, pert_rows, is_clean=False, device=device)
                clean_res = evaluate_one_model_on_rows(m, det_wm, bank, clean_rows, is_clean=True, device=device)
                task_evals[task][tr_seed][aname] = {"perturbed": pert_res, "clean": clean_res}

    # Compute paired seed-averaged bootstrap contrasts
    contrasts_out = {}
    for arm_a, arm_b in arm_contrasts:
        cname = f"{arm_b}_vs_{arm_a}"
        c_dict = {}
        for cond, st in (("perturbed", "main_post_override"), ("perturbed", "all_alarm"), ("clean", "clean_alarm")):
            c_dict[f"{cond}__{st}"] = {}
            for pool in ("div12", "dp12"):
                for sp in ("exo", "prop", "joint"):
                    for metric in ("rel_diff_mse", "factual_mse"):
                        ma = _collect_seed_averaged_maps(task_evals, cond, st, pool, "k8", sp, metric, arm_a)
                        mb = _collect_seed_averaged_maps(task_evals, cond, st, pool, "k8", sp, metric, arm_b)
                        require(set(ma) == set(mb), "Unpaired task masks")
                        if ma:
                            c_dict[f"{cond}__{st}"][f"{pool}_{sp}_k8_{metric}"] = paired_seed_averaged_bootstrap(
                                ma, mb, n_boot=n_boot, seed=0
                            )
        # Downstream 13-way paired McNemar per seed and seed-averaged SR
        ds_per_seed = {}
        for t in tasks:
            ds_per_seed[t] = {}
            for ts in sorted(task_evals[t].keys()):
                va = task_evals[t][ts][arm_a]["perturbed"]["downstream_global_5nn_exo_k8"]["_top1_13_vec"]
                vb = task_evals[t][ts][arm_b]["perturbed"]["downstream_global_5nn_exo_k8"]["_top1_13_vec"]
                ds_per_seed[t][str(ts)] = exact_mcnemar(vb, va)
        c_dict["downstream_13way_perturbed_per_seed"] = ds_per_seed
        c_dict["downstream_seed_means"] = {
            t: {
                cond: {
                    arm: float(
                        np.mean(
                            [
                                v[arm][cond]["downstream_global_5nn_exo_k8"]["_top1_13_vec"]
                                for v in task_evals[t].values()
                            ]
                        )
                    )
                    for arm in (arm_a, arm_b)
                }
                for cond in ("perturbed", "clean")
            }
            for t in tasks
        }
        contrasts_out[cname] = c_dict

    # P0-C tests source specificity directly, not the already-tested expert baseline.
    p_a, p_b = ("normal_explore", "post_slip") if phase_label == "p0c" else ("expert", "post_slip")
    primary_key = f"{p_b}_vs_{p_a}"
    main = contrasts_out[primary_key]["perturbed__main_post_override"].get("div12_exo_k8_rel_diff_mse", {})
    require(
        set(main.get("per_task", {})) == set(tasks),
        "Insufficient post-override forks: cannot decide using a partial cohort",
    )
    primary_rel_boot = contrasts_out[primary_key]["perturbed__main_post_override"]["div12_exo_k8_rel_diff_mse"]
    single_act_boot = contrasts_out[primary_key]["perturbed__main_post_override"]["div12_exo_k8_factual_mse"]

    factual_beats_by_task = {}
    r2_post_by_task = {}
    for t in tasks:
        tr_seeds = sorted(task_evals[t].keys())
        f_vals = [
            task_evals[t][ts][p_b]["perturbed"]["strata"]["main_post_override"]["dynamics"]["div12"]["k8"]["exo"][
                "factual_mse"
            ]
            for ts in tr_seeds
        ]
        m_vals = [
            task_evals[t][ts][p_b]["perturbed"]["strata"]["main_post_override"]["dynamics"]["div12"]["k8"]["exo"][
                "all_mismatch_mse"
            ]
            for ts in tr_seeds
        ]
        r2_vals = [
            task_evals[t][ts][p_b]["perturbed"]["strata"]["main_post_override"]["dynamics"]["div12"]["k8"]["exo"][
                "pooled_ratio_rel_diff_r2"
            ]
            for ts in tr_seeds
        ]
        factual_beats_by_task[t] = bool(float(np.mean(f_vals)) < float(np.mean(m_vals)))
        r2_post_by_task[t] = float(np.mean(r2_vals)) if all(v is not None for v in r2_vals) else None

    decision_gate = evaluate_c2_decision_gate(
        primary_rel_boot, single_act_boot, factual_beats_by_task, r2_post_by_task
    )

    decision_gate["primary_contrast"] = primary_key
    cohort_type = "development"
    if phase_label == "p1":
        statuses = {v["status"] for v in exposure.values()}
        cohort_type = (
            "replication"
            if "replication" in statuses
            else "independent_new"
            if statuses == {"reviewed_unexposed"} and set(exposure) == set(tasks)
            else "history_unverified"
        )
    decision_gate["confirmatory"] = cohort_type == "independent_new"
    if phase_label == "p0c":
        source = contrasts_out["post_slip_vs_normal_explore"]["perturbed__main_post_override"][
            "div12_exo_k8_rel_diff_mse"
        ]
        decision_gate["source_effect"] = {
            "post_slip_better_both_tasks": all(x["diff_b_minus_a"] < 0 for x in source["per_task"].values()),
            "ci_supports_reduction": source["equal_task_weighted"]["ci95_excludes_zero_reduction"],
        }
    report = {
        "protocol": f"c2_eval_{phase_label}_v2",
        "phase": phase_label,
        "tasks": tasks,
        "cohort_type": cohort_type,
        "exposure_audit": exposure,
        "compatibility_audits": compat_audits,
        "matched_training_provenance": provenance_audits,
        "decision_gate": decision_gate,
        "contrasts": contrasts_out,
        "per_task_per_seed": _strip_private(task_evals),
    }

    # Build concise Markdown report
    def pct(value):
        return "N/A" if value is None else f"{value:+.2f}%"

    md = [
        f"# C2 evaluation ({phase_label} | {cohort_type})",
        "",
        f"**主判定（Section 4 Gate）**：`{decision_gate['verdict']}`（`claim_scope={decision_gate['claim_scope']}`）",
        f"- 主指标（Diverse-12, `main_post_override`, `exo K8 rel_diff_mse`）任务等权相对降幅："
        f"**{pct(decision_gate['equal_task_primary_rel_reduction_pct'])}**，"
        f"配对差值 95% CI = `{decision_gate['equal_task_primary_diff_ci95']}`",
        "",
    ]
    md.append(
        f"Primary contrast **{primary_key}**. "
        + ("Independent cohort." if decision_gate["confirmatory"] else "Non-confirmatory analysis.")
    )
    if "source_effect" in decision_gate:
        md.append(
            "Post-slip vs normal exploration (separate from the expert comparison) "
            + str(decision_gate["source_effect"])
        )
    for cname, cdata in contrasts_out.items():
        b_rel = cdata["perturbed__main_post_override"].get("div12_exo_k8_rel_diff_mse")
        b_fac = cdata["perturbed__main_post_override"].get("div12_exo_k8_factual_mse")
        if not b_rel:
            continue
        md.append(f"## 对比：`{cname}`（`main_post_override`，Diverse-12，Exo K8）")
        md.append(
            "| Task | N_forks | RelDiff MSE (A → B) | Δ & 95% CI | Rel Reduction | Single-Action MSE (A → B) |"
        )
        md.append("|---|---:|---|---|---:|---|")
        for t in tasks:
            rt = b_rel["per_task"][t]
            ft = b_fac["per_task"][t]
            md.append(
                f"| {t} | {rt['n_initial_states']} | {rt['mean_a']:.4f} → {rt['mean_b']:.4f} | "
                f"{rt['diff_b_minus_a']:+.4f} {rt['diff_ci95']} | {pct(rt['rel_reduction_pct'])} | "
                f"{ft['mean_a']:.4f} → {ft['mean_b']:.4f} |"
            )
        eq = b_rel["equal_task_weighted"]
        eqf = b_fac["equal_task_weighted"]
        md.append(
            f"| **Equal-Task Mean** | {eq['total_initial_states']} | {eq['mean_a']:.4f} → {eq['mean_b']:.4f} | "
            f"{eq['diff_b_minus_a']:+.4f} {eq['diff_ci95']} | **{pct(eq['rel_reduction_pct'])}** | "
            f"{eqf['mean_a']:.4f} → {eqf['mean_b']:.4f} |"
        )
        md.append("")

        # Clean side-effect summary if clean_alarm exists
        c_cln = cdata.get("clean__clean_alarm", {}).get("div12_joint_k8_factual_mse")
        if c_cln:
            md.append(f"### 无扰动副作用检查（`clean_alarm`，Diverse-12 Joint K8 Single-Action MSE）")
            for t, v in c_cln["per_task"].items():
                md.append(
                    f"- `{t}` (n_clean_forks={v['n_initial_states']}): {v['mean_a']:.4f} → {v['mean_b']:.4f} (Δ={v['diff_b_minus_a']:+.4f})"
                )
            md.append("")

    md.extend(
        [
            "",
            "## Secondary checks",
            "",
            "| Task | Training seed | Arm | Slip Top-1 / N | Clean Top-1 / N | Mixed forks | Pair accuracy |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for task, seeds in task_evals.items():
        for seed, by_arm in seeds.items():
            for arm, ev in by_arm.items():
                p, c = (ev[mode]["downstream_global_5nn_exo_k8"] for mode in ("perturbed", "clean"))
                md.append(
                    f"| {task} | {seed} | {arm} | {p['top1_13way_successes']}/{p['n_episodes']} | "
                    f"{c['top1_13way_successes']}/{c['n_episodes']} | {p['n_mixed_forks_main_post_override']} | "
                    f"{p['pair_acc_12_main_post_override']} |"
                )
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / f"c2_{phase_label}_report.json"
    mp = out_dir / f"c2_{phase_label}_report.md"
    with locked(out_dir / ".report.lock"):
        require(not jp.exists() and not mp.exists(), "Existing report. Use a new output directory.")
        save_json(jp, report)
        mp.write_text("\n".join(md), encoding="utf-8")
    print(f"[C2-Eval | {phase_label}] Gate={decision_gate['verdict']} | Saved -> {jp} & {mp}", flush=True)
    return report


def run_p0a(args) -> None:
    device = torch.device(args.device)
    torch.set_num_threads(1)
    entries = []
    for task in args.tasks:
        run_dir = args.c1_runs_root / f"{task}_slip"
        pair_dir = args.matched_root / task
        entries.append(
            {
                "task": task,
                "run_dir": run_dir,
                "model_root": ROOT,
                "seed_ckpts": {42: {"expert": pair_dir / "clean.pt", "post_slip": pair_dir / "ood.pt",}},
            }
        )
    _evaluate_cohort_core(entries, [("expert", "post_slip")], args.out_dir, "p0a", args.n_boot, device)


def run_multi_seed(args) -> None:
    device = torch.device(args.device)
    torch.set_num_threads(1)
    arms = list(args.arms)
    require(len(set(arms)) == len(arms) and len(set(args.seeds)) == len(args.seeds), "Duplicate arms or seeds")
    require("expert" in arms and "post_slip" in arms, "Arms must include 'expert' and 'post_slip'")
    contrasts = [("expert", "post_slip")]
    if "normal_explore" in arms:
        contrasts.extend([("normal_explore", "post_slip"), ("expert", "normal_explore")])

    entries = []
    for task in args.tasks:
        run_dir = args.c1_runs_root / f"{task}_slip"
        model_root = (args.c1_models_root / task) if task in NEW_TASKS else ROOT
        seed_ckpts = {}
        for s in args.seeds:
            sdir = args.ckpt_root / task / f"seed_{s}"
            seed_ckpts[s] = {a: sdir / f"{a}.pt" for a in arms}
        entries.append(
            {"task": task, "run_dir": run_dir, "model_root": model_root, "seed_ckpts": seed_ckpts,}
        )
    _evaluate_cohort_core(entries, contrasts, args.out_dir, args.phase, args.n_boot, device)


def main() -> None:
    p = argparse.ArgumentParser(description="C2 Unified Offline Evaluator (P0-A, P0-B, P0-C, P1)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("p0a")
    p0.add_argument("--tasks", nargs="+", default=["libero2", "libero3"])
    p0.add_argument("--c1_runs_root", type=Path, default=ROOT / "results/c1_suite/dev01/runs")
    p0.add_argument("--matched_root", type=Path, default=ROOT / "checkpoints/stage2b_matched_1123329")
    p0.add_argument("--out_dir", type=Path, required=True)
    p0.add_argument("--n_boot", type=int, default=10000)
    p0.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    pm = sub.add_parser("multi_seed")
    pm.add_argument("--phase", choices=("p0b", "p0c", "p1"), required=True)
    pm.add_argument("--tasks", nargs="+", required=True)
    pm.add_argument("--arms", nargs="+", default=["expert", "post_slip"])
    pm.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    pm.add_argument("--c1_runs_root", type=Path, required=True)
    pm.add_argument("--c1_models_root", type=Path, default=ROOT / "results/c1_suite/independent01/models")
    pm.add_argument("--ckpt_root", type=Path, required=True)
    pm.add_argument("--out_dir", type=Path, required=True)
    pm.add_argument("--n_boot", type=int, default=10000)
    pm.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    args = p.parse_args()
    if args.cmd == "p0a":
        run_p0a(args)
    else:
        run_multi_seed(args)


if __name__ == "__main__":
    main()
