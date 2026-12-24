"""Unit tests for the P1 Workflow Gatekeeper, History Audit, Event Funnel & Unified Summary."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from recovery.c1_experiments import calibration_record, source_hash
from recovery.c1_protocol import NAMES, VERSION, fingerprint
from recovery.c1_protocol import digest as file_sha256
from recovery.c2_eval import exposure_audit
from recovery.p1_workflow import (
    build_p1_final_summary,
    check_task_models_ready,
    compute_c1_event_funnel,
    evaluate_p1_c1_gate,
    publish,
    scan_historical_clues,
    valid_tag,
    verify_cache,
    verify_calibration_artifact,
    verify_history,
    write_history_audit_record,
)


def _create_fake_p1_models(
    model_root: Path, task: str, *, eval_ep: int = 20, final_ep: int = 25, wrong_enc_path: bool = False
) -> dict:
    tid = int(task[-1])
    ck = model_root / "checkpoints"
    dp_dir = ck / f"baseline1_dp_libero_10_task{tid}_visual"
    enc_dir = ck / f"visual_stage_dp_libero_10_task{tid}"
    wm_dir = ck / f"world_model_libero_10_task{tid}_stage_dp_seed42"
    for d in (dp_dir, enc_dir, wm_dir):
        d.mkdir(parents=True, exist_ok=True)
        (d / ".done").write_text("")

    dp_p = dp_dir / "best.pt"
    enc_p = enc_dir / "latest.pt"
    wm_p = wm_dir / "best.pt"

    torch.save(
        {
            "epoch": 150,
            "args": {
                "task_id": tid,
                "suite": "libero_10",
                "modality": "visual",
                "eval_episodes": eval_ep,
                "final_eval_episodes": final_ep,
                "num_epochs": 300,
                "seed": 42,
                "eval_every": 50,
            },
            "eval": {"success_rate": 0.95},
        },
        dp_p,
    )
    (dp_dir / "logs.jsonl").write_text(
        "".join(
            json.dumps({"epoch": e, "eval_episodes": eval_ep if e < 300 else final_ep}) + "\n"
            for e in range(50, 301, 50)
        )
    )

    torch.save(
        {
            "epoch": 300,
            "args": {"libero_task_id": tid, "libero_suite": "libero_10", "num_epochs": 300, "seed": 42},
        },
        enc_p,
    )

    enc_ref = str(enc_p.parent / "staging_latest.pt") if wrong_enc_path else str(enc_p)
    torch.save(
        {
            "epoch": 120,
            "tag": f"libero_10_task{tid}_stage_dp",
            "encoder_ckpt": enc_ref,
            "encoder_source": "stage_dp",
            "best_val_mse": 0.5,
        },
        wm_p,
    )

    return {"dp": file_sha256(dp_p), "encoder": file_sha256(enc_p), "wm": file_sha256(wm_p)}


def _write_fake_calibration(model_root: Path, task: str, weights: dict, source_sha: str = "abc") -> Path:
    cal_p = model_root / "calibration.json"
    rows = [
        dict(
            seed=i,
            task=task,
            mode=mode,
            perturbation="slip" if mode == "slip" else "none",
            reset=str(i),
            intervention=None,
            window_peak=8.1234,
            peak=5.0,
            continued=dict(success=True),
        )
        for i in range(25)
        for mode in ("slip", "clean")
    ]
    cal_p.write_text(json.dumps(calibration_record(task, rows, weights, source_hash())))
    return cal_p


class TestP1Workflow(unittest.TestCase):
    def test_evaluate_p1_c1_gate_verdicts(self):
        def _mk_c1(d5, d9, dp, p_pool):
            return {
                "independent_pair_complete": True,
                "tasks": {
                    "libero5": {
                        "perturbed": {
                            "n": 25,
                            "triggers": 20,
                            "successes": {"FIFO": 10, "dp12": 15, "div12": 18},
                            "primary": {"wins": 3, "losses": 0, "delta_pp": d5, "mcnemar_exact_p": 0.25},
                        }
                    },
                    "libero9": {
                        "perturbed": {
                            "n": 25,
                            "triggers": 20,
                            "successes": {"FIFO": 10, "dp12": 14, "div12": 18},
                            "primary": {"wins": 4, "losses": 0, "delta_pp": d9, "mcnemar_exact_p": 0.125},
                        }
                    },
                },
                "pooled": {
                    "perturbed": {
                        "n": 50,
                        "triggers": 40,
                        "successes": {"FIFO": 20, "dp12": 29, "div12": 36},
                        "primary": {"wins": 7, "losses": 0, "delta_pp": dp, "mcnemar_exact_p": p_pool},
                    }
                },
            }

        self.assertEqual(
            evaluate_p1_c1_gate(_mk_c1(12.0, 16.0, 14.0, 0.0156))["verdict"], "STRONG_REPLICATION"
        )
        self.assertEqual(
            evaluate_p1_c1_gate(_mk_c1(8.0, 4.0, 6.0, 0.25))["verdict"], "DIRECTIONAL_EVIDENCE_ONLY"
        )
        self.assertEqual(evaluate_p1_c1_gate(_mk_c1(8.0, -4.0, 2.0, 0.625))["verdict"], "NOT_SUPPORTED")

    def test_event_funnel_exact_counts_and_incomplete_k8(self):
        t8_full = np.zeros((12, 4), dtype=np.float32)
        t8_partial = t8_full.copy()
        t8_partial[0] = np.nan  # 1 incomplete branch -> 11 valid (>=2)
        t8_too_few = np.full((12, 4), np.nan, dtype=np.float32)
        t8_too_few[0] = 0.0  # only 1 valid (<2)

        pert = [
            # Post-override, full K8
            {
                "intervention": 50,
                "onset": 40,
                "override_remaining": 0,
                "continued": {"success": True, "actual_perturbation_step": 40},
                "data": {"div12_target8": t8_full},
            },
            # Post-override, 1 incomplete branch (still >=2 valid)
            {
                "intervention": 52,
                "onset": 40,
                "override_remaining": 0,
                "continued": {"success": False, "actual_perturbation_step": 40},
                "data": {"div12_target8": t8_partial},
            },
            # Post-override, <2 valid branches
            {
                "intervention": 55,
                "onset": 40,
                "override_remaining": 0,
                "continued": {"success": False, "actual_perturbation_step": 40},
                "data": {"div12_target8": t8_too_few},
            },
            # In-override
            {
                "intervention": 44,
                "onset": 40,
                "override_remaining": 4,
                "continued": {"success": False, "actual_perturbation_step": 40},
                "data": {"div12_target8": t8_full},
            },
            # Early pre-onset
            {
                "intervention": 15,
                "onset": -1,
                "override_remaining": 0,
                "continued": {"success": True, "actual_perturbation_step": -1},
                "data": {"div12_target8": t8_full},
            },
            # No alarm, slipped
            {
                "intervention": None,
                "onset": 40,
                "override_remaining": 0,
                "continued": {"success": False, "actual_perturbation_step": 40},
            },
        ]
        clean = [
            {"intervention": None, "continued": {"success": True}},
            {"intervention": 30, "continued": {"success": False}},
        ]
        f = compute_c1_event_funnel(pert, clean)
        p = f["perturbed"]
        self.assertEqual(p["total_episodes"], 6)
        self.assertEqual(p["actual_slip"], 5)
        self.assertEqual(p["alarm_triggered"], 5)
        self.assertEqual(p["no_alarm"], 1)
        self.assertEqual(p["post_override"], 3)
        self.assertEqual(p["in_override"], 1)
        self.assertEqual(p["early_pre_onset"], 1)
        self.assertEqual(p["valid_k8_ge2_post_override"], 2)
        self.assertEqual(p["incomplete_k8_branches_post_override"], 12)  # 0 + 1 + 11
        self.assertEqual(f["clean"]["false_alarms"], 1)

    def test_check_models_ready_and_staging_path_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            mroot = Path(tmp) / "libero5"
            _create_fake_p1_models(mroot, "libero5")
            ok = check_task_models_ready("libero5", mroot)
            self.assertTrue(ok["ready"], ok["errors"])

            # Reject staging path in WM encoder_ckpt (Section 3 guard!)
            mroot_bad_enc = Path(tmp) / "libero9"
            _create_fake_p1_models(mroot_bad_enc, "libero9", wrong_enc_path=True)
            bad1 = check_task_models_ready("libero9", mroot_bad_enc)
            self.assertFalse(bad1["ready"])
            self.assertTrue(any("non-formal encoder path" in e for e in bad1["errors"]))

            # Reject baseline eval > 25 (test leakage!)
            mroot_bad_eval = Path(tmp) / "libero5_leak"
            _create_fake_p1_models(mroot_bad_eval, "libero5", final_ep=50)
            bad2 = check_task_models_ready("libero5", mroot_bad_eval)
            self.assertFalse(bad2["ready"])

    def test_write_history_audit_compatible_with_c2_exposure_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            c1_base = t / "c1_suite/independent01"
            c2_base = t / "c2_suite/c2_ind01"
            mroot = c1_base / "models/libero5"
            w = _create_fake_p1_models(mroot, "libero5")
            cal_p = _write_fake_calibration(mroot, "libero5", w)

            # History clue scanner ignores c1_base and finds external clue
            hist_root = t / "old_results"
            hist_root.mkdir()
            (hist_root / "notes_libero5.txt").write_text("old")
            clues = scan_historical_clues(
                "libero5", [hist_root, c1_base], exclude_subpaths=[c1_base, c2_base]
            )
            self.assertEqual(len(clues), 1)

            hp = write_history_audit_record(
                "libero5",
                c1_base,
                c2_base,
                test_exposed=False,
                review_note="Verified zero prior 25..49 runs in the reviewed experiment folders.",
                scan_roots=[hist_root],
            )
            aud = exposure_audit("libero5", file_sha256(cal_p), (20, 25), hp.parent)
            self.assertEqual(aud["status"], "reviewed_unexposed")

            # Must refuse overwrite
            with self.assertRaises(FileExistsError):
                write_history_audit_record(
                    "libero5",
                    c1_base,
                    c2_base,
                    test_exposed=False,
                    review_note="Duplicate attempt",
                    scan_roots=[hist_root],
                )

    def test_tag_and_atomic_publication(self):
        for tag in ("../bad", "foo/bar", "", "-x"):
            with self.assertRaises(ValueError):
                valid_tag(tag)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "result"
            publish(path, "first")
            with self.assertRaises(FileExistsError):
                publish(path, "wrong")
            self.assertEqual(path.read_text(), "first")

    def test_invalid_calibration_and_review(self):
        with tempfile.TemporaryDirectory() as d:
            c1 = Path(d) / "c1"
            c2 = Path(d) / "c2"
            root = c1 / "models/libero5"
            path = _write_fake_calibration(root, "libero5", _create_fake_p1_models(root, "libero5"))
            h = write_history_audit_record("libero5", c1, c2, False, "checked history", [])
            self.assertEqual(verify_history("libero5", c1, c2)["status"], "reviewed_unexposed")
            record = json.loads(h.read_text())
            record["calibration_sha"] = "wrong"
            h.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                verify_history("libero5", c1, c2)
            cal = json.loads(path.read_text())
            cal["threshold"] += 0.3
            path.write_text(json.dumps(cal))
            with self.assertRaises(ValueError):
                verify_calibration_artifact("libero5", root)

    def test_posthoc_review_cannot_claim_holdout(self):
        with tempfile.TemporaryDirectory() as d:
            c1 = Path(d) / "c1"
            root = c1 / "models/libero9"
            _write_fake_calibration(root, "libero9", _create_fake_p1_models(root, "libero9"))
            run = c1 / "runs/libero9_slip"
            run.mkdir(parents=True)
            (run / "config.json").touch()
            with self.assertRaises(ValueError):
                write_history_audit_record("libero9", c1, Path(d) / "c2", False, "reviewed history", [], True)

    def test_reject_short_training(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _create_fake_p1_models(root, "libero5")
            path = next(root.rglob("latest.pt"))
            m = torch.load(path, weights_only=False)
            m["args"]["num_epochs"] = m["epoch"] = 10
            torch.save(m, path)
            self.assertFalse(check_task_models_ready("libero5", root)["ready"])

    def test_p1_cache_guard(self):
        segs = [dict(seed=i, action=np.zeros((32, 7))) for i in range(20)]
        meta = dict(
            seed_bounds=[0, 25],
            target_slips=20,
            n_branches=4,
            post_steps=32,
            n_segments=20,
            collected_slips=20,
            seed_records=[
                dict(seed=i, collected=True, onset_step=2, fork_step=10, n_branches=1, branch_lengths=[32])
                for i in range(20)
            ],
        )
        with patch("recovery.p1_workflow.checked_cache", return_value=(segs, meta)):
            verify_cache("libero5", Path("."), {})
            meta["seed_records"][0]["fork_step"] = 9
            with self.assertRaises(ValueError):
                verify_cache("libero5", Path("."), {})

    def test_reject_inconsistent_and_incomplete_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            c1_base = t / "c1_suite/independent01"
            c2_base = t / "c2_suite/c2_ind01"

            for task in ("libero5", "libero9"):
                mroot = c1_base / "models" / task
                w = _create_fake_p1_models(mroot, task)
                cal_p = _write_fake_calibration(mroot, task, w, source_sha="abc")
                rdir = c1_base / "runs" / f"{task}_slip"
                rdir.mkdir(parents=True)
                cfg = {
                    "protocol": VERSION,
                    "task": task,
                    "trigger": "falling_edge",
                    "max_wait": 8,
                    "nominal": 520,
                    "perturbation": "slip",
                    "perturbation_key": "slip",
                    "modes": ["slip", "clean"],
                    "seeds": list(range(25, 50)),
                    "diverse_names": NAMES,
                    "frozen_threshold": 8.1234,
                    "calibration_sha": file_sha256(cal_p),
                    "weights": w,
                    "renderer": "osmesa",
                    "source_sha": source_hash(),
                }
                (rdir / "config.json").write_text(json.dumps(cfg))
                csha = fingerprint(cfg)
                for s in range(25, 50):
                    for mode in ("slip", "clean"):
                        row = {
                            "task": task,
                            "seed": s,
                            "mode": mode,
                            "config_sha": csha,
                            "trigger_mode": "falling_edge",
                            "threshold": 8.1234,
                            "perturbation": "none" if mode == "clean" else "slip",
                            "reset": f"reset_{s}",
                            "prefix": f"pref_{s}_{mode}",
                            "intervention": None,
                            "onset": 40 if mode == "slip" else -1,
                            "override_remaining": 0,
                            "continued": {
                                "success": True,
                                "actual_perturbation_step": 40 if mode == "slip" else -1,
                            },
                        }
                        (rdir / f"{s}_{mode}.json").write_text(json.dumps(row))

            c1_sum = {
                "independent_pair_complete": True,
                "tasks": {
                    k: {
                        "perturbed": {
                            "n": 25,
                            "triggers": 20,
                            "successes": {"FIFO": 10, "dp12": 14, "div12": 18},
                            "primary": {"wins": 4, "losses": 0, "delta_pp": 16.0, "mcnemar_exact_p": 0.125},
                        }
                    }
                    for k in ("libero5", "libero9")
                },
                "pooled": {
                    "perturbed": {
                        "n": 50,
                        "triggers": 40,
                        "successes": {"FIFO": 20, "dp12": 28, "div12": 36},
                        "primary": {"wins": 8, "losses": 0, "delta_pp": 16.0, "mcnemar_exact_p": 0.0078125},
                        "budgets": {},
                        "families": {},
                        "mechanism": {},
                    },
                    "clean": {"n": 50, "triggers": 3, "successes": {"FIFO": 48}},
                },
            }
            (c1_base / "summary_libero5_slip-libero9_slip.json").write_text(json.dumps(c1_sum))

            p1_eval = c2_base / "p1_eval"
            p1_eval.mkdir(parents=True)
            boot_blk = {
                "per_task": {
                    k: {
                        "n_initial_states": 15,
                        "mean_a": 1.0,
                        "mean_b": 0.8,
                        "diff_b_minus_a": -0.2,
                        "diff_ci95": [-0.3, -0.1],
                        "rel_reduction_pct": 20.0,
                    }
                    for k in ("libero5", "libero9")
                },
                "equal_task_weighted": {
                    "total_initial_states": 30,
                    "mean_a": 1.0,
                    "mean_b": 0.8,
                    "diff_b_minus_a": -0.2,
                    "diff_ci95": [-0.28, -0.12],
                    "rel_reduction_pct": 20.0,
                },
            }
            c2_rep = {
                "tasks": ["libero5", "libero9"],
                "cohort_type": "independent_new",
                "exposure_audit": {
                    "libero5": {"status": "reviewed_unexposed"},
                    "libero9": {"status": "reviewed_unexposed"},
                },
                "decision_gate": {
                    "verdict": "PASS_FULL",
                    "claim_scope": "action_conditioned_relative_prediction_improved_positive_r2",
                    "confirmatory": True,
                },
                "contrasts": {
                    "post_slip_vs_expert": {
                        "perturbed__main_post_override": {
                            "div12_exo_k8_rel_diff_mse": boot_blk,
                            "div12_exo_k8_factual_mse": boot_blk,
                        }
                    }
                },
                "per_task_per_seed": {
                    k: {
                        "42": {
                            "expert": {
                                "perturbed": {
                                    "downstream_global_5nn_exo_k8": {
                                        "top1_13way_successes": 12,
                                        "n_episodes": 25,
                                        "n_mixed_forks_main_post_override": 5,
                                        "pair_acc_12_main_post_override": 0.6,
                                    }
                                },
                                "clean": {
                                    "downstream_global_5nn_exo_k8": {
                                        "top1_13way_successes": 24,
                                        "n_episodes": 25,
                                    }
                                },
                            }
                        }
                    }
                    for k in ("libero5", "libero9")
                },
            }
            (p1_eval / "c2_p1_report.json").write_text(json.dumps(c2_rep))

            out_dir = c2_base / "p1_summary"
            # A plausible-looking mock with only one training seed and zero real forks is invalid.
            with self.assertRaises(ValueError):
                build_p1_final_summary(c1_base, c2_base, out_dir)
            self.assertFalse(out_dir.exists())
            with patch("recovery.p1_workflow.validate_reports"), self.assertRaises(ValueError):
                build_p1_final_summary(c1_base, c2_base, out_dir)
            self.assertFalse(out_dir.exists())
            # Exercise report rendering separately, including a zero-denominator case.
            boot_blk["per_task"]["libero5"]["rel_reduction_pct"] = None
            (p1_eval / "c2_p1_report.json").write_text(json.dumps(c2_rep))
            with (
                patch("recovery.p1_workflow.validate_reports"),
                patch(
                    "recovery.p1_workflow.compute_c1_event_funnel",
                    return_value={
                        "perturbed": dict(
                            total_episodes=25,
                            actual_slip=22,
                            alarm_triggered=20,
                            post_override=15,
                            in_override=3,
                            early_pre_onset=2,
                            no_alarm=5,
                            valid_k8_ge2_post_override=15,
                            incomplete_k8_branches_post_override=0,
                        ),
                        "clean": dict(false_alarms=1, total_episodes=25),
                    },
                ),
            ):
                summ = build_p1_final_summary(c1_base, c2_base, out_dir, job_ids={"stage": "123"})
                self.assertEqual(summ["job_ids"]["stage"], "123")
                self.assertIn("N/A", (out_dir / "p1_final_summary.md").read_text())
                self.assertTrue((out_dir / "p1_final_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
