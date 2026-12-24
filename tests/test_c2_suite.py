"""Unit tests for the C2 Experimental Suite (P0-A, P0-B, P0-C, P1)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from recal_dp.models.forward_world_model import ActionConditionedWorldModel
from recovery.c2_eval import _evaluate_cohort_core, _strip_private, check_arrays, exposure_audit
from recovery.c2_metrics import (
    classify_fork_stratum,
    compute_fork_dynamics_metrics,
    compute_subgroup_and_pair_diagnostics,
    evaluate_c2_decision_gate,
    paired_seed_averaged_bootstrap,
    verify_matched_arm_metas,
)
from recovery.c2_train_collect import (
    _train_single_arm,
    balance_segment_budgets,
    checked_cache,
    save_segment_cache,
)


class TestC2Suite(unittest.TestCase):
    def test_history_review_required_for_independence(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)

            def check():
                return exposure_audit("libero5", "cal", (20, 25), d)["status"]

            self.assertEqual(check(), "unverified")
            for seen, status in [(True, "replication"), (False, "reviewed_unexposed")]:
                (d / "libero5.json").write_text(
                    json.dumps(
                        dict(
                            task="libero5",
                            calibration_sha="cal",
                            test_exposed=seen,
                            evidence="reviewed experiment log",
                        )
                    )
                )
                self.assertEqual(check(), status)
            with self.assertRaises((RuntimeError, ValueError, AssertionError)):
                exposure_audit("libero5", "other", (20, 25), d)
            with self.assertRaises((RuntimeError, ValueError, AssertionError)):
                exposure_audit("libero5", "cal", (20, 26), d)

    def test_fork_stratum_classification(self):
        self.assertEqual(classify_fork_stratum({"intervention": None}, is_clean=False), "no_fork")
        self.assertEqual(
            classify_fork_stratum({"intervention": 50, "onset": 40, "override_remaining": 0}, is_clean=False),
            "main_post_override",
        )
        self.assertEqual(
            classify_fork_stratum({"intervention": 44, "onset": 40, "override_remaining": 4}, is_clean=False),
            "in_override",
        )
        self.assertEqual(
            classify_fork_stratum({"intervention": 20, "onset": -1, "override_remaining": 0}, is_clean=False),
            "early_pre_onset",
        )
        self.assertEqual(
            classify_fork_stratum({"intervention": 30, "onset": -1, "override_remaining": 0}, is_clean=True),
            "clean_alarm",
        )

    def test_primary_rel_diff_mse_const_pred_and_no_zero_imputation(self):
        # 3 valid candidates + 1 NaN candidate (must be excluded via valid_mask, NEVER zero-imputed!)
        target = np.array(
            [
                [0.0, 0.0],
                [2.0, 0.0],
                [0.0, 4.0],
                [np.nan, np.nan],
            ],
            dtype=np.float64,
        )
        pred_perfect = target.copy()
        pred_perfect[3] = [100.0, 100.0]  # ignored by valid_mask
        mask = np.isfinite(target).all(axis=1)

        m_perf = compute_fork_dynamics_metrics(pred_perfect, target, mask)
        self.assertEqual(m_perf["n_valid_candidates"], 3)
        self.assertEqual(m_perf["n_valid_pairs"], 3)
        self.assertAlmostEqual(m_perf["factual_mse"], 0.0, places=9)
        self.assertAlmostEqual(m_perf["rel_diff_mse"], 0.0, places=9)
        self.assertAlmostEqual(m_perf["rel_diff_r2"], 1.0, places=9)
        self.assertTrue(m_perf["factual_beats_mismatch"])

        # Constant predictor (all predictions equal [1, 1]) -> predicted diff == 0 -> rel_diff_r2 == 0
        pred_const = np.ones_like(target)
        m_const = compute_fork_dynamics_metrics(pred_const, target, mask)
        # Unordered pairs: (0,1): ||(-2,0)||^2/2 = 2; (0,2): ||(0,-4)||^2/2 = 8; (1,2): ||(2,-4)||^2/2 = 10 -> mean = 20/3
        self.assertAlmostEqual(m_const["const_pred_rel_diff_mse"], 20.0 / 3.0, places=9)
        self.assertAlmostEqual(m_const["rel_diff_mse"], 20.0 / 3.0, places=9)
        self.assertAlmostEqual(m_const["rel_diff_r2"], 0.0, places=9)

        # Fewer than 2 valid candidates -> returns None
        self.assertIsNone(
            compute_fork_dynamics_metrics(pred_const, target, np.array([True, False, False, False]))
        )

    def test_c1_subgroups_and_named_pairs(self):
        rng = np.random.default_rng(7)
        target = rng.normal(size=(12, 6))
        pred = target + 0.1
        mask = np.ones(12, dtype=bool)
        mask[10] = False  # Drop prim_pause_settle

        diag = compute_subgroup_and_pair_diagnostics(pred, target, mask)
        # Constant offset +0.1 cancels in pairwise differences -> rel_diff_mse == 0
        self.assertAlmostEqual(diag["subgroups"]["physical_primitives"]["rel_diff_mse"], 0.0, places=9)
        self.assertEqual(diag["subgroups"]["physical_primitives"]["n_valid_candidates"], 5)
        self.assertEqual(diag["subgroups"]["physical_primitives"]["n_valid_pairs"], 10)
        # Named pair involving dropped index 10 must be omitted; reverse_vs_lift (11,7) must be present
        self.assertNotIn("reverse_vs_pause", diag["named_pairs"])
        self.assertIn("reverse_vs_lift", diag["named_pairs"])
        self.assertAlmostEqual(diag["named_pairs"]["reverse_vs_lift"]["rel_diff_mse"], 0.0, places=9)

    def test_paired_seed_averaged_bootstrap_equal_task_weighting(self):
        # Task A has 10 states (20% reduction), Task B has 20 states (10% reduction).
        # Equal task weighting should yield ~15% relative reduction regardless of unequal N!
        arm_a = {
            "libero5": {i: [1.0, 1.0, 1.0] for i in range(10)},
            "libero9": {i: [2.0, 2.0, 2.0] for i in range(20)},
        }
        arm_b = {
            "libero5": {i: [0.80, 0.80, 0.80] for i in range(10)},
            "libero9": {i: [1.80, 1.80, 1.80] for i in range(20)},
        }
        res = paired_seed_averaged_bootstrap(arm_a, arm_b, n_boot=2000, seed=0)
        eq = res["equal_task_weighted"]
        self.assertAlmostEqual(eq["rel_reduction_pct"], 15.0, places=3)
        self.assertTrue(eq["ci95_excludes_zero_reduction"])
        self.assertEqual(res["per_task"]["libero5"]["n_training_seeds"], 3)

    def test_decision_gate_verdicts(self):
        def _mk_boot(d5, d9, rel, excl):
            return {
                "per_task": {
                    "libero5": {"diff_b_minus_a": d5},
                    "libero9": {"diff_b_minus_a": d9},
                },
                "equal_task_weighted": {
                    "rel_reduction_pct": rel,
                    "diff_ci95": [-0.2, -0.05] if excl else [-0.2, 0.05],
                    "ci95_excludes_zero_reduction": excl,
                },
            }

        # 1. Full pass (positive R2)
        g1 = evaluate_c2_decision_gate(
            _mk_boot(-0.1, -0.1, 15.0, True),
            _mk_boot(-0.1, -0.1, 15.0, True),
            {"libero5": True, "libero9": True},
            {"libero5": 0.2, "libero9": 0.1},
        )
        self.assertEqual(g1["verdict"], "PASS_FULL")

        # 2. Pass but negative R2 -> relative only
        g2 = evaluate_c2_decision_gate(
            _mk_boot(-0.1, -0.1, 15.0, True),
            _mk_boot(-0.1, -0.1, 15.0, True),
            {"libero5": True, "libero9": True},
            {"libero5": -0.05, "libero9": 0.1},
        )
        self.assertEqual(g2["verdict"], "PASS_RELATIVE_ONLY")

        # 3. Primary CI crosses 0, but single-action CI excludes 0 -> narrow single-action claim
        g3 = evaluate_c2_decision_gate(
            _mk_boot(-0.02, -0.01, 3.0, False),
            _mk_boot(-0.1, -0.1, 12.0, True),
            {"libero5": True, "libero9": True},
            {"libero5": 0.1, "libero9": 0.1},
        )
        self.assertEqual(g3["verdict"], "NARROW_SINGLE_ACTION_ONLY")

        # 4. Both tasks reduced, CI crosses 0 on both -> preliminary
        g4 = evaluate_c2_decision_gate(
            _mk_boot(-0.02, -0.01, 5.0, False),
            _mk_boot(-0.02, -0.01, 5.0, False),
            {"libero5": True, "libero9": True},
            {"libero5": 0.1, "libero9": 0.1},
        )
        self.assertEqual(g4["verdict"], "PRELIMINARY_CI_CROSSES_ZERO")

    def test_verify_matched_arm_metas_guards(self):
        base = {
            "seed": 42,
            "init_sha256": "a" * 64,
            "updates": 1920,
            "epoch": 80,
            "batch_size": 512,
            "selection": "fixed_final",
            "n_clean_tr": 10774,
            "encoder_ckpt": __file__,
            "tag": "libero2_post_slip_ood_dyn",
            "ood_seeds": [0, 1, 2, 3, 4],
        }
        exp = dict(base, matched_arm="clean", ood_ratio=0.0, train_ood_seeds=[], validation_ood_seeds=[4])
        ps = dict(
            base,
            matched_arm="ood",
            n_ood_tr=10,
            ood_ratio=77.0 / 512.0,
            train_ood_seeds=[0, 1, 2, 3],
            validation_ood_seeds=[4],
        )
        prov = verify_matched_arm_metas("libero2", 42, {"expert": exp, "post_slip": ps})
        self.assertEqual(prov["updates"], 1920)

        # The archived development pair must never qualify as a held-out model.
        with self.assertRaises(ValueError):
            verify_matched_arm_metas("libero5", 42, {"expert": exp, "post_slip": ps})

        # Reject A2 relative loss checkpoint
        with self.assertRaises(ValueError):
            verify_matched_arm_metas("libero2", 42, {"expert": exp, "post_slip": dict(ps, lambda_rel=0.5)})
        # Reject train/val seed overlap
        with self.assertRaises(ValueError):
            verify_matched_arm_metas(
                "libero2", 42, {"expert": exp, "post_slip": dict(ps, train_ood_seeds=[1, 2])}
            )
        # Reject seed >= 25 (test set leakage!)
        with self.assertRaises(ValueError):
            verify_matched_arm_metas(
                "libero2", 42, {"expert": exp, "post_slip": dict(ps, train_ood_seeds=[2, 25])}
            )

    def test_p0c_balance_segment_budgets(self):
        def _seg(seed, L, branch=0):
            return {
                "seed": seed,
                "branch": branch,
                "exo": np.zeros((L, 4), np.float32),
                "prop": np.zeros((L, 2), np.float32),
                "action": np.zeros((L, 7), np.float32),
            }

        ps = [_seg(0, 32), _seg(0, 30, 1), _seg(1, 32), _seg(2, 32)]
        ne = [_seg(0, 28), _seg(1, 20), _seg(1, 25, 1), _seg(3, 32)]
        bal_ps, bal_ne, summ = balance_segment_budgets(ps, ne)

        self.assertEqual(summ["common_matched_seeds"], [0, 1])
        self.assertEqual(len(bal_ps), len(bal_ne))
        self.assertEqual(len(bal_ps), 2)
        self.assertEqual([len(s["action"]) for s in bal_ps], [28, 20])
        self.assertEqual([len(s["action"]) for s in bal_ne], [28, 20])

    def test_matched_single_arm_training_shared_init_and_updates_cpu(self):
        torch.manual_seed(0)
        exo_dim, prop_dim = 8, 4
        base_wm = ActionConditionedWorldModel(
            exo_dim=exo_dim, prop_dim=prop_dim, action_dim=7, horizons=(1, 4, 8), hidden_dim=32
        )

        def _make_eps(n_eps, L, seed_base):
            rng = np.random.default_rng(seed_base)
            return [
                {
                    "seed": i,
                    "exo": rng.normal(size=(L, exo_dim)).astype(np.float32),
                    "prop": rng.normal(size=(L, prop_dim)).astype(np.float32),
                    "action": rng.normal(size=(L, 7)).astype(np.float32),
                }
                for i in range(n_eps)
            ]

        clean_eps = _make_eps(10, 25, 1)
        ps_segs = _make_eps(6, 20, 2)
        ne_segs = _make_eps(6, 20, 3)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            m_exp = _train_single_arm(
                "libero2",
                "expert",
                clean_eps,
                ps_segs,
                base_wm,
                {"hidden_dim": 32},
                "/tmp/enc.pt",
                tdir / "expert.pt",
                torch.device("cpu"),
                seed=42,
                epochs=1,
                batch_size=16,
            )
            m_ps = _train_single_arm(
                "libero2",
                "post_slip",
                clean_eps,
                ps_segs,
                base_wm,
                {"hidden_dim": 32},
                "/tmp/enc.pt",
                tdir / "post_slip.pt",
                torch.device("cpu"),
                seed=42,
                epochs=1,
                batch_size=16,
            )
            m_ne = _train_single_arm(
                "libero2",
                "normal_explore",
                clean_eps,
                ne_segs,
                base_wm,
                {"hidden_dim": 32},
                "/tmp/enc.pt",
                tdir / "normal_explore.pt",
                torch.device("cpu"),
                seed=42,
                epochs=1,
                batch_size=16,
            )
            other = _train_single_arm(
                "libero2",
                "post_slip",
                clean_eps,
                ps_segs,
                base_wm,
                {"hidden_dim": 32},
                "/tmp/enc.pt",
                tdir / "other.pt",
                torch.device("cpu"),
                seed=123,
                epochs=1,
                batch_size=16,
            )
            self.assertNotEqual(m_ps["init_sha256"], other["init_sha256"])
            self.assertEqual(m_ps["validation_ood_seeds"], other["validation_ood_seeds"])
            self.assertEqual(m_ps["train_ood_seeds"], other["train_ood_seeds"])
            self.assertEqual(m_exp["init_sha256"], m_ps["init_sha256"])
            self.assertEqual(m_exp["init_sha256"], m_ne["init_sha256"])
            self.assertEqual(m_exp["updates"], m_ps["updates"])
            self.assertEqual(m_exp["updates"], m_ne["updates"])
            self.assertEqual(m_exp["ood_ratio"], 0.0)
            self.assertAlmostEqual(m_ps["ood_ratio"], 2.0 / 16.0)
            self.assertAlmostEqual(m_ne["ood_ratio"], 2.0 / 16.0)

    def test_unmatched_or_invalid_bootstrap_input(self):
        a = {"libero2": {25: [1.0, 2.0]}}
        for vec in ([1.0], [], [1.0, float("nan")]):
            with self.assertRaises(ValueError):
                paired_seed_averaged_bootstrap(a, {"libero2": {25: vec}}, n_boot=20)

    def test_zero_baseline_never_passes_gate(self):
        a = {"libero5": {25: [0.0]}, "libero9": {25: [1.0]}}
        b = {"libero5": {25: [0.0]}, "libero9": {25: [0.0]}}
        stats = paired_seed_averaged_bootstrap(a, b, n_boot=20)
        self.assertIsNone(stats["equal_task_weighted"]["rel_reduction_pct"])
        gate = evaluate_c2_decision_gate(stats, stats, dict.fromkeys(a, True), dict.fromkeys(a, 0.1))
        self.assertFalse(gate["passed_primary_gate"])

    def test_phase_guard(self):
        for phase, tasks in (
            ("p1", ["libero2", "libero3"]),
            ("p0c", ["libero5", "libero9"]),
            ("p1", ["libero5"]),
            ("p0c", ["libero2", "libero2"]),
        ):
            with self.assertRaises(ValueError):
                _evaluate_cohort_core(
                    [dict(task=t) for t in tasks], [], Path("."), phase, 10, torch.device("cpu")
                )

    def test_branch_cache_matching_after_early_termination(self):
        def segment(seed, b):
            return dict(
                seed=seed, branch=b, exo=np.zeros((12, 4)), prop=np.zeros((12, 2)), action=np.full((12, 7), b)
            )

        slip = [segment(i, b) for i in (0, 1) for b in (0, 1, 2)]
        normal = [segment(i, b) for i in (1, 0) for b in (2, 0)]
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "post.npz"
            meta = dict(
                task="libero2", protocol="c2_post_slip_collect_v2", renderer="osmesa", weights_sha256={}
            )
            save_segment_cache(p, "libero2", slip, 0, 25, 20, 4, 32, meta)
            cached, _ = checked_cache(p, "libero2", {})
            with self.assertRaises(ValueError):
                checked_cache(p, "libero2", {}, normal=True, post_sha="other")
            with self.assertRaises(ValueError):
                checked_cache(p, "libero2", {"encoder": "changed"})
            with self.assertRaises(ValueError):
                save_segment_cache(p, "libero2", slip, 0, 25, 20, 4, 32, meta)
            x, y, summary = balance_segment_budgets(cached, normal)
            self.assertEqual([v["branch"] for v in x], [0, 2, 0, 2])
            self.assertEqual(summary["n_matched_windows_each"], 12)
            for ps, ne in zip(x, y):
                np.testing.assert_array_equal(ps["action"], ne["action"])
            with self.assertRaises(ValueError):
                balance_segment_budgets(cached, normal + [normal[0]])

    def test_all_fork_shapes_scales_and_masks(self):
        wm = ActionConditionedWorldModel(
            exo_dim=8, prop_dim=4, action_dim=7, horizons=(1, 4, 8), hidden_dim=32
        )
        d = dict(context=np.zeros(24), pending=np.zeros((8, 7)))
        for k in (1, 4, 8):
            d[f"scale{k}"] = np.ones(12)
            for pool in ("dp12", "div12"):
                d[pool + "_actions"] = np.zeros((12, 8, 7))
                d[f"{pool}_target{k}"] = np.zeros((12, 12))
        d["div12_target8"][10] = np.nan
        check_arrays(d, wm)
        for name in ("div12_actions", "dp12_target4", "scale1", "pending", "context"):
            bad = d[name].copy()
            bad.flat[0] = np.nan
            with self.assertRaises(ValueError):
                check_arrays({**d, name: bad}, wm)

    def test_strip_private_handles_int_seed_keys(self):
        nested = {"libero2": {42: {"ok": 1, "_hidden": [1, 2, 3]}}}
        cleaned = _strip_private(nested)
        self.assertEqual(cleaned, {"libero2": {"42": {"ok": 1}}})


if __name__ == "__main__":
    unittest.main()
