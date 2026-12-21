"""Unit tests for Stage 2B cross-task and cross-perturbation configuration, anti-leakage, and evaluation."""
import unittest
import numpy as np
import torch

from hs_dp.eval_stage_correction import TASKS
from recovery.gate3_ood_wm import DEFAULT_EXPLORE_CFG
from recovery.stage2_collect import HELDOUT_DEFAULTS, resolve_provenance
from recovery.stage2_eval import (
    build_stage3_checklist,
    compute_recovery_utilization,
    evaluate_condition,
    paired_comparison,
    parse_strata,
    wilson_ci95,
)


class _DummyWM:
    """Minimal deterministic WM stub for offline unit testing of Stage 2B evaluator."""

    def __init__(self, exo_dim: int = 4, prop_dim: int = 2, bias: float = 0.0):
        self.exo_dim = exo_dim
        self.prop_dim = prop_dim
        self.exo_mean = torch.zeros(exo_dim)
        self.exo_std = torch.ones(exo_dim)
        self.prop_mean = torch.zeros(prop_dim)
        self.prop_std = torch.ones(prop_dim)
        for k in (1, 4, 8):
            setattr(self, f"d_exo_std_{k}", torch.ones(exo_dim))
            setattr(self, f"d_prop_std_{k}", torch.ones(prop_dim))
        self._bias = bias

    def forward_horizon(self, k, v0, v, p0, p, acts):
        # Predict state proportional to mean action + bias so different models rank candidates differently
        n = acts.shape[0]
        m = acts.mean(dim=(1, 2), keepdim=False)
        mu_e = (m[:, None] + self._bias).repeat(1, self.exo_dim)
        mu_p = torch.zeros((n, self.prop_dim), dtype=torch.float32)
        return mu_e, torch.ones_like(mu_e), mu_p, torch.ones_like(mu_p)


class TestStage2B(unittest.TestCase):
    def test_tasks_registered_with_frozen_thresholds(self):
        self.assertEqual(TASKS["libero2"], ("slip", 520, 11.5334))
        self.assertEqual(TASKS["libero3"], ("slip", 520, 5.7062))
        self.assertEqual(TASKS["libero4"], ("slip", 520, 11.7853))
        self.assertEqual(TASKS["libero8"], ("slip", 520, 15.1679))
        self.assertEqual(TASKS["tool_hang"], ("late_slip", 700, 25.8454))

    def test_gate3_anti_leakage_bounds_for_libero2_and_libero3(self):
        for task in ("libero2", "libero3"):
            cfg = DEFAULT_EXPLORE_CFG[task]
            self.assertEqual(cfg["start"], 0)
            self.assertEqual(cfg["target_slips"], 20)
            self.assertLessEqual(cfg["max_seed_exclusive"], 25)
            # Test cohort must start at 25 with 25 seeds -> strictly disjoint from 0..24
            h = HELDOUT_DEFAULTS[task]
            self.assertEqual(h["start"], 25)
            self.assertEqual(h["n"], 25)
            self.assertGreaterEqual(h["start"], cfg["max_seed_exclusive"])

    def test_libero4_cross_perturbation_provenance_and_strata(self):
        prov = resolve_provenance("libero4", "eef_impulse", 25, 25, None)
        self.assertIn("eef_impulse", prov)
        self.assertIn("11.7853", prov)
        self.assertIn("25..40 Primary", prov)
        self.assertIn("41..49 Secondary", prov)

        strata = parse_strata(
            None,
            {"task": "libero4", "cross_perturbation": True, "start": 25, "n": 25},
        )
        self.assertEqual(
            strata,
            [("primary_25_40", 25, 40), ("secondary_41_49", 41, 49), ("extended_25_49", 25, 49)],
        )
        self.assertEqual(
            parse_strata(None, {"task": "libero2", "cross_perturbation": False, "start": 25, "n": 25}),
            [],
        )

    def test_recovery_utilization_and_wilson_ci(self):
        # Exact LIBERO-4 example: (6/16 - 1/16) / (8/16 - 1/16) = 5/7 = 0.7143
        self.assertAlmostEqual(compute_recovery_utilization(6 / 16, 1 / 16, 8 / 16), 0.7143, places=4)
        self.assertIsNone(compute_recovery_utilization(0.5, 0.5, 0.5))

        lo, hi = wilson_ci95(6, 16)
        self.assertTrue(0.0 < lo < 6 / 16 < hi < 1.0)

        pc = paired_comparison(np.array([1, 1, 1, 0]), np.array([0, 0, 1, 0]))
        self.assertEqual(pc["wins_losses"], [2, 0])
        self.assertAlmostEqual(pc["delta_pp"], 50.0)
        self.assertAlmostEqual(pc["mcnemar_p"], 0.5)

    def test_stage2b_ood_primary_evaluation_and_checklist(self):
        exo_dim, prop_dim = 4, 2
        clean_wm = _DummyWM(exo_dim, prop_dim, bias=2.0)
        ood_wm = _DummyWM(exo_dim, prop_dim, bias=0.0)
        bank = {
            "exo": torch.zeros((10, exo_dim), dtype=torch.float32),
            "joint": torch.zeros((10, exo_dim + prop_dim), dtype=torch.float32),
        }

        # Build 3 synthetic episodes:
        #   seed 25: slipped & forked post-onset, B0 fails, div12[6] (action mean ~ 0) succeeds -> ood_wm picks it
        #   seed 26: slipped, no fork (missed recall), B0 fails
        #   seed 27: not slipped, no fork, B0 succeeds
        div_acts = np.ones((12, 8, 7), dtype=np.float32) * 3.0
        div_acts[6] = 0.0  # closest to zero bank under ood_wm (bias=0), far under clean_wm (bias=2 -> -2 would be closer)
        div_acts[4] = -2.0  # closest under clean_wm (bias=2 -> 0)
        dp_acts = np.ones((12, 8, 7), dtype=np.float32) * 3.0
        pending = np.ones((8, 7), dtype=np.float32) * 3.0

        div_cands = [{"success": (i == 6), "family": "primitives" if i >= 6 else "dp_noisy"} for i in range(12)]
        dp_cands = [{"success": False} for _ in range(12)]
        row_fork = {
            "seed": 25,
            "mode": "eef_impulse",
            "onset": 40,
            "intervention": 48,
            "queue": 4,
            "override_remaining": 0,
            "verified": True,
            "baseline": 0,
            "continued": {"success": False},
            "dp12_candidates": dp_cands,
            "div12_candidates": div_cands,
            "y_dp12": np.array([int(c["success"]) for c in dp_cands], dtype=np.int64),
            "y_div12": np.array([int(c["success"]) for c in div_cands], dtype=np.int64),
            "data": {
                "context": np.zeros(2 * (exo_dim + prop_dim), dtype=np.float32),
                "dp12_actions": dp_acts,
                "div12_actions": div_acts,
                "pending": pending,
                "scale8": np.ones(exo_dim + prop_dim, dtype=np.float32),
                "div12_target8": np.zeros((12, exo_dim + prop_dim), dtype=np.float32),
            },
        }
        row_missed = {"seed": 26, "mode": "eef_impulse", "onset": 50, "intervention": None, "baseline": 0, "continued": {"success": False}}
        row_unpert = {"seed": 27, "mode": "eef_impulse", "onset": -1, "intervention": None, "baseline": 1, "continued": {"success": True}}

        cond = evaluate_condition(
            [row_fork, row_missed, row_unpert],
            clean_wm,
            ood_wm,
            bank,
            torch.device("cpu"),
            k_nn=5,
            primary_model="ood_wm",
            mode_name="eef_impulse",
        )
        self.assertEqual(cond["n_episodes"], 3)
        self.assertEqual(cond["slipped_episodes"], 2)
        self.assertEqual(cond["n_forks"], 1)
        self.assertEqual(cond["post_pert_trigger_recall"], 0.5)
        self.assertEqual(cond["false_trigger_rate"], 0.0)
        self.assertIn("actually_perturbed_subset", cond)
        self.assertEqual(cond["actually_perturbed_subset"]["n_episodes"], 2)

        by_name = {r["method"]: r for r in cond["primary_rule_exo_k8_table"]}
        self.assertEqual(by_name["B0_Vanilla_DP"]["successes"], 1)
        self.assertEqual(by_name["Ours_Primary_Div12_FIFO_OODWM_13way"]["successes"], 2)
        self.assertEqual(by_name["A1_Div12_FIFO_CleanWM_13way"]["successes"], 1)
        self.assertEqual(by_name["B5_DP12_OODWM_13way"]["successes"], 1)
        self.assertEqual(cond["recovery_utilization_primary"], 1.0)

        chk = build_stage3_checklist({"eef_impulse": cond}, primary_model="ood_wm")
        self.assertEqual(chk["primary_method"], "Ours_Primary_Div12_FIFO_OODWM_13way")
        self.assertEqual(chk["perturbed_mode"], "eef_impulse")
        self.assertTrue(chk["c1_beats_fixed_noise_B2"])
        self.assertTrue(chk["c2_beats_random_B3_and_DP12"])
        self.assertTrue(chk["c3b_gain_ge_10pp_vs_vanilla"])


if __name__ == "__main__":
    unittest.main()
