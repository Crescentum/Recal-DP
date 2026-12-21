"""Unit tests for Phase 2 Progress-Aware Scoring (B0 / B1 / B2 / B3) and exact objective J(a)."""
import unittest
import numpy as np
import torch

from hs_dp.models.forward_world_model import ActionConditionedWorldModel
from recovery.gate2_manifold import knn_distance
from recovery.phase2_eval_scoring import evaluate_scoring_track, pool_track_reports
from recovery.phase2_progress_scoring import (
    ProgressAwareScorer,
    ScoreConfig,
    build_local_bank_mask,
    compute_objective_j,
    default_phase2_configs,
)


def _build_synthetic_bank(exo_dim: int = 4, prop_dim: int = 2, n_per_stage: int = 20):
    """Create a 5-stage synthetic expert bank along a clean 1D trajectory embedded in exo_dim."""
    exo_list, prop_list, sid_list, p_stage_list, p_time_list = [], [], [], [], []
    total = 5 * n_per_stage
    idx = 0
    for s in range(5):
        for j in range(n_per_stage):
            g = j / float(max(1, n_per_stage - 1))
            prog_s = (s + g) / 5.0
            prog_t = idx / float(total - 1)
            v = np.zeros(exo_dim, dtype=np.float32)
            v[0] = prog_s * 10.0  # monotone coordinate along expert manifold
            p = np.zeros(prop_dim, dtype=np.float32)
            exo_list.append(v)
            prop_list.append(p)
            sid_list.append(s)
            p_stage_list.append(prog_s)
            p_time_list.append(prog_t)
            idx += 1
    exo = torch.from_numpy(np.stack(exo_list))
    prop = torch.from_numpy(np.stack(prop_list))
    return {
        "frame": torch.arange(total),
        "demo": torch.zeros(total,dtype=torch.long),
        "prev_exo": exo[(torch.arange(total)-1).clamp(min=0)],
        "prev_joint": torch.cat([exo,prop],dim=-1)[(torch.arange(total)-1).clamp(min=0)],
        "exo": exo,
        "prop": prop,
        "joint": torch.cat([exo, prop], dim=-1),
        "stage_id": torch.tensor(sid_list, dtype=torch.long),
        "prog_stage": torch.tensor(p_stage_list, dtype=torch.float32),
        "prog_time": torch.tensor(p_time_list, dtype=torch.float32),
    }


class TestPhase2ProgressScoring(unittest.TestCase):
    def test_exact_formula_raw_and_zscore(self):
        d = np.array([0.40, 0.50, 0.45], dtype=np.float64)
        dp = np.array([-0.10, 0.20, 0.05], dtype=np.float64)
        u = np.array([0.10, 0.20, 0.80], dtype=np.float64)

        cfg = ScoreConfig(name="test_raw", alpha=1.5, beta=0.5, scale_mode="raw")
        j = compute_objective_j(d, dp, u, cfg)
        expected = d - 1.5 * dp + 0.5 * u
        np.testing.assert_allclose(j, expected, atol=1e-12)
        # Candidate 1 has highest progress (+0.20) & modest u -> lowest J
        self.assertEqual(int(np.argmin(j)), 1)

        # Excess-over-FIFO uncertainty mode on 13 candidates
        d13 = np.ones(13) * 0.5
        dp13 = np.zeros(13)
        u13 = np.full(13, 0.2)
        u13[12] = 0.3  # FIFO uncertainty = 0.3
        u13[0] = 0.1   # lower than FIFO -> excess = 0.0
        u13[1] = 0.9   # higher than FIFO -> excess = 0.6
        cfg_ex = ScoreConfig(name="test_ex", alpha=0.0, beta=1.0, scale_mode="raw", uncertainty_mode="excess_over_fifo")
        j13 = compute_objective_j(d13, dp13, u13, cfg_ex)
        self.assertAlmostEqual(j13[0], 0.5, places=6)
        self.assertAlmostEqual(j13[12], 0.5, places=6)
        self.assertAlmostEqual(j13[1], 1.1, places=6)

    def test_local_masks_and_global_fallback(self):
        bank = _build_synthetic_bank()
        # Progress window around P_t=0.50 with [-0.15, +0.25] -> [0.35, 0.75]
        cfg_p = ScoreConfig(name="p", locality="progress", progress_type="stage", prog_back=0.15, prog_fwd=0.25)
        mask_p = build_local_bank_mask(bank, curr_prog=0.50, curr_stage=2, cfg=cfg_p)
        kept_p = bank["prog_stage"][mask_p]
        self.assertTrue(bool((kept_p >= 0.35 - 1e-6).all() and (kept_p <= 0.75 + 1e-6).all()))

        # Stage window around c_t=2 with stage_back=0, stage_fwd=1 -> stages {2, 3}
        cfg_s = ScoreConfig(name="s", locality="stage", stage_back=0, stage_fwd=1)
        mask_s = build_local_bank_mask(bank, curr_prog=0.50, curr_stage=2, cfg=cfg_s)
        kept_s = set(bank["stage_id"][mask_s].tolist())
        self.assertEqual(kept_s, {2, 3})

        # Global fallback when mask is empty (< k_nn)
        scorer = ProgressAwareScorer(bank, torch.device("cpu"))
        cfg_empty = ScoreConfig(name="empty", locality="stage_progress", prog_back=0.0, prog_fwd=0.0, stage_back=0, stage_fwd=0)
        # Put current state far in stage 2 where exact equality window has <5 points
        sb = {
            "curr_exo": np.array([[5.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            "next_exo": np.array([[5.5, 0.0, 0.0, 0.0], [4.5, 0.0, 0.0, 0.0]], dtype=np.float32),
            "unc_exo": np.zeros(2, dtype=np.float64),
        }
        out = scorer.score_states(sb, cfg_empty)
        self.assertTrue(out["fell_back_global"])
        self.assertTrue(np.isfinite(out["J"]).all())

    def test_b0_parity_and_b1_b2_b3_behavioral_shifts(self):
        bank = _build_synthetic_bank(exo_dim=4, prop_dim=2, n_per_stage=20)
        scorer = ProgressAwareScorer(bank, torch.device("cpu"))

        # Current state sits at stage 2 (x0 = 5.0 -> P_t ~ 0.50).
        # Candidate 0: regresses cleanly onto stage 0 manifold (x0 = 0.5 -> P ~ 0.05, tiny global dist, huge local dist!)
        # Candidate 1: advances cleanly onto stage 3 (x0 = 6.5 -> P ~ 0.65, small local dist, positive Delta_P, low U)
        # Candidate 2: same state as Candidate 1, but VERY HIGH uncertainty U = 2.0
        sb = {
            "curr_exo": np.array([[5.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            "next_exo": np.array([
                [0.5, 0.0, 0.0, 0.0],   # cand 0: stage 0 (far in stage/progress, zero manifold offset)
                [6.5, 0.15, 0.0, 0.0],  # cand 1: stage 3 (advances progress, tiny offset, low U)
                [6.5, 0.10, 0.0, 0.0],  # cand 2: stage 3 (slightly closer, but huge U!)
            ], dtype=np.float32),
            "unc_exo": np.array([0.05, 0.05, 2.00], dtype=np.float64),
        }

        # B0 Global kNN parity check: picks cand 0 (exact zero offset on stage 0 manifold!)
        cfg_b0 = ScoreConfig(name="B0_global_knn", locality="global", alpha=0.0, beta=0.0, scale_mode="raw")
        r_b0 = scorer.score_states(sb, cfg_b0)
        direct_d = knn_distance(torch.from_numpy(sb["next_exo"]), bank["exo"], k_nn=5)
        np.testing.assert_allclose(r_b0["d_local"], direct_d, atol=1e-5)
        self.assertEqual(r_b0["chosen_idx"], 0)

        # B1 Local Stage kNN (stages 2..3): rejects cand 0 (stage 0 is far from local bank!), picks cand 2 (closest in stage 3)
        cfg_b1 = ScoreConfig(name="B1_stage", locality="stage", stage_back=0, stage_fwd=1, alpha=0.0, beta=0.0, scale_mode="raw")
        r_b1 = scorer.score_states(sb, cfg_b1)
        self.assertEqual(r_b1["curr_stage"], 2)
        self.assertEqual(r_b1["chosen_idx"], 2)

        # B2 Progress term: between cand 1 (Delta_P > 0) and a backward-in-local-window cand
        sb_prog = {
            "curr_exo": np.array([[5.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            "next_exo": np.array([
                [4.0, 0.0, 0.0, 0.0],   # cand 0: retreats to P=0.40 (Delta_P = -0.10)
                [6.0, 0.10, 0.0, 0.0],  # cand 1: advances to P=0.60 (Delta_P = +0.10)
            ], dtype=np.float32),
            "unc_exo": np.zeros(2, dtype=np.float64),
        }
        r_b1_p = scorer.score_states(sb_prog, ScoreConfig(name="b1", locality="progress", alpha=0.0, beta=0.0, scale_mode="raw"))
        r_b2_p = scorer.score_states(sb_prog, ScoreConfig(name="b2", locality="progress", alpha=1.0, beta=0.0, scale_mode="raw"))
        self.assertEqual(r_b1_p["chosen_idx"], 0)  # B1 prefers closer backward state
        self.assertEqual(r_b2_p["chosen_idx"], 1)  # B2 flips to forward-progressing state!

        # B3 Uncertainty penalty: on `sb`, adding beta=0.5 penalizes high-U cand 2 and selects safe cand 1!
        cfg_b3 = ScoreConfig(name="B3_unc", locality="stage", stage_back=0, stage_fwd=1, alpha=1.0, beta=0.5, scale_mode="raw")
        r_b3 = scorer.score_states(sb, cfg_b3)
        self.assertEqual(r_b3["chosen_idx"], 1)

    def test_end_to_end_eval_and_pooling(self):
        exo_dim, prop_dim = 4, 2
        bank = _build_synthetic_bank(exo_dim=exo_dim, prop_dim=prop_dim, n_per_stage=15)
        scorer = ProgressAwareScorer(bank, torch.device("cpu"))
        wm = ActionConditionedWorldModel(exo_dim=exo_dim, prop_dim=prop_dim, action_dim=7, horizons=(1, 4, 8), hidden_dim=16).eval()

        # Synthetic 2-episode dataset (1 fork, 1 non-fork)
        tgt8 = np.zeros((12, exo_dim + prop_dim), dtype=np.float32)
        tgt8[11, 0] = 1.5  # prim_reverse_cmd moves forward
        row_fork = {
            "seed": 25,
            "mode": "slip",
            "baseline": 0,
            "intervention": 40,
            "queue": 3,
            "y_div12": np.array([0] * 11 + [1], dtype=np.int64),
            "data": {
                "context": np.concatenate([
                    np.array([5.0, 0, 0, 0, 0, 0], dtype=np.float32),
                    np.array([5.0, 0, 0, 0, 0, 0], dtype=np.float32),
                ]),
                "div12_actions": np.zeros((12, 8, 7), dtype=np.float32),
                "dp12_actions": np.zeros((12, 8, 7), dtype=np.float32),
                "pending": np.zeros((8, 7), dtype=np.float32),
                "scale8": np.ones(exo_dim + prop_dim, dtype=np.float32),
                "div12_target8": tgt8,
            },
        }
        row_nofork = {"seed": 26, "mode": "slip", "baseline": 1, "intervention": None}
        cfgs = default_phase2_configs()

        r_real = evaluate_scoring_track([row_fork, row_nofork], scorer, cfgs, wm, torch.device("cpu"), wm_model=None)
        r_wm = evaluate_scoring_track([row_fork, row_nofork], scorer, cfgs, wm, torch.device("cpu"), wm_model=wm)
        self.assertIn("B0_global_knn", r_real["rules"])
        self.assertIn("13way", r_wm["rules"]["B0_global_knn"])
        self.assertIn("2way_fifo_vs_reverse", r_wm["rules"]["B0_global_knn"])

        pooled = pool_track_reports({"ds1": r_wm}, {"ds1": r_wm}, ["ds1"], pool_mode="13way")
        self.assertEqual(pooled["n_total"], 2)
        last = cfgs[-1].name
        self.assertNotIn(last, r_real["rules"])
        self.assertNotIn("12way", r_wm["rules"][last])
        self.assertIn("13way", r_wm["rules"][last])
        self.assertEqual(r_wm["rules"]["B0_global_knn"]["12way"]["n_mixed_forks"], 1)
        self.assertEqual(len(r_wm["rules"]["B1_history_segments_time"]["decisions"][0]["anchors"]), 5)
        import json
        from recovery.phase2_eval_scoring import strip_private
        json.dumps(strip_private(r_wm), allow_nan=False)
        for mode in ("12way", "13way", "2way_fifo_vs_reverse"):
            res = pool_track_reports({"L2": r_wm,"L3": r_wm},None,["L2","L3"],mode)
            self.assertEqual(res["n_total"],4)
        self.assertEqual(pool_track_reports({"L2": r_wm},None,["L2","L3"]), {})
        tgt8[0,0] = np.nan
        partial = evaluate_scoring_track([row_fork,row_nofork],scorer,cfgs,wm,torch.device("cpu"))
        self.assertEqual(partial["n_episodes"],1)
        self.assertEqual(partial["excluded_incomplete_seeds"],[25])
        self.assertIn("c3_criteria_check", pooled["rules"]["B0_global_knn"])


if __name__ == "__main__":
    unittest.main()
