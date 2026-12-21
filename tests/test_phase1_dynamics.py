"""Unit tests for Phase 1 Dynamics Improvement (A1 action sensitivity, A3 K8 vs K16)."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from hs_dp.models.forward_world_model import ActionConditionedWorldModel
from recovery.phase1_a1_action_sensitivity import compute_action_contrast_metrics
from recovery.phase1_cache import load_cached_post_slip_segments
from recovery.phase1_a3_horizon import (
    HORIZONS_K16,
    LongHorizonWorldModel,
    load_k16_world_model,
    populate_k16_norm_buffers,
)


class TestPhase1Dynamics(unittest.TestCase):
    def test_a1_action_contrast_perfect_vs_collapsed(self):
        rng = np.random.default_rng(0)
        target = rng.normal(0.0, 1.0, size=(12, 8))

        # Perfect model: factual MSE = 0, relative_diff_r2 = 1, relative_diff_cosine = 1, gain = 100%
        m_perf = compute_action_contrast_metrics(target, target, pred_mean_act=target.mean(axis=0))
        self.assertAlmostEqual(m_perf["factual_mse"], 0.0, places=6)
        self.assertAlmostEqual(m_perf["relative_diff_mse"], 0.0, places=6)
        self.assertAlmostEqual(m_perf["relative_diff_r2"], 1.0, places=6)
        self.assertAlmostEqual(m_perf["relative_diff_cosine"], 1.0, places=6)
        self.assertAlmostEqual(m_perf["action_gain_vs_mismatch_pct"], 100.0, places=4)
        self.assertAlmostEqual(m_perf["action_sensitivity_ratio"], 1.0, places=6)

        # Action-collapsed model (constant prediction = mean target): gain = 0%, sens = 0, rel_r2 = 0
        collapsed = np.repeat(target.mean(axis=0, keepdims=True), 12, axis=0)
        m_col = compute_action_contrast_metrics(collapsed, target)
        self.assertAlmostEqual(m_col["action_gain_vs_mismatch_pct"], 0.0, places=5)
        self.assertAlmostEqual(m_col["action_sensitivity_ratio"], 0.0, places=6)
        self.assertAlmostEqual(m_col["relative_diff_r2"], 0.0, places=5)

    def test_causal_head_ignores_future_dp_actions(self):
        model = LongHorizonWorldModel(4, 2, 7, hidden_dim=16).eval()
        history = [torch.randn(3, d) for d in (4, 4, 2, 2)]
        actions = torch.randn(3, 16, 7)
        ref = model.forward_k16_from_a8(*history, actions[:, :8])
        actions[:, 8:] += 50
        actual = model.forward_k16_from_a8(*history, actions)
        for a, b in zip(ref, actual):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_a3_cache_anti_leakage_guard(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad_cache.npz"
            np.savez(
                p,
                n_segments=np.array(1),
                segment_seeds=np.array([25]),
                exo_0=np.zeros((20, 4), dtype=np.float32),
                prop_0=np.zeros((20, 2), dtype=np.float32),
                act_0=np.zeros((20, 7), dtype=np.float32),
            )
            with self.assertRaises(ValueError):
                load_cached_post_slip_segments(p, "libero2")

    def test_a3_long_horizon_k16_model_and_causal_head(self):
        exo_dim, prop_dim = 6, 4
        base = ActionConditionedWorldModel(exo_dim=exo_dim, prop_dim=prop_dim, action_dim=7, horizons=(1, 4, 8), hidden_dim=32)
        k16 = LongHorizonWorldModel(exo_dim=exo_dim, prop_dim=prop_dim, action_dim=7, horizons=HORIZONS_K16, hidden_dim=32)

        rng = np.random.default_rng(2)
        tr_eps = [
            {
                "exo": rng.normal(size=(30, exo_dim)).astype(np.float32),
                "prop": rng.normal(size=(30, prop_dim)).astype(np.float32),
                "action": rng.uniform(-1, 1, size=(30, 7)).astype(np.float32),
            }
            for _ in range(3)
        ]
        populate_k16_norm_buffers(k16, base, tr_eps)
        self.assertTrue(torch.allclose(k16.d_exo_std_8, base.d_exo_std_8))
        self.assertTrue(torch.all(k16.d_exo_std_16 > 0))

        B = 4
        vp = torch.randn(B, exo_dim)
        vc = torch.randn(B, exo_dim)
        vn = torch.randn(B, exo_dim)
        pp = torch.randn(B, prop_dim)
        pc = torch.randn(B, prop_dim)
        pn = torch.randn(B, prop_dim)
        a16 = torch.randn(B, 16, 7)

        # Standard k=16 head (a_{0:15}) and strictly causal k16_from_a8 head (a_{0:7})
        l16, _, _ = k16.compute_horizon_loss(16, vp, vc, vn, pp, pc, pn, a16)
        la8, _, _ = k16.compute_k16_from_a8_loss(vp, vc, vn, pp, pc, pn, a16[:, :8])
        (l16 + la8).backward()
        self.assertTrue(torch.isfinite(l16) and torch.isfinite(la8))

        # Save & reload round-trip
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "k16.pt"
            torch.save(
                {
                    "exo_dim": exo_dim,
                    "prop_dim": prop_dim,
                    "action_dim": 7,
                    "horizons": HORIZONS_K16,
                    "hidden_dim": 32,
                    "dropout": 0.05,
                    "wrist_slice": None,
                    "model_state_dict": k16.state_dict(),
                },
                cp,
            )
            reloaded, _ = load_k16_world_model(str(cp), torch.device("cpu"))
            self.assertEqual(reloaded.horizons, HORIZONS_K16)


if __name__ == "__main__":
    unittest.main()
