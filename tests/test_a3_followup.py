"""Unit tests for the A3 Follow-Up Plan modules (Steps 1–3 and C1)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from recovery.a3_step1_audit import classify_episode_bucket, locate_first_drift
from recovery.a3_step2_expand import (
    DIV_NAMES,
    REVERSE_IDX,
    evaluate_step2_decision_gate,
    merge_task_records,
)
from recovery.a3_step3_b_crossval import (
    _true_two_way_choice,
    frozen_step3_configs,
    predict_k8_or_causal_k16_bundle,
)
from recovery.c1_reverse_ablation import (
    build_forward_open_chunk,
    build_pause_open_chunk,
    build_reverse_keep_grip_chunk,
    build_reverse_open_chunk,
)
from recovery.phase1_a3_horizon import LongHorizonWorldModel
from recovery.phase2_progress_scoring import ProgressAwareScorer, ScoreConfig


class _DummyRefWM:
    def __init__(self, exo_dim: int, prop_dim: int):
        self.exo_dim = exo_dim
        self.prop_dim = prop_dim
        self.exo_mean = torch.zeros(exo_dim)
        self.exo_std = torch.ones(exo_dim)
        self.prop_mean = torch.zeros(prop_dim)
        self.prop_std = torch.ones(prop_dim)


def _write_fake_a3_ep(root: Path, task: str, seed: int, mode: str, fork: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = root / "config.json"
    if not cfg.exists():
        from recovery.a3_step2_expand import TASKS, HORIZONS_K16
        cfg.write_text(json.dumps({"task": task, "trigger": "falling_edge", "start": 25, "n": 25,
                                   "mode": mode, "protocol": "phase1_a3_k16_collection_v2",
                                   "perturbation": "slip", "frozen_threshold": TASKS[task][2],
                                   "diverse_names": DIV_NAMES, "horizons": list(HORIZONS_K16)}))
    row = {
        "task": task,
        "mode": mode,
        "trigger_mode": "falling_edge",
        "seed": seed,
        "perturbation": "none" if mode == "clean" else "slip",
        "intervention": 10 if fork else None,
        "verified": True if fork else None,
        "queue": 4 if fork else None,
        "override_remaining": 0 if fork else None,
        "state_sha256": f"sha_{seed}" if fork else None,
        "continued": {"success": seed % 2 == 0, "steps": 50},
    }
    if fork:
        row["div12_candidates"] = [{"name": nm, "success": (i == REVERSE_IDX)} for i, nm in enumerate(DIV_NAMES)]
        np.savez(
            root / f"{seed}_{mode}.npz",
            context=np.zeros(24, dtype=np.float32),
            div12_actions=np.zeros((12, 8, 7), dtype=np.float32),
            div12_actions16=np.zeros((12, 16, 7), dtype=np.float32),
            pending=np.zeros((8, 7), dtype=np.float32),
            scale1=np.ones(12, dtype=np.float32),
            scale4=np.ones(12, dtype=np.float32),
            scale8=np.ones(12, dtype=np.float32),
            scale16=np.ones(12, dtype=np.float32),
            div12_target1=np.zeros((12, 12), dtype=np.float32),
            div12_target4=np.zeros((12, 12), dtype=np.float32),
            div12_target8=np.zeros((12, 12), dtype=np.float32),
            div12_target16=np.zeros((12, 12), dtype=np.float32),
        )
    (root / f"{seed}_{mode}.json").write_text(json.dumps(row))


class TestA3FollowUp(unittest.TestCase):
    # ---- Step 1 tests ----
    def test_step1_classify_all_five_buckets(self):
        y_none = np.zeros(12, dtype=np.int64)
        y_rev = np.zeros(12, dtype=np.int64)
        y_rev[REVERSE_IDX] = 1
        y_other = np.zeros(12, dtype=np.int64)
        y_other[0] = 1

        self.assertEqual(classify_episode_bucket(0, 1, y_rev)[0], "reverse_only_win")
        self.assertEqual(classify_episode_bucket(1, 0, y_none)[0], "fifo_only_win")
        self.assertEqual(classify_episode_bucket(1, 1, y_rev)[0], "both_win")
        bkt, winners = classify_episode_bucket(0, 0, y_other)
        self.assertEqual(bkt, "both_fail_other_saves")
        self.assertEqual(winners, [DIV_NAMES[0]])
        self.assertEqual(classify_episode_bucket(0, 0, y_none)[0], "all_pool_fail")

    def test_step1_locate_first_drift(self):
        base = {
            "reset_state_sha256": "rs1",
            "reset_obs_sha256": "ro1",
            "triggered": True,
            "fork": {"intervention": 2, "state_sha256": "fs1"},
            "replan_events": [{"t": 0, "hist_sha16": "h0", "chunk_sha16": "c0"}],
            "step_scores": [
                {"t": 0, "score": 1.0, "feat_sha": "f0", "onset": -1, "ov": 0},
                {"t": 1, "score": 2.0, "feat_sha": "f1", "onset": -1, "ov": 0},
                {"t": 2, "score": 6.0, "feat_sha": "f2", "onset": 1, "ov": 0},
            ],
        }
        self.assertTrue(locate_first_drift(base, base, threshold=5.0)["identical"])

        # Reset state drift
        d_reset = dict(base, reset_state_sha256="rs2")
        r = locate_first_drift(base, d_reset, threshold=5.0)
        self.assertFalse(r["identical"])
        self.assertEqual(r["first_drift_stage"], "env_reset_state")

        # DP sampling nondeterminism at t=0
        d_dp = dict(base, replan_events=[{"t": 0, "hist_sha16": "h0", "chunk_sha16": "c_diff"}])
        r = locate_first_drift(base, d_dp, threshold=5.0)
        self.assertEqual(r["first_drift_stage"], "dp_sample_output")
        self.assertEqual(r["first_drift_t"], 0)

    def test_audit_gate(self):
        from recovery.a3_step2_expand import verify_audit, verify_pair
        seeds = {str(i): {"repeat_checks": [{"identical": True}]} for i in range(25, 30)}
        report = {"reset_protocol": "fresh_scene_v1", "repeats": 2, "tasks": {"libero2": {"seeds": seeds}}}
        verify_audit(report, "libero2")
        seeds["26"]["repeat_checks"][0]["identical"] = False
        with self.assertRaises(ValueError):
            verify_audit(report, "libero2")
        with self.assertRaises(ValueError):
            verify_pair([{"seed": 26, "scene_sha256": "a"}], [{"seed": 26, "scene_sha256": "b"}])

    def test_no_fork_is_not_pairable(self):
        from recovery.a3_step1_audit import compare_against_saved_record
        with tempfile.TemporaryDirectory() as tmp:
            _write_fake_a3_ep(Path(tmp), "libero2", 25, "slip")
            result = compare_against_saved_record({"fork": None, "no_fork_success": False, "onset_final": -1}, Path(tmp), 25)
            self.assertFalse(result["strictly_pairable"])
            self.assertTrue(result["no_fork_outcome_match"])

    def test_bad_clean_and_corrupted_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            _write_fake_a3_ep(p, "libero2", 25, "clean", True)
            path = p/"25_clean.json"
            data = json.loads(path.read_text())
            for changes in ({"perturbation": "slip"}, {"npz_sha256": "bad"}, {"threshold": 0.0}):
                path.write_text(json.dumps(dict(data, **changes)))
                with self.assertRaises(ValueError):
                    merge_task_records("libero2", [p], "clean", 25, 1, allow_partial=True)

    def test_step2_merge_task_records_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "pilot"
            d2 = Path(tmp) / "expand"
            for s in (25, 26):
                _write_fake_a3_ep(d1, "libero2", s, "slip", fork=True)
            for s in (27, 28, 29):
                _write_fake_a3_ep(d2, "libero2", s, "slip", fork=False)

            rows, man = merge_task_records("libero2", [d1, d2], "slip", start=25, n=5)
            self.assertEqual([r["seed"] for r in rows], [25, 26, 27, 28, 29])
            self.assertEqual(len(man), 5)

            # Missing seed rejected unless allow_partial=True
            with self.assertRaises(ValueError):
                merge_task_records("libero2", [d1], "slip", start=25, n=5, allow_partial=False)
            partial_rows, _ = merge_task_records("libero2", [d1], "slip", start=25, n=5, allow_partial=True)
            self.assertEqual(len(partial_rows), 2)

            # Duplicate seed across dirs rejected
            _write_fake_a3_ep(d2, "libero2", 26, "slip", fork=False)
            with self.assertRaises(ValueError):
                merge_task_records("libero2", [d1, d2], "slip", start=25, n=5)

    def test_step2_decision_gate_thresholds(self):
        def _mk_task(k8, k16, n=25):
            return {
                "n_episodes": n,
                "baselines": {"FIFO": {"successes": 24}},
                "models": {
                    "ood_final": {
                        "wm_k8": {"13way": {"successes": k8}},
                        "wm_k16_causal_a8": {"13way": {"successes": k16}},
                    }
                },
            }

        for clean in ({}, {"libero2": _mk_task(24,24)}):
            incomplete = evaluate_step2_decision_gate({"libero2": _mk_task(12,17)}, clean)
            self.assertFalse(incomplete["adopt_k16_over_k8"])
            self.assertIsNone(incomplete["recommended_horizon"])
        g_pass = evaluate_step2_decision_gate(
            {"libero2": _mk_task(15, 16), "libero3": _mk_task(15, 16)},
            {"libero2": _mk_task(24, 23), "libero3": _mk_task(24, 24)},
        )
        self.assertTrue(g_pass["adopt_k16_over_k8"])
        self.assertEqual(g_pass["recommended_horizon"], "k16_causal_a8")

        # Fail: pooled +2 but one task dropped (-1 and +3)
        g_drop = evaluate_step2_decision_gate(
            {"libero2": _mk_task(15, 14), "libero3": _mk_task(15, 18)},
            {"libero2": _mk_task(24, 24), "libero3": _mk_task(24, 24)},
        )
        self.assertFalse(g_drop["adopt_k16_over_k8"])

        # Fail: clean net loss = 2 (> 1)
        g_clean = evaluate_step2_decision_gate(
            {"libero2": _mk_task(15, 17), "libero3": _mk_task(15, 16)},
            {"libero2": _mk_task(24, 22), "libero3": _mk_task(24, 24)},
        )
        self.assertFalse(g_clean["adopt_k16_over_k8"])
        self.assertEqual(g_clean["clean_net_loss_episodes"], 2)

    # ---- Step 3 tests ----
    def test_step3_causal_k16_strict_causality_and_keys(self):
        torch.manual_seed(0)
        exo_dim, prop_dim = 8, 4
        m = LongHorizonWorldModel(exo_dim=exo_dim, prop_dim=prop_dim, action_dim=7, hidden_dim=32)
        m.eval()
        ref = _DummyRefWM(exo_dim, prop_dim)

        ctx = np.random.randn(2 * (exo_dim + prop_dim)).astype(np.float32)
        a16_1 = np.random.randn(13, 16, 7).astype(np.float32)
        a16_2 = a16_1.copy()
        a16_2[:, 8:, :] += 99.0  # Mutate future actions a_{8:15} dramatically

        b1 = predict_k8_or_causal_k16_bundle(m, ctx, a16_1, horizon=16, device=torch.device("cpu"), reference=ref)
        b2 = predict_k8_or_causal_k16_bundle(m, ctx, a16_2, horizon=16, device=torch.device("cpu"), reference=ref)
        for key in ("prev_exo", "prev_joint", "curr_exo", "curr_joint", "next_exo", "next_joint", "unc_exo", "unc_joint"):
            self.assertIn(key, b1)
            np.testing.assert_allclose(b1[key], b2[key], atol=1e-6)
        self.assertEqual(b1["next_exo"].shape, (13, exo_dim))
        self.assertEqual(b1["prev_exo"].shape, (1, exo_dim))

    def test_step3_two_way_zscore_alpha05_cannot_flip_strict_distance_order(self):
        # Mathematical invariant from Step 3 plan: for 2 candidates with distinct distances,
        # zscore(d) differs by 2.0 while 0.5 * zscore(delta_p) can shift by at most 1.0!
        cfgs = {c.name: c for c in frozen_step3_configs()}
        cfg_b1 = cfgs["B1_history_segments_time"]
        cfg_b2 = cfgs["B2_history_segments_time_a0.5"]

        d_loc = np.zeros(13, dtype=np.float64)
        dp = np.zeros(13, dtype=np.float64)
        u = np.zeros(13, dtype=np.float64)
        # Reverse has slightly larger distance than FIFO, even with HUGE progress advantage
        d_loc[REVERSE_IDX] = 1.001
        d_loc[12] = 1.000
        dp[REVERSE_IDX] = +10.0
        dp[12] = -10.0

        res13 = {"fell_back_global": False, "d_local": d_loc, "delta_p": dp, "uncertainty": u}
        c_b1, _ = _true_two_way_choice(res13, cfg_b1)
        c_b2, _ = _true_two_way_choice(res13, cfg_b2)
        self.assertEqual(c_b1, 12)
        self.assertEqual(c_b2, 12)

    # ---- C1 mechanism controls ----
    def test_c1_reverse_mechanism_control_chunks(self):
        last_cmd = np.array([0.8, -0.5, 1.5, 0.3, -0.2, 0.1, 0.75], dtype=np.float32)
        dp0 = np.zeros((8, 7), dtype=np.float32)

        rev = build_reverse_open_chunk(last_cmd, dp0)
        fwd = build_forward_open_chunk(last_cmd, dp0)
        keep = build_reverse_keep_grip_chunk(last_cmd, dp0)
        pause = build_pause_open_chunk()

        # Exact opposite xyz with ±0.6 clipping
        expected_rev_xyz = np.clip(-0.6 * last_cmd[:3], -0.6, 0.6)
        np.testing.assert_allclose(rev[:, :3], np.tile(expected_rev_xyz, (8, 1)), atol=1e-6)
        np.testing.assert_allclose(fwd[:, :3], -rev[:, :3], atol=1e-6)
        np.testing.assert_allclose(keep[:, :3], rev[:, :3], atol=1e-6)
        # Rotation zeroed for all controls
        for arr in (rev, fwd, keep, pause):
            np.testing.assert_allclose(arr[:, 3:6], 0.0, atol=1e-6)
        # Gripper semantics
        np.testing.assert_allclose(rev[:, 6], -1.0)
        np.testing.assert_allclose(fwd[:, 6], -1.0)
        np.testing.assert_allclose(pause[:, 6], -1.0)
        np.testing.assert_allclose(keep[:, 6], 0.75)

    def test_c1_controls_match_diverse_pool(self):
        from collections import deque
        from recovery.proposals import DIVERSE_SPECS, build_diverse_12_from_dp01

        dp0 = np.linspace(-1, 1, 56, dtype=np.float32).reshape(8, 7)
        for last in (None, dp0[-1]):
            chunks = build_diverse_12_from_dp01(
                dp0, -dp0, deque(), last, np.ones(7, dtype=np.float32), 25)
            pool = {name: chunk for (name, _), chunk in zip(DIVERSE_SPECS, chunks)}
            np.testing.assert_array_equal(build_reverse_open_chunk(last, dp0), pool["prim_reverse_cmd"])
            np.testing.assert_array_equal(build_pause_open_chunk(), pool["prim_pause_settle"])


if __name__ == "__main__":
    unittest.main()
