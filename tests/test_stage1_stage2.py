"""Unit tests for Stage 1 & Stage 2 causal triggers, proposal parity, and FIFO proxy."""
from collections import deque
import unittest
import numpy as np

from recovery.proposals import (
    NOISY_S08_IDX,
    CausalTrigger,
    build_causal_fifo_proxy,
    build_diverse_12_from_dp01,
    build_noisy_s08_a,
)


class TestStage1Stage2(unittest.TestCase):
    def test_delay_triggers_strict_threshold_and_t9_guard(self):
        # Threshold crossings before t=9 or equal to tau must not trigger
        scores = [100.0] * 9 + [10.0, 10.1, 12.0, 11.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0]
        expected = {"delay0": 10, "delay2": 12, "delay4": 14, "delay8": 18}
        for mode, exp_t in expected.items():
            trig = CausalTrigger(mode, threshold=10.0, max_wait=8)
            fired_at = [t for t, s in enumerate(scores) if trig.update(t, s)]
            self.assertEqual(trig.first_alarm, 10, mode)
            self.assertEqual(fired_at, [exp_t], mode)

    def test_falling_edge_triggers_on_first_drop_after_alarm(self):
        # Alarm at t=10 (15.0 > 10.0), rises at t=11 (20.0), drops at t=12 (18.0 < 20.0) -> fires at t=12
        scores = [0.0] * 10 + [15.0, 20.0, 18.0, 12.0, 5.0]
        trig = CausalTrigger("falling_edge", threshold=10.0, max_wait=8)
        fired_at = [t for t, s in enumerate(scores) if trig.update(t, s)]
        self.assertEqual(trig.first_alarm, 10)
        self.assertEqual(fired_at, [12])

    def test_falling_edge_caps_at_max_wait_8_on_monotonic_rise(self):
        # Alarm at t=10, keeps strictly rising -> must fire at t_a + 8 = 18
        scores = [0.0] * 10 + [11.0 + i for i in range(15)]
        trig = CausalTrigger("falling_edge", threshold=10.0, max_wait=8)
        fired_at = [t for t, s in enumerate(scores) if trig.update(t, s)]
        self.assertEqual(trig.first_alarm, 10)
        self.assertEqual(fired_at, [18])

    def test_noisy_s08_a_exact_parity_with_diverse12(self):
        rng = np.random.default_rng(7)
        dp0 = rng.uniform(-0.5, 0.5, size=(8, 7)).astype(np.float32)
        dp1 = rng.uniform(-0.5, 0.5, size=(8, 7)).astype(np.float32)
        act_std = np.array([0.2, 0.3, 0.3, 0.05, 0.1, 0.1, 1.0], dtype=np.float32)
        q = deque([dp0[0], dp0[1]])
        div12 = build_diverse_12_from_dp01(dp0, dp1, q, dp0[0], act_std, seed=410003)
        n3_direct = build_noisy_s08_a(dp0, act_std, seed=410003)
        np.testing.assert_array_equal(div12[NOISY_S08_IDX], n3_direct)
        # Gripper channel must remain untouched in noisy_s08_a
        np.testing.assert_array_equal(n3_direct[:, 6], np.clip(dp0[:, 6], -1.0, 1.0))

    def test_causal_fifo_proxy_queue_cases(self):
        dp0 = np.arange(56, dtype=np.float32).reshape(8, 7)
        pending = -np.ones((8, 7), dtype=np.float32) * 5.0
        # queue == 0 -> exact dp0
        np.testing.assert_array_equal(build_causal_fifo_proxy(pending, 0, dp0), dp0)
        # queue == 8 -> exact pending
        np.testing.assert_array_equal(build_causal_fifo_proxy(pending, 8, dp0), pending)
        # queue == 3 -> first 3 from pending, last 5 from dp0[3:8]
        p3 = build_causal_fifo_proxy(pending, 3, dp0)
        np.testing.assert_array_equal(p3[:3], pending[:3])
        np.testing.assert_array_equal(p3[3:], dp0[3:])


if __name__ == "__main__":
    unittest.main()
