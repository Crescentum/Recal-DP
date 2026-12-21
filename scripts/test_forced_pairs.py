"""Forced rollback must differ from the posterior rule even at tiny prior mass."""
import unittest
from copy import deepcopy

import numpy as np

from hs_dp.controller.stage_correction import LowdimRecovery
from scripts.run_oracle_pairs import StepLog, verify
from scripts.test_stage_correction import FakeHigh, FakePolicy
from scripts.test_stage_rollout import trial


class TestForced(unittest.TestCase):
    def test_one_step_and_floor(self):
        for s, floor, expected in [(3, 2, 2), (1, 0, 0), (3, 0, 2), (2, 2, 2), (0, 0, 0)]:
            for arm in [False, True]:
                ctrl = LowdimRecovery(FakeHigh(), FakePolicy(), enable_rollback=False,
                                      enable_chunk_abort=False)
                ctrl.current_stage = ctrl.max_stage_reached = s
                ctrl.stage_floor = floor
                ctrl.completed_mask[:s] = 1
                ctrl.action_queue.append(np.ones(7) * 9)
                action, ev = ctrl.decide(np.zeros(50), 8, True, arm, .99, force_one=True)
                self.assertEqual(ev["candidate"], expected)
                self.assertEqual(ev["dropped"], 1)
                self.assertEqual(action[0], expected if arm else s)
                self.assertEqual(ctrl.stage_floor, floor)
                self.assertEqual(ctrl.max_stage_reached, s)
                self.assertTrue(np.all(ctrl.completed_mask[:floor] == 1))

    def test_strict_pre_action_observation(self):
        a = trial("stage_oracle_abort")["episodes"][0]
        b = trial("stage_oracle_correct")["episodes"][0]
        left = StepLog()
        for t in range(16):
            left(np.array([t]), np.ones(7))
        right = deepcopy(left)
        right.commands[15][0] = 2
        self.assertEqual(verify(a,b,left,right,"forced"), 1.)
        right.frames[15]["obs"] = b"changed"
        with self.assertRaisesRegex(ValueError, "field=obs"):
            verify(a,b,left,right,"forced")
        right = deepcopy(left)
        right.commands[14][0] = 5
        with self.assertRaisesRegex(ValueError, "action"):
            verify(a,b,left,right,"forced")
