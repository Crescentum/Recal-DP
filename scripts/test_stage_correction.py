"""Run with python -m unittest scripts.test_stage_correction."""
import unittest

import numpy as np
import torch
from hs_dp.controller.stage_correction import (
    LowdimRecovery, VisualRecovery, VanillaController, SurpriseGate, oracle_time,
)


class FakeHigh:
    def predict_with_floor(self, *args):
        return np.eye(5)[3], .3, np.array([.1, .05, .55, .2, .1])


class FakePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def predict_action(self, obs, stage_id=None, guidance_scale=None):
        token = stage_id.item() if stage_id is not None else -1
        return {"action": torch.full((1, 8, 7), float(token))}


class TestRecovery(unittest.TestCase):
    def test_timing(self):
        self.assertEqual([t for t in range(35) if oracle_time(t, 20, 0)], [28])
        self.assertFalse(oracle_time(28, 20, 1))
        self.assertFalse(oracle_time(7, -1, 0))

    def test_gate(self):
        g = SurpriseGate(10., cooldown=4)
        self.assertEqual([t for t in range(16)
                          if g.update(t, 0 if t in (11, 14) else 10)], [9, 15])

    def test_both_modalities(self):
        for cls in (LowdimRecovery, VisualRecovery):
            obs = (np.zeros(50) if cls is LowdimRecovery else
                   dict(agentview_rgb=np.zeros((3, 4, 4)), eye_in_hand_rgb=np.zeros((3, 4, 4)),
                        proprio=np.zeros(8)))
            for fire, correct, mass, expected in (
                    (False, False, .4, 9), (True, False, .4, 3),
                    (True, True, .4, 2), (True, True, .6, 3)):
                ctrl = cls(FakeHigh(), FakePolicy(), enable_rollback=False, enable_chunk_abort=False)
                ctrl.current_stage = ctrl.max_stage_reached = 3
                ctrl.completed_mask[:3] = 1
                ctrl.stage_floor = 2
                ctrl.action_queue.append(np.full(7, 9))
                act, e = ctrl.decide(obs, 10, fire, correct, mass)
                self.assertEqual(act[0], expected)
                if fire:
                    self.assertEqual(e["dropped"], 1)
                    self.assertEqual(len(ctrl.action_queue), 7)
                    self.assertEqual(ctrl.completed_mask[2], float(expected == 3))
                    np.testing.assert_array_equal(ctrl.mask_history[-1], ctrl.completed_mask)
                    self.assertEqual(ctrl.max_stage_reached, 3)
                    self.assertEqual(ctrl.stage_floor, 2)

    def test_floor_blocks_rollback(self):
        ctrl = LowdimRecovery(FakeHigh(), FakePolicy(), enable_rollback=False, enable_chunk_abort=False)
        ctrl.current_stage = ctrl.stage_floor = 2
        act, e = ctrl.decide(np.zeros(50), 0, True, True, .01)
        self.assertEqual(act[0], 2)
        self.assertEqual(e["prior_mass"], 0)
        self.assertEqual(ctrl.retry_count, 0)

    def test_vanilla(self):
        ctrl = VanillaController(FakePolicy(), "cpu")
        for t in range(2):
            action, e = ctrl.decide(np.zeros(50), t, t == 1, False, .4)
        self.assertEqual(e["dropped"], 7)
        self.assertEqual(action[0], -1)
