"""End-to-end intervention tests with a deterministic miniature rollout."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import torch

from hs_dp.controller.stage_correction import LowdimRecovery
from hs_dp.eval_stage_correction import rollout
from scripts.audit_stage_pairs import audit
from scripts.test_stage_correction import FakePolicy


class Env:
    def seed(self, seed):
        self.seed_id = seed

    def reset(self):
        self.t = 0
        self.perturbation_step = -1
        self.slip_steps_remaining = 0
        return np.zeros(50)

    def step(self, action):
        self.t += 1
        if self.slip_steps_remaining:
            self.slip_steps_remaining -= 1
        if self.t == 7:
            self.perturbation_step = self.t
            self.slip_steps_remaining = 8
        # Only token 0 at the first post-slip decision is rewarded.
        done = self.t == 16
        return np.zeros(50), float(done and action[0] == 0), done, {}


class High:
    def predict_with_floor(self, *args):
        return np.eye(5)[1], .6, np.eye(5)[0]


class Monitor:
    def reset(self):
        self.actions = 0

    def observe(self, v, p):
        return {"wm_exo_k8": 5. if self.actions == 10 else 0.}

    def record_action(self, act):
        self.actions += 1


def trial(arm, mass=.4):
    ctrl = LowdimRecovery(High(), FakePolicy(), enable_rollback=False, enable_chunk_abort=False)
    cfg = dict(task="tool_hang", limit=16, variant=arm, start=1, n=1, min_mass=mass,
               threshold=5., cooldown=24)
    monitor = Monitor() if "_wm_" in arm else None
    r = rollout(cfg, 1, torch.device("cpu"), Env(), ctrl, None, monitor)
    return dict(config=cfg, episodes=[r])


class TestMatchedRollout(unittest.TestCase):
    def test_paired_oracle(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            d = root / "1"
            d.mkdir()
            for arm in ("stage_oracle_abort", "stage_oracle_correct"):
                data = trial(arm)
                e = data["episodes"][0]["events"][0]
                self.assertEqual((e["t"], e["delay"], e["dropped"]), (15, 8, 1))
                path = d / (arm + ".json")
                path.write_text(json.dumps(data))
            self.assertEqual(audit(root)["wins"], 1)
            e["prefix"] = "mismatch"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                audit(root)

    def test_wm_fires_on_score_during_override(self):
        r = trial("stage_wm_correct")["episodes"][0]
        self.assertEqual([e["t"] for e in r["events"]], [10])
        self.assertEqual(r["events"][0]["after"], 0)

    def test_ungated(self):
        r = trial("stage")["episodes"][0]
        self.assertEqual((r["chunks"], r["events"]), (2, []))
