"""Exercise shared-suffix accounting without loading the renderer."""
import unittest
from scripts.run_visual_forks import summarize


class TestVisualAccounting(unittest.TestCase):
    def test_shared_and_distinct(self):
        rows = [
            dict(onset=-1, abort=dict(success=False),
                 branches=dict(posterior=dict(shared_with="abort"),
                               forced=dict(shared_with="abort"))),
            dict(onset=10, abort=dict(success=True),
                 branches=dict(posterior=dict(shared_with="abort"),
                               forced=dict(success=False))),
            dict(onset=20, abort=dict(success=False),
                 branches=dict(posterior=dict(success=True),
                               forced=dict(shared_with="posterior"))),
        ]
        a, b = [summarize(rows, k) for k in ("posterior", "forced")]
        self.assertEqual((a["changed"], a["wins"], a["losses"]), (1, 1, 0))
        self.assertEqual((b["changed"], b["wins"], b["losses"]), (2, 1, 1))
        self.assertEqual((b["n"], b["perturbed"], b["delta_pp"]), (3, 2, 0.))
