import itertools
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from recovery import c1_experiments as run
from recovery import c1_metrics as metrics


def episode(seed=25, dp=(), extra=(11,), fifo=0):
    return dict(
        task="libero2",
        seed=seed,
        mode="slip",
        intervention=20,
        verified=True,
        queue=2,
        state_sha256="fork",
        override_remaining=3,
        continued=dict(success=fifo, actual_perturbation_step=16),
        dp12_candidates=[dict(name=f"dp_{i}", success=i in dp) for i in range(12)],
        div12_candidates=[
            dict(
                name=n, success=(i in dp if i < 2 else i in extra), shared_with=f"dp12_{i}" if i < 2 else None
            )
            for i, n in enumerate(metrics.NAMES)
        ],
        controls={k: dict(success=False) for k in metrics.CONTROLS},
        **run.command_metadata([0.1, 0, 0, 0, 0, 0, 1]),
    )


class C1SuiteTests(unittest.TestCase):
    def test_command_thresholds_and_fallback(self):
        for x, g, translated, gripping in [
            (1e-4, -0.92, False, False),
            (0.05, 0.0, True, False),
            (-0.049, 0.2, False, True),
        ]:
            raw = [x, 0.0, 0.0, 0.0, 0.0, 0.0, g]
            row = run.command_metadata(raw)
            self.assertEqual(row["last_cmd"], raw)
            self.assertIs(row["grip_distinct"], gripping)
            self.assertIs(row["translation_distinct"], translated)
            fallback = run.command_metadata(None, raw)
            self.assertIsNone(fallback["last_cmd"])
            self.assertEqual(fallback["reference_source"], "dp0")
            self.assertEqual(fallback["reference_cmd"], raw)
        with self.assertRaises(ValueError):
            run.command_metadata(np.full(7, np.nan))

    def test_collection_hash_excludes_reporting(self):
        paths = []
        with patch.object(run, "digest", side_effect=lambda p: paths.append(p.name) or "test"):
            run.source_hash()
        self.assertTrue({"c1_protocol.py", "c1_reverse_ablation.py", "shared_fork.py"} <= set(paths))
        self.assertFalse({"a3_step1_audit.py", "c1_metrics.py", "run_c1_suite.sh"} & set(paths))

    def test_missing_training_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Run train"):
                run.run(SimpleNamespace(action="calibrate", task="libero5", out=Path(tmp)))

    def test_exact_subset_expectation(self):
        for k in metrics.BUDGETS:
            pool = [0] * 9 + [1] * 3
            subsets = list(itertools.combinations(pool, k))
            self.assertAlmostEqual(metrics.uniform_oracle(pool, k, 0), sum(map(max, subsets)) / len(subsets))
            self.assertEqual(metrics.uniform_oracle(pool, k, 1), 1.0)

    def test_budget_and_family(self):
        a = metrics.analyze([episode(), episode(26, dp=(11,), extra=())])
        self.assertEqual(a["primary"]["wins"], 1)
        self.assertEqual(a["primary"]["losses"], 1)
        self.assertEqual(a["families"]["reverse"]["unique_rescues"], 1)
        self.assertEqual(a["successes"]["dp11_reverse"], 1)
        self.assertEqual(a["successes"]["div2"], 1)
        self.assertTrue(a["budgets"][2]["dp_plus_reverse_identical_by_design"])
        self.assertEqual(a["budgets"][2]["vs_dp_plus_reverse"]["wins"], 0)
        self.assertEqual(a["budgets"][2]["vs_dp_plus_reverse"]["losses"], 0)
        self.assertEqual(a["mechanism"]["in_override"]["n"], 2)
        self.assertEqual(a["mechanism"]["fork"]["comparisons"]["reverse_open_vs_pause_open"]["wins"], 1)
        self.assertEqual(metrics.paired([1] * 3, [0] * 3)["mcnemar_exact_p"], 0.25)
        a = metrics.analyze([episode(dp=(2,), extra=(11,))])
        self.assertEqual(a["successes"]["without_reverse"], 0)
        self.assertEqual(a["successes"]["replace_reverse"], 1)

    def test_non_triggered_episode_is_retained(self):
        r = dict(
            task="libero3",
            seed=25,
            mode="clean",
            intervention=None,
            continued=dict(success=True, actual_perturbation_step=-1),
        )
        a = metrics.analyze([r])
        self.assertEqual(a["triggers"], 0)
        self.assertEqual(set(a["successes"].values()), {1})
        self.assertEqual(set(a["uniform_subset_expected_success_rate"].values()), {1.0})

    def test_invalid_shared_and_duplicate_rows(self):
        bad = episode()
        bad["div12_candidates"][0]["success"] = True
        with self.assertRaises(ValueError):
            metrics.decode(bad)
        for kw in (dict(verified=False), dict(queue=0), dict(dp12_candidates=[])):
            with self.assertRaises(ValueError):
                metrics.decode(dict(episode(dp=(0,)), **kw))
        with self.assertRaises(ValueError):
            metrics.analyze([episode(), episode()])
        with self.assertRaises(ValueError):
            metrics.analyze([episode(), dict(episode(26), mode="clean")])

    def test_family_memberships_and_mechanism(self):
        self.assertEqual(sorted(metrics.ORDER), list(range(12)))
        self.assertEqual(metrics.NAMES[11], metrics.REV)
        self.assertEqual(metrics.NAMES[10], metrics.PAUSE)
        self.assertEqual(
            sorted(sum([metrics.FAMILIES[x] for x in ("dp_base", "explore", "physical")], [])),
            list(range(12)),
        )
        dp0 = np.ones((8, 7), dtype=np.float32)
        last = np.array([0.9, -0.2, 0.1, 0.0, 0.0, 0.0, 0.7], dtype=np.float32)
        ctrl = run.controls(last, dp0)
        self.assertEqual(set(ctrl), set(metrics.CONTROLS))
        np.testing.assert_allclose(ctrl["reverse_keep"][:, :3], -ctrl["forward_open"][:, :3])
        np.testing.assert_allclose(ctrl["pause_keep"][:, :6], 0)
        for k in ctrl:
            np.testing.assert_allclose(ctrl[k][:, 6], 0.7 if k.endswith("keep") else -1.0)
        self.assertTrue(np.all(dp0 == 1))

    def test_new_task_split_and_calibration(self):
        records = [
            dict(
                task="libero5",
                seed=i,
                mode=m,
                window_peak=i + 1 if m == "slip" else None,
                continued=dict(success=True),
                peak=1,
                reset=i,
                intervention=None,
                perturbation="none" if m == "clean" else "slip",
            )
            for i in range(25)
            for m in ("slip", "clean")
        ]
        self.assertEqual(run.calibration_record("libero5", records, {}, "hash")["threshold"], 7.0)
        for task in metrics.NEW:
            self.assertTrue(set(metrics.cohort(task)).isdisjoint(run.CAL_IDS))
            self.assertEqual(len(metrics.cohort(task)), 25)
        records[-1]["seed"] = 25
        with self.assertRaises(ValueError):
            run.calibration_record("libero5", records, {}, "hash")

    def test_report_requires_complete_paired_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cfg = dict(
                task="libero2",
                protocol=metrics.VERSION,
                seeds=metrics.cohort("libero2"),
                trigger="falling_edge",
                diverse_names=metrics.NAMES,
                perturbation="slip",
                perturbation_key="slip",
                modes=["slip", "clean"],
                frozen_threshold=5.0,
                source_sha="abc",
                renderer="osmesa",
            )
            run.write_json(d / "config.json", cfg)
            for i in cfg["seeds"]:
                for mode in cfg["modes"]:
                    row = dict(
                        episode(i),
                        mode=mode,
                        trigger_mode="falling_edge",
                        threshold=5.0,
                        perturbation="slip" if mode == "slip" else "none",
                        config_sha=metrics.fingerprint(cfg),
                        reset="same",
                        prefix="hash",
                        tail_rng_sha256="rng",
                    )
                    run.save_episode(d, row, dict(test=np.zeros(2)))
            self.assertEqual(metrics.report([d])["pooled"]["perturbed"]["n"], 25)
            with self.assertRaises(ValueError):
                metrics.report([d, d])
            path = d / "25_clean.json"
            row = metrics.read(path)
            run.write_json(path, dict(row, grip_distinct=False))
            with self.assertRaisesRegex(ValueError, "Invalid command metadata"):
                metrics.load_group(d)
            run.write_json(path, dict(row, reset="other"))
            with self.assertRaises(ValueError):
                metrics.load_group(d)
            run.write_json(path, row)
            path.with_suffix(".npz").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                metrics.load_group(d)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                metrics.load_group(d)
