"""Regression checks for the public data path and extracted recovery helpers."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from recal_dp.env.libero_adapter import LiberoMultimodalDataset
from recovery.calibration import sample_explore_chunk
from recovery.scoring import select_from_scores
from recovery.transitions import check_train_range
from scripts.download_libero import download_one


class ReleaseTests(unittest.TestCase):
    def test_preprocessing_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "task_demo.hdf5"
            with h5py.File(path, "w") as handle:
                demo = handle.create_group("data/demo_0")
                demo.create_dataset("actions", shape=(32, 7))
                for key, width in (("ee_pos", 3), ("ee_ori", 3), ("gripper_states", 2)):
                    demo.create_dataset(f"obs/{key}", shape=(32, width))
            with self.assertRaisesRegex(ValueError, "annotate_libero_stages"):
                LiberoMultimodalDataset(path, split="all")
            with h5py.File(path, "a") as handle:
                for key in ("stage_id", "stage_progress"):
                    handle.create_dataset(f"data/demo_0/obs/{key}", shape=(32,))
            self.assertGreater(len(LiberoMultimodalDataset(path, split="all")), 0)

    def test_download_preserves_annotated_copy(self):
        with tempfile.TemporaryDirectory() as folder, patch("scripts.download_libero.subprocess.run") as run:
            root = Path(folder)
            rel = "libero_10/task_demo.hdf5"
            (root / rel).parent.mkdir()
            (root / rel).write_bytes(b"annotated")
            download_one("https://huggingface.co", {"path": rel, "size": 2}, root)
            run.assert_not_called()
            self.assertEqual((root / rel).read_bytes(), b"annotated")

    def test_heldout_training_provenance(self):
        from recovery.c2_metrics import file_sha256, verify_matched_arm_metas

        common = dict(
            seed=123,
            init_sha256="a" * 64,
            updates=1920,
            epoch=80,
            batch_size=512,
            selection="fixed_final",
            n_clean_tr=10774,
            encoder_ckpt=__file__,
            encoder_sha256=file_sha256(Path(__file__)),
            split_seed=42,
            lr=1e-3,
            ood_seeds=[0, 1, 2, 3, 4],
            validation_ood_seeds=[4],
        )
        expert = dict(
            common, matched_arm="expert", tag="libero5_c2_expert", ood_ratio=0.0, train_ood_seeds=[]
        )
        slip = dict(
            common,
            matched_arm="post_slip",
            tag="libero5_c2_post_slip",
            ood_ratio=77 / 512,
            n_ood_tr=10,
            train_ood_seeds=[0, 1, 2, 3],
        )
        arms = {"expert": expert, "post_slip": slip}
        self.assertEqual(verify_matched_arm_metas("libero5", 123, arms)["seed"], 123)
        slip["split_seed"] = 123
        with self.assertRaises(ValueError):
            verify_matched_arm_metas("libero5", 123, arms)

    def test_slip_calibration_boundaries(self):
        for task in ("libero2", "libero3", "libero5", "libero9"):
            check_train_range(task, 0, 25)
            with self.assertRaises(ValueError):
                check_train_range(task, 0, 26)

    def test_repeated_exploration_draws_and_fifo_ties(self):
        def draw(k):
            return sample_explore_chunk(np.random.default_rng(42), np.zeros((8, 7)), np.ones(7), k)

        for k in range(4):
            np.testing.assert_array_equal(draw(k), draw(k))
            self.assertLessEqual(np.abs(draw(k)).max(), 1)
        self.assertEqual(select_from_scores(np.ones(13), True), 12)
        self.assertEqual(select_from_scores(np.eye(13)[3], True), 3)


class ArchiveTests(unittest.TestCase):
    def test_reported_results(self):
        from scripts.study import ROOT, summarize

        result = summarize(ROOT / "evidence", bootstrap=True)
        pooled = result["pooled_slip"]
        self.assertEqual(
            [pooled[k] for k in ("n", "alarms", "fifo", "dp", "diverse", "wins", "losses")],
            [50, 38, 14, 23, 38, 15, 0],
        )
        self.assertEqual(round(result["mean_reduction_pct"], 2), 28.85)
        self.assertEqual(
            [round(x, 3) for x in result["intervals"]["equal_task"]["diff_ci95"]], [-0.322, -0.229]
        )
        dev = result["development"]
        for key, expected in {
            "libero2_slip": (25, 11, 17, 20),
            "libero3_slip": (25, 5, 15, 23),
            "libero4_slip": (16, 1, 4, 8),
            "libero4_eef_impulse": (16, 1, 1, 6),
        }.items():
            self.assertEqual(tuple(dev["coverage"][key][k] for k in ("n", "fifo", "dp", "diverse")), expected)
        self.assertEqual([dev["prediction"][t]["n"] for t in ("libero2", "libero3")], [16, 15])
        self.assertEqual(round(dev["equal_task"]["reduction_pct"], 2), 22.35)
        self.assertEqual(round(dev["equal_task"]["vs_normal_pct"], 2), 14.99)
        self.assertEqual(
            [round(x, 3) for x in dev["vs_normal_intervals"]["equal_task"]["diff_ci95"]], [-0.163, -0.092]
        )

    def test_incomplete_development_pool_rejected(self):
        from scripts import study

        archive = study.load(study.ROOT / "evidence" / "development.json")
        row = next(x for x in archive["runs"]["libero4_slip"]["rows"] if x["dp12"])
        row["dp12"].pop()
        with patch.object(study, "load", return_value=archive):
            with self.assertRaisesRegex(ValueError, "invalid dp12 branch count"):
                study.development(study.ROOT / "evidence")
