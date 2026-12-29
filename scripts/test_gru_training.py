"""Small regression checks. Run with python scripts/test_gru_training.py."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import gru_training as gt
from eval_resnet_gru import evaluate_all


class TrainingTests(unittest.TestCase):
    def test_interrupted_run_and_ties(self):
        x = np.random.default_rng(2).normal(size=(42, 5, 128)).astype("float32")
        y = np.arange(42) % 7
        config = dict(seed=3, epochs=8, patience=2, batch_size=8)
        with tempfile.TemporaryDirectory() as tmp:
            def run(name, resume=False):
                return gt.train_selected(x[:28], y[:28], x[28:], y[28:],
                                         Path(tmp)/name, config, "cpu", resume)

            with patch.object(gt, "f1_score", side_effect=[0.3, 0.6, 0.6, 0.5]):
                full, best, end = run("full")
            self.assertEqual((best, end), (2, 4))
            with patch.object(gt, "f1_score", side_effect=[0.3, 0.6, 0.6, KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt):
                    run("resume")
            with patch.object(gt, "f1_score", return_value=0.5):
                restored, best, end = run("resume", True)
            self.assertEqual((best, end), (2, 4))
            for k, param in full.state_dict().items():
                self.assertTrue(torch.equal(param, restored.state_dict()[k]))
            folder = Path(tmp)/"resume"
            ElementTree.parse(folder/"curves.svg")
            self.assertEqual(torch.load(folder/"best.pt", weights_only=True)["epoch"], 2)
            self.assertEqual((folder/"history.csv").read_bytes(),
                             (Path(tmp)/"full/history.csv").read_bytes())
            config["batch_size"] = 16
            with self.assertRaises(ValueError):
                run("resume", True)

    def test_all_splits(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(84, 5, 512)).astype("float16")
        split = np.repeat(["train", "validation", "test"], [56, 14, 14])
        a = pd.DataFrame(dict(anchor_id=np.arange(84), split=split, age=10,
                              stem=split, label_code=np.arange(84) % 7))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            evaluate_all(a, x, out, 16, epochs=2, patience=1)
            scores = pd.read_csv(out/"metrics.csv")
            self.assertEqual(len(scores), 12)
            self.assertEqual(len(pd.read_parquet(out/"predictions.parquet")), 168)
            self.assertEqual(len(list(out.glob("*/best.pt"))), 6)
            a.loc[a.split == "test", "label_code"] = 0
            with patch.object(gt, "f1_score", side_effect=AssertionError("unexpected training")):
                evaluate_all(a, x, out, 16, epochs=2, patience=1, resume=True)
            new = pd.read_csv(out/"metrics.csv")
            pd.testing.assert_frame_equal(scores.query("split == 'validation'"),
                                          new.query("split == 'validation'"))
            self.assertFalse(scores.equals(new))
            evaluate_all(a, x, out/"baseline", 16, fixed_10=True)
            self.assertTrue(pd.read_csv(out/"baseline/metrics.csv").selected_epoch.eq(10).all())


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        unittest.main()
