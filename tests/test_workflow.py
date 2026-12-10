"""Small data-free checks. Run from the repository root with unittest."""
import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from full_line_metrics import calculate_full_line_metrics


class WorkflowTests(unittest.TestCase):
    def test_matrix(self):
        for task in range(9):
            command = subprocess.check_output(
                [sys.executable, "-B", "code/run_train.py", "--config",
                 "configs/final_training.yaml", "--dry-run", "--task", str(task)],
                cwd=ROOT, text=True)
            frac = (30, 40, 50)[task // 3]
            seed = 42 + task % 3
            for flag in (f"pos{frac}_seed{seed}", f"--seed {seed}",
                         f"--pos-frac {frac / 100}", "--epochs 140", "--batch 64",
                         "--input-keys raw env rms", "--thr 0.5", "--model-type attresunet"):
                self.assertIn(flag, command)
            self.assertNotIn("--sdf-band", command)

    def test_best_overlap_and_connectivity(self):
        ref = np.zeros((16, 5), np.uint8)
        ref[5:10] = 1
        ref[:, 4] = 255
        pred = np.zeros_like(ref)
        pred[0:2, :] = 1  # wrong time on the same trace
        pred[4:10, [0, 1, 3, 4]] = 1
        pred[12:, :] = 1
        m = calculate_full_line_metrics(ref, pred, sample_interval_ms=2)
        self.assertEqual(m.coverage_gt_percent, 75.0)
        self.assertAlmostEqual(m.connectivity, 2/3)
        self.assertEqual(m.top_mae_ms, 2)
        self.assertEqual(m.base_rmse_ms, 0)
        pred[4:10] = 0
        m = calculate_full_line_metrics(ref, pred)
        self.assertEqual(m.coverage_gt_percent, 0)
        self.assertTrue(math.isnan(m.top_mae_ms))
        self.assertTrue(math.isnan(m.connectivity))

    def test_same_trace_multiple_overlaps(self):
        ref = np.zeros((14, 1), np.uint8)
        ref[2:12] = 1
        pred = np.zeros_like(ref)
        pred[1:4] = 1
        pred[5:12] = 1
        m = calculate_full_line_metrics(ref, pred)
        self.assertEqual((m.top_rmse_ms, m.base_mae_ms), (3, 0))
