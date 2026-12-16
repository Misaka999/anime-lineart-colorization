"""The scoring contract, using synthetic images with known colors and areas."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from evaluation.evaluate_pairs import evaluate, score_pair


ROOT = Path(__file__).resolve().parents[1]
BLUE = [25, 110, 210, 255]
PINK = [245, 125, 174, 255]


class ScoringTests(unittest.TestCase):
    def setUp(self):
        # Two foreground regions, one transparent region and one ink pixel.
        self.labels = np.array([[[0, 0, 1], [0, 0, 1], [1, 2, 3], [0, 0, 7], [0, 0, 0]]], np.uint8)
        self.colors = {"1": BLUE, "66051": PINK, "7": [0, 0, 0, 0], "0": [0, 0, 0, 255]}
        self.truth = np.array([[BLUE, BLUE, PINK, self.colors["7"], self.colors["0"]]], np.uint8)

    def test_exact_foreground_ignores_ink_and_background(self):
        pred = self.truth.copy()
        pred[:, 3:] = PINK
        s = score_pair(pred, self.truth, self.labels, self.colors, lab=True)
        self.assertEqual((s.correct_pixels, s.foreground_pixels), (3, 3))
        self.assertEqual((s.correct_regions, s.foreground_regions), (2, 2))
        self.assertEqual(s.lab.delta_e00_sum, 0)
        self.assertEqual(s.lab.opaque_matches, 3)

    def test_476_pixel_error_costs_one_region(self):
        labels = np.zeros((1, 477, 3), np.uint8)
        labels[0, :476, 2] = 1
        labels[0, 476] = [1, 2, 3]
        truth = np.array([[BLUE] * 476 + [PINK]], np.uint8)
        pred = truth.copy()
        pred[:, :476] = PINK
        s = score_pair(pred, truth, labels, self.colors, lab=True)
        self.assertEqual((s.foreground_pixels - s.correct_pixels, s.correct_pixels), (476, 1))
        self.assertEqual((s.foreground_regions - s.correct_regions, s.correct_regions), (1, 1))
        self.assertGreater(s.lab.delta_e00_sum, 0)

    def test_tied_region_is_incorrect_and_partial_alpha_is_unfilled(self):
        pred = self.truth.copy()
        pred[0, 0, 3] = 254
        s = score_pair(pred, self.truth, self.labels, self.colors, lab=True)
        self.assertEqual((s.correct_pixels, s.correct_regions), (2, 1))
        self.assertEqual((s.lab.opaque_matches, s.lab.opaque_truth), (2, 3))
        self.assertEqual(s.lab.delta_e00_sum, 0)

    def test_no_shared_opaque_pixels(self):
        s = score_pair(np.zeros_like(self.truth), self.truth, self.labels, self.colors, lab=True)
        self.assertEqual((s.correct_pixels, s.correct_regions, s.lab.opaque_matches), (0, 0, 0))
        self.assertEqual(s.lab.opaque_truth, 3)

    def test_bad_alignment_and_empty_foreground(self):
        with self.assertRaisesRegex(ValueError, "dimensions"):
            score_pair(self.truth[:, :-1], self.truth, self.labels, self.colors)
        with self.assertRaisesRegex(ValueError, "foreground"):
            score_pair(self.truth, self.truth, self.labels, {})

    def test_manifest_cli_preserves_failed_rows_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(self.truth).save(root / "gt.png")
            Image.fromarray(self.labels).save(root / "seg.png")
            (root / "seg.json").write_text(json.dumps(self.colors), encoding="utf-8")
            manifest = root / "pairs.csv"
            header = "pair_id,split,clip_id,ref_frame,target_frame,target_gt,target_seg\n"
            row = "one,dev,example,0000,0001,gt.png,seg.png\n"
            manifest.write_text(header + row * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                evaluate(manifest, root, None)
            manifest.write_text(header + row + row.replace("one,", "missing,"), encoding="utf-8")
            with ZipFile(root / "run.zip", "w") as archive:
                archive.write(root / "gt.png", "predictions/one.png")
            out = root / "out.csv"
            proc = subprocess.run(
                [sys.executable, "-m", "evaluation.evaluate_pairs", "--pairs", manifest,
                 "--data-root", root, "--predictions", root / "run.zip", "--output", out, "--lab"],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 1, proc.stderr)
            with out.open(encoding="utf-8", newline="") as stream:
                first, second = csv.DictReader(stream)
            self.assertEqual((first["status"], first["correct_pixels"]), ("ok", "3"))
            self.assertAlmostEqual(float(first["mean_delta_e00"]), 0)
            self.assertEqual(second["status"], "failed")
            self.assertIn("missing.png", second["reason"])
            self.assertEqual(second["correct_pixels"], "")
