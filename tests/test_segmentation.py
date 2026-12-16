"""Test segmentation bookkeeping and the published three-way comparison on CPU."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.benchmark_segmentation import (
    overlap_audit, palette, recover_interrupted_row, sequences, validate_references,
)
from experiments.finalize_segmentation import local_change
from experiments.segmentation_results import FIELDS, MODES, read_rows, summarize


class SegmentationTests(unittest.TestCase):
    def test_sequence_order_excludes_design_sheets_and_other_splits(self):
        root = "PaintBucket_Char_v2/test/PaintBucket_Char_v2/Bocchi"
        paths = [f"{root}/line/{x}.png" for x in ("11", "1", "8")]
        paths += [root + "/ref/line/0000.png", root + "/gt/0000.png", paths[0].replace("test", "train")]
        self.assertEqual(sequences(paths, "test"), {root: ["1", "8", "11"]})

    def test_palette_uses_modal_rgba_and_breaks_ties_like_basicpbc(self):
        a, b = [1, 7, 3, 255], [0, 8, 3, 255]
        colors = np.array([[a, a, b, b, a, a]], dtype=np.uint8)
        result = palette(colors, np.array([[0, 1, 1, 2, 2, 2]]))
        np.testing.assert_array_equal(result, [[0, 0, 0, 255], b, a])

    def test_split_merge_counts_ignore_minor_overlap(self):
        truth = np.repeat([[1, 2]], 10, axis=1)
        colors = {"1": [1, 2, 3, 255], "2": [2, 3, 4, 255]}
        labels = truth.copy()
        labels[0, 6:10] = 2
        self.assertEqual(overlap_audit(truth, labels, colors), (0, 0))
        labels[0, 5] = 2
        self.assertEqual(overlap_audit(truth, labels, colors), (1, 1))

    def test_local_examples_distinguish_repair_and_false_merge(self):
        separate = np.repeat([[1, 2]], 6, axis=1)
        joined = np.ones_like(separate)
        bridge = np.zeros_like(separate, dtype=bool)
        bridge[0, 6] = True
        for event, before, after in (("repair", joined, separate), ("false_merge", separate, joined)):
            estimates = {"default": before, "closing": after}
            point, _ = local_change(separate, estimates, bridge, event)
            self.assertEqual(set(point[-2:]), {1, 2})
            self.assertIsNone(local_change(separate, estimates, np.zeros_like(bridge), event)[0])


class BenchmarkTableTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "per_frame.csv"
        self.output = Path(directory.name) / "summary.csv"

    def write(self, rows):
        with self.source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def row(frame, mode, area=10, correct=5):
        return dict(split="test", character="test", target=str(frame), reference=str(frame-1),
                    mode=mode, status="ok", foreground_pixels=area, correct_pixels=correct,
                    foreground_regions=2, correct_regions=1, opaque_truth_pixels=area,
                    delta_e00_pixels=area-1, delta_e00_sum=area * 2, model_regions=2,
                    split_truth_regions=1, merged_model_regions=0)

    def test_pooling_uses_common_successes_and_pixel_denominators(self):
        rows = [self.row(1, m, 10, 9) for m in MODES] + [self.row(2, m, 90, 0) for m in MODES]
        rows += [self.row(3, m) for m in MODES]
        rows[-1]["status"] = "failed"
        self.write(rows)
        summarize(self.source, self.output, ("test",))
        with self.output.open(encoding="utf-8", newline="") as stream:
            summaries = list(csv.DictReader(stream))
        self.assertEqual([r["successful_targets"] for r in summaries], ["3", "3", "2"])
        for row in summaries:
            self.assertEqual(row["common_targets"], "2")
            self.assertAlmostEqual(float(row["pixel_accuracy"]), 0.09)
            self.assertAlmostEqual(float(row["mean_delta_e00"]), 200 / 98)
            self.assertAlmostEqual(float(row["unfilled_rate"]), 0.02)

    def test_invalid_comparisons_are_rejected(self):
        rows = [self.row(1, m) for m in MODES]
        self.write(rows + [rows[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_rows(self.source)
        self.write([*rows[:-1], dict(rows[-1], reference="4")])
        with self.assertRaisesRegex(ValueError, "reference"):
            read_rows(self.source)
        self.write([*rows[:-1], dict(rows[-1], foreground_pixels=11)])
        with self.assertRaisesRegex(ValueError, "denominators"):
            summarize(self.source, self.output)

    def test_missing_method_cannot_be_published_as_a_complete_comparison(self):
        self.write([self.row(1, "default")])
        with self.assertRaisesRegex(ValueError, "No successful"):
            summarize(self.source, self.output, ("test",), require_common=True)
        self.assertFalse(self.output.exists())

    def test_resume_requires_matching_reference_frames(self):
        groups = {"root/test/data/test": ["0", "1", "2"]}
        validate_references(groups, [self.row(2, "default")])
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate_references(groups, [dict(self.row(2, "default"), reference="0")])

    def test_interrupted_final_row_is_recoverable(self):
        self.write([self.row(1, "default")])
        complete = self.source.read_bytes()
        self.source.write_bytes(complete + b"test,test,1,0,clos")
        recover_interrupted_row(self.source)
        self.assertEqual(self.source.read_bytes(), complete)
        self.source.write_bytes(complete.rstrip(b"\r\n"))
        recover_interrupted_row(self.source)
        self.assertEqual(len(read_rows(self.source)), 1)

    def test_published_test_table_reproduces_from_per_frame_scores(self):
        results = Path(__file__).resolve().parents[1] / "results/segmentation"
        source = results / "per_frame.csv"
        rows = read_rows(source)
        self.assertEqual(len(rows), 2990 * 3)
        self.assertEqual(len({r["character"] for r in rows}), 10)
        self.assertTrue(all(r["status"] == "ok" and r["split"] == "test" and
                            int(r["target"]) == int(r["reference"]) + 1 for r in rows))
        summarize(source, self.output, ("test",))
        with self.output.open(encoding="utf-8", newline="") as stream:
            actual = list(csv.DictReader(stream))
        with (results / "test_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            expected = list(csv.DictReader(stream))
        for left, right in zip(actual, expected, strict=True):
            for field in ("pixel_accuracy", "region_accuracy", "mean_delta_e00", "unfilled_rate"):
                self.assertAlmostEqual(float(left.pop(field)), float(right.pop(field)), places=10)
            self.assertEqual(left, right)
