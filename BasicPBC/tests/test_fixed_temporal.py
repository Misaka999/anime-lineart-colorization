import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import run_fixed_temporal as temporal
from basicsr.models.pbc_model import ModelInference


EMPTY = [0, 0, 0, 0]
RED = [255, 0, 0, 255]
BLUE = [0, 0, 255, 255]
LABELS = np.array([[1, 1, 1, 1], [1, 2, 3, 1], [1, 1, 1, 1]])


class TemporalFillTests(unittest.TestCase):
    def test_skip_first_frame_and_border_only_gaps(self):
        match = Mock()
        for previous, colors in [(None, [EMPTY, EMPTY, BLUE]), ({"1": RED}, [EMPTY, BLUE, RED])]:
            prediction, fills = temporal.temporal_fill(np.array(colors), LABELS, previous, match)
            np.testing.assert_array_equal(prediction, colors)
            self.assertEqual(fills, [])
        match.assert_not_called()

    def test_pool_colors_and_keep_border_and_assigned_regions(self):
        primary = np.array([EMPTY, EMPTY, BLUE])
        previous = {"1": RED, "2": BLUE, "3": RED}
        scores = np.tile([0.30, 0.35, 0.20, 0.15], (3, 1))
        prediction, fills = temporal.temporal_fill(primary, LABELS, previous, lambda: scores)
        np.testing.assert_array_equal(prediction, [EMPTY, RED, BLUE])
        self.assertEqual([f["region"] for f in fills], [2])
        self.assertEqual(fills[0]["score"], 0.50)

    def test_reject_weak_vote_close_race_and_pooled_transparency(self):
        previous = {"1": RED, "2": BLUE, "3": [255, 255, 255, 0]}
        for row in ([0.49, 0.30, 0.21, 0], [0.54, 0.46, 0, 0], [0.53, 0, 0.25, 0.22]):
            with self.subTest(row=row):
                primary = np.array([EMPTY, EMPTY, BLUE])
                result, fills = temporal.temporal_fill(primary, LABELS, previous, lambda: np.tile(row, (3, 1)))
                self.assertEqual(fills, [])
                np.testing.assert_array_equal(result, primary)

    def test_mismatched_palette(self):
        with self.assertRaises(ValueError):
            temporal.temporal_fill(np.array([RED, BLUE]), LABELS, None, None)

    def test_preview_only_needs_requested_frames(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(temporal.bench, "DATA", Path(tmp)):
            for name in ("gt/0000.png", "gt/0001.png", "line/0000.png", "line/0001.png",
                         "seg/0001.png", "seg/0001.json"):
                path = Path(tmp) / "amy" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            check = temporal.fixed.full_test_characters
            self.assertEqual(check(["amy"], require_cache=False, end=1), ["amy"])
            with self.assertRaises(FileNotFoundError):
                check(["amy"], require_cache=False, end=2)
            with self.assertRaises(ValueError):
                check(require_cache=False)

    def test_resume_uses_last_repaired_palette(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "test" / "amy"
            for part in ("gt", "seg"):
                (source / part).mkdir(parents=True)
            base = root / "fixed"
            base.mkdir()
            rows = []
            for t in (1, 2, 3):
                name = f"{t:04}.png"
                mask = np.zeros((*LABELS.shape, 3), dtype=np.uint8)
                mask[:, :, 2] = LABELS
                seg = source / "seg" / name
                Image.fromarray(mask).save(seg)
                seg.with_suffix(".json").write_text(json.dumps({"2": RED, "3": BLUE}))
                truth = np.array([EMPTY, EMPTY, RED, BLUE], dtype=np.uint8)[LABELS]
                Image.fromarray(truth).save(source / "gt" / name)
                fixed = [EMPTY, RED if t == 1 else EMPTY, BLUE]
                Image.fromarray(np.array([EMPTY, *fixed], dtype=np.uint8)[LABELS]).save(base / name)
                palette = ModelInference._color_dict(np.array(fixed))
                (base / name).with_suffix(".json").write_text(json.dumps(palette))
                rows.append(dict(character="amy", frame=t, method="fixed_first_frame", prediction=f"fixed/{name}",
                                 foreground_pixels=2, foreground_regions=2, unfilled_pixels=int(t > 1),
                                 correct_pixels=2 if t == 1 else 1))

            with (patch.object(temporal, "BENCHMARK", root),
                  patch.object(temporal, "OUTPUT", root / "hybrid"),
                  patch.object(temporal.bench, "DATA", source.parent),
                  patch.object(temporal.fixed, "FIXED_DESTINATION", base),
                  patch.object(temporal.fixed, "run_character", side_effect=[rows[:2], rows]),
                  patch.object(temporal, "read_seg_2_np", return_value=LABELS),
                  patch.object(temporal, "match_regions", return_value=np.eye(3, 4)) as match):
                first = temporal.run_character(ModelInference, "amy", 2)
                resumed = temporal.run_character(ModelInference, "amy", 3)

            self.assertEqual(match.call_count, 2)
            self.assertEqual(match.call_args.args[3][0].name, "0002.png")
            self.assertIsNone(match.call_args.args[4])
            self.assertEqual(resumed[:2], first)
            self.assertEqual([r["newly_correct_fg"] for r in resumed], [0, 1, 1])
            self.assertEqual(resumed[-1]["correct_regions"], 2)


if __name__ == "__main__":
    unittest.main()
