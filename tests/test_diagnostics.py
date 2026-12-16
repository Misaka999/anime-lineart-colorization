"""CPU checks for the M3 frame mapping, iris mask and palette counts."""

import csv
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from PIL import Image

from evaluation.collect_predictions import collect
from evaluation.palette_coverage import TEST, coverage
from evaluation.score_iris import score_iris
from experiments.prepare_clips import prepare


def label_image(ids):
    image = Image.new("RGB", (len(ids), 1))
    image.putdata([tuple(label.to_bytes(3, "big")) for label in ids])
    return image


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_nearest_reverses_the_future_branch(self):
        run, out = self.root / "runs", self.root / "predictions"
        for anchor in ("0040", "0047"):
            clip = run / f"from_{anchor}"
            clip.mkdir(parents=True)
            for i in range(1, 4):
                Image.new("L", (1, 1), i).save(clip / f"{i:04d}.png")
        self.assertEqual(collect("nearest", run, out), 6)
        with (out / "pairs.csv").open(encoding="utf-8", newline="") as stream:
            refs = {row["target_frame"]: row["ref_frame"] for row in csv.DictReader(stream)}
        self.assertEqual(refs["0043"], "0040")
        self.assertEqual(refs["0044"], "0047")
        with Image.open(out / "bocchi_0044.png") as image:
            self.assertEqual(image.getpixel((0, 0)), 3)

    def test_incomplete_run_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            collect("forward", self.root, self.root / "partial")
        self.assertFalse((self.root / "partial").exists())

    def test_clip_preparation_hides_target_colors_and_reverses_late_frames(self):
        for kind in ("gt", "line"):
            folder = self.root / "Bocchi" / kind
            folder.mkdir(parents=True)
            for number in range(40, 48):
                (folder / f"{number:04d}.png").write_bytes(bytes([number]))
        out = self.root / "clips"
        self.assertEqual(prepare("nearest", self.root, out), 6)
        self.assertEqual(len(list(out.glob("*/gt/*.png"))), 2)
        self.assertEqual((out / "from_0047/gt/0000.png").read_bytes(), bytes([47]))
        self.assertEqual((out / "from_0047/line/0003.png").read_bytes(), bytes([44]))
        with self.assertRaisesRegex(ValueError, "empty"):
            prepare("forward", self.root, out)

    def test_iris_ignores_other_regions(self):
        base = self.root / "Bocchi"
        (base / "gt").mkdir(parents=True)
        (base / "seg").mkdir()
        ids = [25, 27, 32, 33, 50, 51] + [58] * 374 + [80]
        label_image(ids).save(base / "seg/0041.png")
        blue = (10, 80, 160, 255)
        (base / "seg/0041.json").write_text(json.dumps({k: blue for k in ids}), encoding="utf-8")
        image = Image.new("RGBA", (len(ids), 1), blue)
        image.save(base / "gt/0041.png")
        image.putpixel((380, 0), (0, 0, 0, 0))
        prediction = self.root / "prediction.png"
        image.save(prediction)
        _, score = next(score_iris(self.root, [prediction]))
        self.assertEqual((score.correct_pixels, score.foreground_pixels), (380, 380))
        self.assertEqual((score.correct_regions, score.foreground_regions), (7, 7))

    def test_palette_uses_only_visible_colors_and_weights_areas(self):
        path, output = self.root / "data.zip", self.root / "coverage.csv"
        labels = {0: [0, 0, 0, 255], 1: [0, 0, 0, 0], 2: [0, 0, 180, 255], 257: [255, 0, 0, 255]}
        with ZipFile(path, "w") as archive:
            for frame, ids in enumerate(([0, 1, 2], [0, 1, 2, 2, 2, 257])):
                buf = BytesIO()
                label_image(ids).save(buf, format="PNG")
                base = f"{TEST}sample/seg/{frame:04d}"
                archive.writestr(base + ".png", buf.getvalue())
                archive.writestr(base + ".json", json.dumps(labels))
            archive.writestr(f"{TEST}sample/ref/seg/0000.png", b"ignored")
        coverage(path, output)
        with output.open(encoding="utf-8", newline="") as stream:
            sample, pooled = list(csv.DictReader(stream))
        self.assertEqual(sample["first_frame_unique_foreground_rgba"], "1")
        self.assertEqual(float(pooled["region_coverage_pct"]), 50)
        self.assertEqual(float(pooled["area_weighted_coverage_pct"]), 75)

        table = self.root / "per_frame.csv"
        table.write_text("split,mode,status,character,target,foreground_regions,foreground_pixels\n"
                         "test,default,ok,sample,0001,2,42\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "foreground counts"):
            coverage(path, output, table)
