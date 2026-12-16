"""Score the seven annotated blue-iris regions in Bocchi frame 0041."""

import argparse
import json
from pathlib import Path

from evaluation.evaluate_pairs import read_png, score_pair


ROI = Path(__file__).resolve().parents[1] / "manifests" / "iris_roi.json"


def score_iris(data_root, predictions):
    roi = json.loads(ROI.read_text(encoding="utf-8"))
    base, frame = data_root / "Bocchi", roi["target_frame"]
    target = read_png(base / "gt" / f"{frame}.png", "RGBA")
    regions = read_png(base / "seg" / f"{frame}.png", "RGB")
    colors = json.loads((base / "seg" / f"{frame}.json").read_text(encoding="utf-8"))
    subset = {str(i): colors[str(i)] for i in roi["segment_ids"]}
    for path in predictions:
        result = score_pair(read_png(path, "RGBA"), target, regions, subset)
        if result.foreground_pixels != roi["pixels"] or result.foreground_regions != len(subset):
            raise ValueError(f"Region annotations for frame {frame} do not match {ROI.name}")
        yield path, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Directory containing Bocchi/")
    parser.add_argument("predictions", nargs="+", type=Path, help="Full-resolution predictions for frame 0041")
    args = parser.parse_args()
    try:
        for path, result in score_iris(args.data_root, args.predictions):
            print(f"{path}  iris pixels {result.correct_pixels}/{result.foreground_pixels}, "
                  f"iris regions {result.correct_regions}/{result.foreground_regions}")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
