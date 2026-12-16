"""Score colorization PNGs against a PaintBucket-Character pair manifest"""

import argparse
import csv
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Scores:
    correct_pixels: int
    foreground_pixels: int
    correct_regions: int
    foreground_regions: int


def read_png(source, mode):
    with Image.open(source, formats=["PNG"]) as image:
        return np.asarray(image.convert(mode))


def packed_channels(image):
    shifts = np.arange(image.shape[-1], dtype=np.uint32)[::-1] * 8
    return np.bitwise_or.reduce(image.astype(np.uint32) << shifts, axis=-1)


def score_pair(prediction, target, segmentation, colors):
    if prediction.shape != target.shape or segmentation.shape[:2] != target.shape[:2]:
        raise ValueError("Prediction, target and segmentation dimensions differ")

    segment_ids = packed_channels(segmentation)
    foreground_colors = {
        int(label): tuple(color)
        for label, color in colors.items()
        if int(label) > 0 and color[3] > 0
    }
    foreground = np.isin(segment_ids, list(foreground_colors))
    if not foreground.any():
        raise ValueError("Target has no annotated foreground pixels")

    labels = segment_ids[foreground]
    predicted_colors = packed_channels(prediction[foreground])
    target_colors = packed_channels(target[foreground])
    order = np.argsort(labels)
    labels = labels[order]
    boundaries = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    grouped_labels = np.split(labels, boundaries)
    grouped_predictions = np.split(predicted_colors[order], boundaries)

    correct_regions = 0
    for region, pixels in zip(grouped_labels, grouped_predictions, strict=True):
        colors_used, counts = np.unique(pixels, return_counts=True)
        modes = colors_used[counts == counts.max()]
        true_color = int.from_bytes(bytes(foreground_colors[int(region[0])]), "big")
        correct_regions += int(len(modes) == 1 and modes[0] == true_color)

    return Scores(
        int(np.count_nonzero(predicted_colors == target_colors)),
        len(labels),
        correct_regions,
        len(grouped_labels),
    )


def evaluate(manifest_path, data_root, open_prediction):
    with manifest_path.open(encoding="utf-8-sig", newline="") as manifest:
        pairs = list(csv.DictReader(manifest))
    ids = [pair["pair_id"] for pair in pairs]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("The manifest must contain nonempty, unique pair IDs")

    rows = []
    successful = []
    for pair in pairs:
        pair_id = pair["pair_id"]
        row = {key: pair[key] for key in ("pair_id", "split", "clip_id", "ref_frame", "target_frame")}
        try:
            with open_prediction(pair_id) as stream:
                prediction = read_png(stream, "RGBA")
            seg_path = data_root / pair["target_seg"]
            target = read_png(data_root / pair["target_gt"], "RGBA")
            segmentation = read_png(seg_path, "RGB")
            colors = json.loads(seg_path.with_suffix(".json").read_text(encoding="utf-8"))
            scores = score_pair(prediction, target, segmentation, colors)
        except (OSError, ValueError, KeyError, IndexError, TypeError, BadZipFile) as error:
            row.update(status="failed", reason=str(error))
        else:
            row.update(
                status="ok",
                correct_pixels=scores.correct_pixels,
                foreground_pixels=scores.foreground_pixels,
                pixel_accuracy=f"{scores.correct_pixels / scores.foreground_pixels:.8f}",
                correct_regions=scores.correct_regions,
                foreground_regions=scores.foreground_regions,
                region_accuracy=f"{scores.correct_regions / scores.foreground_regions:.8f}",
            )
            successful.append(scores)
        rows.append(row)
    return rows, successful


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument(
        "--predictions", required=True, type=Path,
        help="Directory with <pair_id>.png or ZIP with predictions/<pair_id>.png",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    try:
        if args.predictions.is_dir():
            rows, scores = evaluate(
                args.pairs, args.data_root,
                lambda pair_id: (args.predictions / f"{pair_id}.png").open("rb"),
            )
        else:
            with ZipFile(args.predictions) as archive:
                rows, scores = evaluate(
                    args.pairs, args.data_root,
                    lambda pair_id: BytesIO(archive.read(f"predictions/{pair_id}.png")),
                )
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(2, f"Evaluation setup failed: {error}\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        fields = (
            "pair_id", "split", "clip_id", "ref_frame", "target_frame", "status", "reason",
            "correct_pixels", "foreground_pixels", "pixel_accuracy",
            "correct_regions", "foreground_regions", "region_accuracy",
        )
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Scored {len(scores)}/{len(rows)} pairs. Per-pair results: {args.output}")
    if not scores:
        return 1
    for metric, correct, total in (
        ("Foreground pixel", [s.correct_pixels for s in scores], [s.foreground_pixels for s in scores]),
        ("Foreground region", [s.correct_regions for s in scores], [s.foreground_regions for s in scores]),
    ):
        pooled = sum(correct) / sum(total)
        per_pair = np.mean([c / n for c, n in zip(correct, total, strict=True)])
        print(f"{metric} accuracy: {pooled:.2%} pooled ({sum(correct):,}/{sum(total):,}), {per_pair:.2%} mean per pair")
    return int(len(scores) != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
