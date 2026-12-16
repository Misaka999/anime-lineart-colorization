"""Score colorization PNGs against a PaintBucket-Character pair manifest."""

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
class LabScores:
    delta_e00_sum: float
    opaque_matches: int
    opaque_truth: int


@dataclass(frozen=True)
class Scores:
    correct_pixels: int
    foreground_pixels: int
    correct_regions: int
    foreground_regions: int
    lab: LabScores | None = None


def read_png(source, mode):
    with Image.open(source, formats=["PNG"]) as image:
        return np.asarray(image.convert(mode))


def packed_channels(image):
    shifts = np.arange(image.shape[-1], dtype=np.uint32)[::-1] * 8
    return np.bitwise_or.reduce(image.astype(np.uint32) << shifts, axis=-1)


def score_lab(prediction, target):
    """Measure color error on shared opaque pixels and track missed coverage."""
    from skimage.color import deltaE_ciede2000, rgb2lab

    opaque_truth = (target & 255) == 255
    shared = opaque_truth & ((prediction & 255) == 255)
    # Segment fills reuse a small palette. Convert each distinct color pair once.
    color_pairs = (prediction[shared].astype(np.uint64) << 32) | target[shared]
    unique, counts = np.unique(color_pairs, return_counts=True)
    if not len(unique):
        return LabScores(0.0, 0, int(opaque_truth.sum()))
    rgb_shifts = np.array([24, 16, 8], dtype=np.uint64)
    pred_rgb = ((unique[:, None] >> (32 + rgb_shifts)) & 255).astype(np.uint8)
    target_rgb = ((unique[:, None] >> rgb_shifts) & 255).astype(np.uint8)
    distance = deltaE_ciede2000(rgb2lab(pred_rgb), rgb2lab(target_rgb))
    return LabScores(float(distance @ counts), int(shared.sum()), int(opaque_truth.sum()))


def score_pair(prediction, target, segmentation, colors, *, lab=False):
    """Score exact RGBA pixels and unique modal colors of annotated regions."""
    if target.ndim != 3 or target.shape[-1] != 4 or segmentation.ndim != 3 or segmentation.shape[-1] != 3:
        raise ValueError("Expected RGBA predictions and targets, and an RGB label map")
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
        score_lab(predicted_colors, target_colors) if lab else None,
    )


def evaluate(manifest_path, data_root, open_prediction, *, lab=False):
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
            colors_path = data_root / pair["target_colors"] if pair.get("target_colors") else seg_path.with_suffix(".json")
            colors = json.loads(colors_path.read_text(encoding="utf-8"))
            scores = score_pair(prediction, target, segmentation, colors, lab=lab)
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
            if scores.lab is not None:
                extra = scores.lab
                missing = extra.opaque_truth - extra.opaque_matches
                row.update(
                    delta_e00_sum=f"{extra.delta_e00_sum:.8f}",
                    delta_e00_pixels=extra.opaque_matches,
                    mean_delta_e00=f"{extra.delta_e00_sum / extra.opaque_matches:.8f}" if extra.opaque_matches else "",
                    unfilled_pixels=missing,
                    opaque_truth_pixels=extra.opaque_truth,
                    unfilled_rate=f"{missing / extra.opaque_truth:.8f}" if extra.opaque_truth else "",
                )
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
    parser.add_argument("--lab", action="store_true", help="Add mean CIEDE2000 and unfilled foreground rate (requires scikit-image)")
    args = parser.parse_args()

    try:
        if args.predictions.is_dir():
            rows, scores = evaluate(
                args.pairs, args.data_root,
                lambda pair_id: (args.predictions / f"{pair_id}.png").open("rb"),
                lab=args.lab,
            )
        else:
            with ZipFile(args.predictions) as archive:
                rows, scores = evaluate(
                    args.pairs, args.data_root,
                    lambda pair_id: BytesIO(archive.read(f"predictions/{pair_id}.png")),
                    lab=args.lab,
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
        if args.lab:
            fields += ("delta_e00_sum", "delta_e00_pixels", "mean_delta_e00",
                       "unfilled_pixels", "opaque_truth_pixels", "unfilled_rate")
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
    if args.lab:
        samples = [score.lab for score in scores]
        covered = sum(item.opaque_matches for item in samples)
        opaque = sum(item.opaque_truth for item in samples)
        if covered:
            print(f"Mean CIEDE2000: {sum(item.delta_e00_sum for item in samples) / covered:.4f} ({covered:,} shared opaque pixels)")
        if opaque:
            print(f"Unfilled foreground: {(opaque - covered) / opaque:.2%} ({opaque - covered:,}/{opaque:,})")
    return int(len(scores) != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
