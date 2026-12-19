"""Fill gaps in independent first-frame predictions with the previous output."""

import argparse
import json
import os

import numpy as np
from PIL import Image
import torch

import run_opaque_anchor_pilot as fixed
from basicsr.data.pbc_inference_dataset import AnimeInferenceDataset
from basicsr.models.reference_fallback import aggregate_color_votes, fill_unmatched_regions
from paint.utils import read_seg_2_np
from run_propagation_fallback import (BENCHMARK, CODE, bench, evaluate, load_inference_model,
                                      match_regions, read_png, summarize)


OUTPUT = BENCHMARK / "fixed_temporal"
EXTRA_COUNTS = ("changed_pixels", "newly_filled_fg", "newly_correct_fg")


def temporal_fill(primary, labels, previous, match_previous):
    if labels.max() != len(primary) or labels.min() < 0:
        raise ValueError("Segmentation and fixed palette disagree")
    if previous is None:
        return primary, []
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    gaps = np.flatnonzero(primary[:, 3] == 0) + 1
    if not np.setdiff1d(gaps, border).size:
        return primary, []

    votes = aggregate_color_votes(match_previous(), previous)
    return fill_unmatched_regions(primary, *votes, labels, min_score=0.50, min_margin=0.10)


def score_frame(source, image, baseline, fills):
    official = source / "seg" / image.name
    truth = read_png(source / "gt" / image.name, "RGBA")
    colors = json.loads(official.with_suffix(".json").read_text(encoding="utf-8"))
    scores = evaluate(image, truth, read_png(official, "RGB"), colors)
    changed = sum(fill["pixels"] for fill in fills)
    added = baseline["unfilled_pixels"] - scores["unfilled_pixels"]
    correct = scores["correct_pixels"] - baseline["correct_pixels"]
    if any(scores[k] != baseline[k] for k in ("foreground_pixels", "foreground_regions")):
        raise ValueError(f"Foreground counts differ from the fixed run for {image}")
    if not 0 <= correct <= added <= changed:
        raise ValueError(f"Invalid fill counts for {image}")
    return dict(character=baseline["character"], frame=baseline["frame"], method="fixed_temporal",
                prediction=image.relative_to(BENCHMARK).as_posix(), filled_regions=len(fills),
                changed_pixels=changed, **scores, newly_filled_fg=added, newly_correct_fg=correct)


@torch.inference_mode()
def run_character(model, character, end):
    folder = OUTPUT / character
    folder.mkdir(parents=True, exist_ok=True)
    source = bench.DATA / character
    cache = BENCHMARK / "cache" / character / "frames"
    dataset = AnimeInferenceDataset()
    dataset.palette_seed = 42

    def inputs(t):
        return source / "line" / f"{t:04}.png", cache / f"{t:04}" / "seg.png"

    # The fixed runner reuses its checkpoints and computes any missing predictions.
    fixed.FIXED_DESTINATION.mkdir(parents=True, exist_ok=True)
    baselines = fixed.run_character(model, character, end, fixed.FIXED_DESTINATION / character,
                                    {fixed.FIXED_METHOD: (False, 0)}, full_test=True)
    previous = None
    rows = []
    resume = True
    for t, baseline in enumerate(baselines, 1):
        if baseline["frame"] != t or baseline["character"] != character or baseline["method"] != fixed.FIXED_METHOD:
            raise ValueError(f"Unexpected baseline for {character} frame {t}")
        checkpoint = folder / f"{t:04}.json"
        image = checkpoint.with_suffix(".png")
        if resume and checkpoint.is_file() and image.is_file():
            record = json.loads(checkpoint.read_text(encoding="utf-8"))
            row = record["row"]
            if (row["character"], row["frame"], row["method"]) != (character, t, "fixed_temporal"):
                raise ValueError(f"Unexpected checkpoint in {checkpoint}")
            previous = record["palette"]
            rows.append(row)
            continue

        # Every later prediction depends on this one, even if its own files survived.
        resume = False
        path = BENCHMARK / baseline["prediction"]
        palette = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        primary = np.array([palette[str(i)] for i in range(1, len(palette) + 1)])
        labels = read_seg_2_np(str(inputs(t)[1]))
        repaired, fills = temporal_fill(
            primary, labels, previous,
            lambda: match_regions(model, dataset, inputs(t), inputs(t - 1), None),
        )
        previous = model._color_dict(repaired)
        prediction = np.vstack(([0, 0, 0, 255], repaired)).astype(np.uint8)[labels]
        original = read_png(path, "RGBA")
        changed = np.any(prediction != original, axis=2)
        if (np.any(original[changed, 3] != 0) or np.any(prediction[changed, 3] != 255)
                or changed.sum() != sum(f["pixels"] for f in fills)):
            raise ValueError(f"Unexpected edits to {path}")

        pending = image.with_suffix(".tmp.png")
        Image.fromarray(prediction).save(pending, compress_level=1)
        pending.replace(image)
        row = score_frame(source, image, baseline, fills)
        bench.write_json(checkpoint, dict(row=row, palette=previous, fills=fills))
        rows.append(row)
        print(f"{character} {t:04}/{end:04}: {len(fills)} fills", flush=True)

    if end == fixed.FULL_FRAMES:
        bench.write_csv(folder / "scores.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", help="Run one test character")
    parser.add_argument("--frames", type=int, default=fixed.FULL_FRAMES, help="Number of targets per character")
    parser.add_argument("--plan-only", action="store_true", help="Check inputs without loading the model")
    args = parser.parse_args()
    if not 1 <= args.frames <= fixed.FULL_FRAMES:
        parser.error(f"--frames must be between 1 and {fixed.FULL_FRAMES}")
    selected = [args.character] if args.character else None
    characters = fixed.full_test_characters(selected, require_cache=False, end=args.frames)
    print(f"{len(characters)} characters x {args.frames} targets. Output: {OUTPUT}")
    if args.plan_only:
        return

    os.chdir(CODE)
    torch.set_num_threads(4)
    model = load_inference_model()
    rows = []
    for character in characters:
        rows.extend(run_character(model, character, args.frames))
    if args.character or args.frames != fixed.FULL_FRAMES:
        summary = OUTPUT / f"summary_{args.character or 'all'}_{args.frames:03}.csv"
    else:
        summary = OUTPUT / "summary_final.csv"
    summarize(rows, summary, EXTRA_COUNTS)
    print(summary)


if __name__ == "__main__":
    main()
