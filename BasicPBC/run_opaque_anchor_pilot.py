"""Run fixed-reference opaque color correction on the pilot or full test set"""

import argparse
import csv
import json
import os

import numpy as np
import torch

from basicsr.data.pbc_inference_dataset import AnimeInferenceDataset
from inference_line_frames import extract_seg_from_line
from basicsr.models.reference_fallback import aggregate_color_votes, fill_unmatched_regions, winning_colors
from paint.utils import colorize_label_image, read_seg_2_np
from run_propagation_fallback import (BENCHMARK, CODE, OUTPUT, bench, evaluate, load_inference_model,
                                      match_regions, read_png, summarize)


CHARACTER = "Ichika"
ANCHORS = {"first_frame": (False, 0), "design_full": (True, 0), "design_face": (True, 4)}
DESTINATION = BENCHMARK / "opaque_anchor_pilot" / CHARACTER
FULL_DESTINATION = BENCHMARK / "first_frame_opaque_full_test"
FORWARD_DESTINATION = BENCHMARK / "single_keyframe_forward_full_test"
COMBINED_DESTINATION = BENCHMARK / "first_frame_fill_and_correct_pilot"
FILL_ONLY_DESTINATION = BENCHMARK / "first_frame_fill_only_full_test"
COMBINED_CHARACTERS = ("Bocchi", "Ichika")
COMBINED_METHOD = "first_frame_fill_and_correct"
FILL_ONLY_METHOD = "first_frame_fill_only"
FIXED_METHOD = "fixed_first_frame"
FIXED_DESTINATION = BENCHMARK / "fixed_first_frame_full_test"
FULL_FRAMES = 299
MIN_ANCHOR_VOTE = 0.60
MIN_ANCHOR_MARGIN = 0.15
MIN_GAIN = 0.12


def correct_opaque(primary, fixed, labels):
    """Replace a non-border opaque color when a fixed reference wins decisively"""
    primary_colors, primary_votes = primary
    fixed_colors, fixed_votes = fixed
    primary_winner = primary_votes.argmax(axis=1)
    fixed_winner = fixed_votes.argmax(axis=1)
    original = winning_colors(*primary)
    suggestion = winning_colors(*fixed)
    corrected = original.copy()
    border = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    audit = []
    for index in range(len(corrected)):
        old_vote = float(primary_votes[index, primary_winner[index]])
        color_index = fixed_winner[index]
        new_vote = float(fixed_votes[index, color_index])
        alternatives = np.arange(len(fixed_colors)) != color_index
        competing = fixed_votes[index, alternatives]
        nonopaque = fixed_colors[alternatives, 3] != 255
        runner_up = max(float(competing[~nonopaque].max(initial=0)), float(competing[nonopaque].sum()))
        margin = new_vote - runner_up
        changed = False
        if (index + 1 not in border and original[index, 3] == suggestion[index, 3] == 255
                and not np.array_equal(original[index], suggestion[index])
                and new_vote >= MIN_ANCHOR_VOTE and margin >= MIN_ANCHOR_MARGIN
                and new_vote - old_vote >= MIN_GAIN):
            corrected[index] = suggestion[index]
            changed = True
        audit.append(dict(region=index + 1, before=original[index].tolist(), proposed=suggestion[index].tolist(),
                          previous_vote=old_vote, anchor_vote=new_vote, anchor_margin=margin, changed=changed))
    return corrected, audit


@torch.inference_mode()
def run_character(model, character, end, destination, anchors, *, full_test=False, fill_transparent=False):
    destination.mkdir(exist_ok=True)
    dataset = AnimeInferenceDataset()
    dataset.palette_seed = 42
    source = bench.DATA / character
    cache = BENCHMARK / "cache" / character / "frames"
    frames = [(source / "line" / f"{i:04}.png", cache / f"{i:04}" / "seg.png") for i in range(end + 1)]
    seed = cache / "0000"
    fixed_only = FIXED_METHOD in anchors
    if fixed_only:
        bench.preprocess(character, 0)
    first_reference = (*frames[0], seed / "seg.json", seed / "gt.png")
    references = {}
    for method, anchor in anchors.items():
        if anchor is None:
            continue
        design, frame = anchor
        references[method] = bench.preprocess(character, frame, design=True) if design else first_reference
    reference_palettes = {method: json.loads(palette.read_text(encoding="utf-8"))
                          for method, (_, _, palette, _) in references.items()}
    palettes = dict.fromkeys(anchors, json.loads((seed / "seg.json").read_text(encoding="utf-8")))
    scores = []

    recover = True
    for frame in range(1, end + 1):
        name = f"{frame:04}"
        checkpoint = destination / f"{name}.json"
        paths = {method: destination / method / f"{name}.png" for method in anchors}
        if fixed_only and recover:
            recover = frames[frame][1].is_file() and paths[FIXED_METHOD].with_suffix(".json").is_file()
        if recover and checkpoint.is_file() and all(path.is_file() for path in paths.values()):
            record = json.loads(checkpoint.read_text(encoding="utf-8"))
            palettes = record["palettes"]
            scores.extend(record["rows"])
            continue
        recover = False
        if fixed_only:
            # Prepare target segmentation from line art only when the shared cache is absent
            line, segmentation = frames[frame]
            if not segmentation.is_file():
                segmentation.parent.mkdir(parents=True, exist_ok=True)
                temporary = segmentation.with_suffix(".tmp.png")
                extract_seg_from_line(str(line), str(temporary))
                temporary.replace(segmentation)
            immediate_scores = match_regions(model, dataset, frames[frame], frames[0], seed / "gt.png")
        else:
            immediate_scores = match_regions(model, dataset, frames[frame], frames[frame - 1],
                                             seed / "gt.png" if frame == 1 else None)
        if references and frame > 1 and not fixed_only:
            labels = read_seg_2_np(str(frames[frame][1]))
        record = {"palettes": {}, "rows": [], "audit": {}}
        fills_by_method = {}
        for method in anchors:
            palette = reference_palettes[method] if method == FIXED_METHOD else palettes[method]
            primary = aggregate_color_votes(immediate_scores, palette)
            fills = []
            if frame == 1 or method not in references or method == FIXED_METHOD:
                corrected = winning_colors(*primary)
                audit = []
            else:
                line, segmentation, _, colored = references[method]
                fixed_scores = match_regions(model, dataset, frames[frame], (line, segmentation), colored)
                fixed = aggregate_color_votes(fixed_scores, reference_palettes[method])
                if method == FILL_ONLY_METHOD:
                    corrected = winning_colors(*primary)
                    audit = []
                else:
                    corrected, audit = correct_opaque(primary, fixed, labels)
                if fill_transparent:
                    # Opaque replacements preserve alpha, so existing transparent regions are unchanged here
                    corrected, fills = fill_unmatched_regions(corrected, *fixed, labels, 0.50, 0.10)
            record["audit"][method] = audit
            record["palettes"][method] = model._color_dict(corrected)
            fills_by_method[method] = fills
        if fill_transparent:
            record["transparent_fills"] = fills_by_method

        # Only the evaluation step reads the target colors and annotations
        truth = read_png(source / "gt" / f"{name}.png", "RGBA")
        official = source / "seg" / f"{name}.png"
        official_labels = read_png(official, "RGB")
        colors = json.loads(official.with_suffix(".json").read_text(encoding="utf-8"))
        for method, image in paths.items():
            image.parent.mkdir(exist_ok=True)
            palette_path = image.with_suffix(".json")
            bench.write_json(palette_path, record["palettes"][method])
            temporary = image.with_suffix(".tmp.png")
            colorize_label_image(str(frames[frame][1]), str(palette_path), str(temporary))
            temporary.replace(image)
            edits = sum(row["changed"] for row in record["audit"][method])
            row = dict(character=character, frame=frame, method=method,
                       prediction=image.relative_to(BENCHMARK).as_posix(), filled_regions=len(fills_by_method[method]),
                       **evaluate(image, truth, official_labels, colors))
            if full_test:
                row["opaque_replacements"] = edits
            record["rows"].append(row)
            message = f"{character} {name}/{end:04} {method}: {edits} opaque replacements"
            if fill_transparent:
                message += f", {row['filled_regions']} transparent fills"
            print(message, flush=True)
        bench.write_json(checkpoint, record)
        palettes = record["palettes"]
        scores.extend(record["rows"])
    return scores


def run_pilot(model, end):
    baseline = OUTPUT / CHARACTER / "scores_008.csv"
    with baseline.open(newline="", encoding="utf-8") as stream:
        scores = [dict(row, prediction=f'{OUTPUT.name}/{row["prediction"]}',
                       filled_regions=int(row["filled_regions"]),
                       **{key: int(row[key]) for key in (*bench.COUNTS, "unfilled_pixels")})
                  for row in csv.DictReader(stream) if int(row["frame"]) <= end]
    scores.extend(run_character(model, CHARACTER, end, DESTINATION, ANCHORS))
    bench.write_csv(DESTINATION / f"scores_{end:03}.csv", scores)
    summarize(scores, DESTINATION / f"summary_{end:03}.csv")


def full_test_characters(selected=None, *, require_cache=True, end=FULL_FRAMES):
    characters = sorted(path.name for path in bench.DATA.iterdir() if path.is_dir())
    if selected is None and len(characters) != 10:
        raise ValueError(f"Expected 10 official test characters, found {len(characters)}")
    if selected is not None:
        missing = set(selected) - set(characters)
        if missing:
            raise ValueError(f"Missing test characters: {', '.join(sorted(missing))}")
        characters = list(selected)
    for character in characters:
        source = bench.DATA / character
        cache = BENCHMARK / "cache" / character / "frames"
        required = [source / "gt" / "0000.png"]
        if require_cache:
            required.extend(cache / "0000" / name for name in ("gt.png", "seg.json"))
        for frame in range(end + 1):
            name = f"{frame:04}"
            required.append(source / "line" / f"{name}.png")
            if require_cache:
                required.append(cache / name / "seg.png")
            if frame:
                required.extend((source / "gt" / f"{name}.png", source / "seg" / f"{name}.png",
                                 source / "seg" / f"{name}.json"))
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
    return characters


def completed_combined_scores(folder, character):
    table = folder / "scores.csv"
    if not table.is_file():
        return None
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != FULL_FRAMES:
        return None
    for frame, row in enumerate(rows, 1):
        name = f"{frame:04}"
        if (row["character"] != character or row["method"] != COMBINED_METHOD or int(row["frame"]) != frame
                or not (folder / f"{name}.json").is_file()
                or not (folder / COMBINED_METHOD / f"{name}.png").is_file()):
            return None
    count_fields = (*bench.COUNTS, "unfilled_pixels", "filled_regions", "opaque_replacements")
    return [dict(row, **{field: int(row[field]) for field in count_fields}) for row in rows]


def run_full_test(model, characters, destination, *, forward_only=False, fill_transparent=False,
                  extend_combined=False, fill_only=False, fixed_only=False):
    scores = []
    progress = destination / ("progress_full.json" if extend_combined else "progress.json")
    summary = "summary_full" if extend_combined else "summary"
    method = COMBINED_METHOD if fill_transparent else "first_frame"
    if fill_only:
        method = FILL_ONLY_METHOD
    if fixed_only:
        method = FIXED_METHOD
    anchors = {"forward": None} if forward_only else {method: ANCHORS["first_frame"]}
    extra_counts = () if forward_only else ("opaque_replacements",)
    for index, character in enumerate(characters):
        bench.write_json(progress, dict(status="running", character=character, completed_characters=index,
                                         total_characters=len(characters), scored_frames=len(scores),
                                         target_frames=FULL_FRAMES * len(characters)))
        folder = destination / character
        rows = completed_combined_scores(folder, character) if extend_combined else None
        if rows is None:
            rows = run_character(model, character, FULL_FRAMES, folder, anchors, full_test=not forward_only,
                                 fill_transparent=fill_transparent or fill_only)
            bench.write_csv(folder / "scores.csv", rows)
        else:
            print(f"{character}: reused {len(rows)} saved targets", flush=True)
        scores.extend(rows)
        summarize(scores, destination / f"{summary}_partial.csv", extra_counts=extra_counts)
    summarize(scores, destination / f"{summary}_final.csv", extra_counts=extra_counts)
    bench.write_json(progress, dict(status="complete", completed_characters=len(characters),
                                     total_characters=len(characters), scored_frames=len(scores),
                                     target_frames=FULL_FRAMES * len(characters)))


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--frames", type=int, choices=range(1, 9), default=8, help="Ichika pilot targets")
    scope.add_argument("--full-test", action="store_true", help="2,990 targets with the first-frame anchor only")
    scope.add_argument("--forward-full-test", action="store_true", help="2,990 targets using plain forward from frame 0000")
    scope.add_argument("--combined-pilot", action="store_true", help="598 Bocchi and Ichika targets with both first-frame repairs")
    scope.add_argument("--combined-full-test", action="store_true", help="extend the combined pilot to all 2,990 test targets")
    scope.add_argument("--fill-only-full-test", action="store_true", help="2,990 targets with only first-frame transparent fills")
    scope.add_argument("--fixed-first-frame-full-test", action="store_true",
                       help="2,990 independent targets using only the real colored frame 0000")
    parser.add_argument("--plan-only", action="store_true", help="validate full-test inputs and exit before inference")
    args = parser.parse_args()
    combined = args.combined_pilot or args.combined_full_test
    full_test = args.full_test or args.forward_full_test or combined or args.fill_only_full_test or args.fixed_first_frame_full_test
    if args.plan_only and not full_test:
        parser.error("--plan-only requires a full-test mode")
    destination = DESTINATION
    if full_test:
        characters = full_test_characters(COMBINED_CHARACTERS if args.combined_pilot else None,
                                          require_cache=not args.fixed_first_frame_full_test)
        if args.fixed_first_frame_full_test:
            destination = FIXED_DESTINATION
        elif args.fill_only_full_test:
            destination = FILL_ONLY_DESTINATION
        elif combined:
            destination = COMBINED_DESTINATION
        else:
            destination = FORWARD_DESTINATION if args.forward_full_test else FULL_DESTINATION
        print(f"{len(characters)} characters x {FULL_FRAMES} targets = {len(characters) * FULL_FRAMES}", flush=True)
        print(f"Output: {destination}", flush=True)
        if args.combined_full_test and args.plan_only:
            for character in characters:
                rows = completed_combined_scores(destination / character, character)
                print(f"{character}: {'reuse completed scores' if rows else 'run or resume'}", flush=True)
    if args.plan_only:
        return
    os.chdir(CODE)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "runner.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.exit(1, "Another opaque-anchor run is using this output directory\n")
        model = load_inference_model()
        if full_test:
            run_full_test(model, characters, destination, forward_only=args.forward_full_test,
                          fill_transparent=combined, extend_combined=args.combined_full_test,
                          fill_only=args.fill_only_full_test, fixed_only=args.fixed_first_frame_full_test)
        else:
            run_pilot(model, args.frames)


if __name__ == "__main__":
    main()
