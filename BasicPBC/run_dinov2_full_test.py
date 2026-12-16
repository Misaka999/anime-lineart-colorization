"""Run the four reference selectors on the completed PaintBucket v2 test benchmark"""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

from run_dinov2_comparison import PROJECT, STRATEGIES, valid_prediction
from select_reference_frames import dinov2_patch_similarity, embed_dinov2_line_art


BENCHMARK = PROJECT.parent / "PaintBucket_v2_Full_Test"
sys.path.insert(0, str(BENCHMARK))
import run_benchmark as bench


OUTPUT = BENCHMARK / "dinov2_full_test"
BATCH_SIZE = 25


def existing_results():
    """Index finished predictions by the exact target and reference frame"""
    status = json.loads((BENCHMARK / "progress.json").read_text(encoding="utf-8"))
    if status["status"] != "complete":
        raise ValueError("The original full-test benchmark must be complete")
    baselines, visual, predictions = {}, {}, {}
    for experiment in ("history_and_fallback", "automatic"):
        for table in sorted((BENCHMARK / "experiments" / experiment).glob("*/*/scores.csv")):
            with table.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    method = row["method"]
                    if method not in ("history_320", "openclip_history_320", "backup_only_t_minus_2"):
                        continue
                    character, frame, reference = row["character"], int(row["frame"]), int(row["reference"])
                    image = BENCHMARK / row["prediction"]
                    if not image.is_file():
                        raise FileNotFoundError(image)
                    predictions[character, frame, reference] = row
                    if method == "history_320":
                        if reference != frame - 1:
                            raise ValueError(f"Unexpected temporal reference for {character}/{frame}")
                        baselines[character, frame] = row
                    elif method == "openclip_history_320":
                        visual[character, frame] = row
    characters = sorted(p.name for p in bench.DATA.iterdir() if p.is_dir())
    expected = {(character, frame) for character in characters for frame in range(1, 300)}
    if len(characters) != 10 or baselines.keys() != expected or visual.keys() != expected:
        raise ValueError("Expected both baselines for all 2,990 test targets")
    return characters, baselines, visual, predictions


def select_character(character, visual, device, batch_size):
    folder = OUTPUT / character
    folder.mkdir(exist_ok=True)
    manifest = folder / "selections.csv"
    if manifest.is_file():
        with manifest.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if [int(row["frame"]) for row in rows] != list(range(1, 300)):
            raise ValueError(f"Incomplete selection checkpoint: {manifest}")
        return rows

    print(f"{character}: extracting DINOv2 features for 300 frames", flush=True)
    paths = [bench.DATA / character / "line" / f"{frame:04}.png" for frame in range(300)]
    features = embed_dinov2_line_art(paths, device, batch_size)
    rows, candidates = [], []
    for frame in range(1, 300):
        target_cls, target_patches = features[paths[frame]]
        references = range(frame - 1, max(-1, frame - 5), -1)
        global_scores, local_scores = {}, {}
        for reference in references:
            ref_cls, ref_patches = features[paths[reference]]
            global_scores[reference] = float(target_cls.dot(ref_cls))
            local_scores[reference] = dinov2_patch_similarity(target_patches, ref_patches)
            candidates.append(dict(frame=frame, reference=reference, dinov2_global=global_scores[reference],
                                   dinov2_local=local_scores[reference]))
        rows.append(dict(frame=frame, temporal=frame - 1, visual=int(visual[character, frame]["reference"]),
                         dinov2_global=max(global_scores, key=global_scores.get),
                         dinov2_local=max(local_scores, key=local_scores.get)))
    bench.write_csv(folder / "candidate_scores.csv", candidates)
    bench.write_csv(manifest, rows)
    return rows


def new_predictions(character, pending):
    work = OUTPUT / character / "inference_batches"
    work.mkdir(exist_ok=True)
    recovered = {}
    for image in sorted(work.glob("*/*/0001.png")):
        key = tuple(map(int, image.parent.name.split("_")))
        if key in pending and valid_prediction(image):
            recovered[key] = image
    missing = sorted(pending - recovered.keys())
    print(f"{character}: {len(pending)} new combinations, {len(recovered)} recovered, {len(missing)} pending",
          flush=True)
    for batch in bench.chunks(missing, BATCH_SIZE):
        folder = Path(mkdtemp(prefix="batch_", dir=work))
        for frame, reference in batch:
            clip = folder / f"{frame:04}_{reference:04}"
            for index, original in ((0, reference), (1, frame)):
                name = f"{original:04}"
                cache = BENCHMARK / "cache" / character / "frames" / name
                prepared = (bench.DATA / character / "line" / f"{name}.png",
                            cache / "seg.png", cache / "seg.json", cache / "gt.png")
                bench.copy_frame(clip, index, prepared, color=index == 0)
        bench.run_inference(folder)
        for frame, reference in batch:
            image = folder / f"{frame:04}_{reference:04}" / "0001.png"
            if not valid_prediction(image):
                raise ValueError(f"Missing or invalid prediction: {image}")
            recovered[frame, reference] = image
    return recovered


def run(device, batch_size):
    characters, baselines, visual, existing = existing_results()
    selections = {char: select_character(char, visual, device, batch_size) for char in characters}
    pending = {
        char: {(int(row["frame"]), int(row[method])) for row in selections[char]
               for method in STRATEGIES if (char, int(row["frame"]), int(row[method])) not in existing}
        for char in characters
    }
    count = sum(map(len, pending.values()))
    bench.write_json(OUTPUT / "plan.json", dict(target_frames=2990, strategies=STRATEGIES,
                     new_predictions=count, new_predictions_by_character={c: len(p) for c, p in pending.items()}))
    print(f"Selection complete: 2,990 targets, {count} additional BasicPBC predictions", flush=True)
    tables = []
    for character in characters:
        table = OUTPUT / character / "scores.csv"
        if not table.is_file():
            bench.write_json(OUTPUT / "progress.json", dict(status="running", character=character,
                             complete_characters=len(tables), total_characters=len(characters)))
            predicted = new_predictions(character, pending[character])
            for (frame, reference), image in predicted.items():
                existing[character, frame, reference] = bench.score(character, frame, "", image, f"{reference:04}")
            rows = []
            for selected in selections[character]:
                frame = int(selected["frame"])
                baseline = baselines[character, frame]
                for method in STRATEGIES:
                    reference = int(selected[method])
                    row = existing[character, frame, reference]
                    if any(int(row[key]) != int(baseline[key]) for key in ("foreground_pixels", "foreground_regions")):
                        raise ValueError(f"Scoring denominators differ for {character}/{frame}")
                    rows.append(dict(row, method=method))
            bench.write_csv(table, rows)
        tables.append(table)
        summarize(tables, OUTPUT / "summary_partial.csv")
    summarize(tables, OUTPUT / "summary_final.csv")
    bench.write_json(OUTPUT / "progress.json", dict(status="complete", complete_characters=len(tables),
                     total_characters=len(characters)))
    print(f"Completed: {OUTPUT / 'summary_final.csv'}", flush=True)


def summarize(tables, output):
    totals = defaultdict(lambda: [0] * 5)
    for table in tables:
        with table.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                for character in (row["character"], "ALL"):
                    aggregate = totals[character, row["method"]]
                    aggregate[0] += 1
                    for index, metric in enumerate(bench.COUNTS, start=1):
                        aggregate[index] += int(row[metric])
    bench.write_csv(output, [
        dict(character=character, method=method, frames=n, correct_pixels=p, foreground_pixels=tp,
             correct_regions=r, foreground_regions=tr, pixel_accuracy=p / tp, region_accuracy=r / tr)
        for (character, method), (n, p, tp, r, tr) in sorted(totals.items())
    ])


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Device for DINOv2 feature extraction")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    os.environ.setdefault("PYTHONUTF8", "1")
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "runner.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.exit(1, "Another process is using this experiment directory\n")
        run(args.device, args.batch_size)


if __name__ == "__main__":
    main()
