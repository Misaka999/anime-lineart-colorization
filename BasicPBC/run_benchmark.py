"""Run the pinned BasicPBC test benchmark with resumable per-character batches"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from evaluate_pairs import read_png, score_pair


CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PAINTBUCKET_BENCHMARK_DIR",
                           CODE.parent.parent / "PaintBucket_v2_Full_Test")).resolve()
DATA = Path(os.environ.get("PAINTBUCKET_TEST_DATA",
                           CODE.parent.parent / "PaintBucket_Char_v2/PaintBucket_Char_v2/test/PaintBucket_Char_v2")).resolve()
BATCH_SIZE = 25
SEQUENCE_BATCH_SIZE = 5
COUNTS = ("correct_pixels", "foreground_pixels", "correct_regions", "foreground_regions")
sys.path.insert(0, str(CODE))


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2), encoding="utf-8")
    pending.replace(path)


def write_csv(path, rows):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def frame_name(frame):
    return f"{frame:04}"


def chunks(values, size):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def plan():
    characters = sorted(path.name for path in DATA.iterdir() if path.is_dir())
    if len(characters) != 10:
        raise ValueError(f"Expected 10 official test characters, found {len(characters)}")
    windows = [(start, min(start + 7, 299)) for start in range(0, 299, 7)]
    work = []
    for character in characters:
        for frame in range(300):
            name = frame_name(frame)
            for path in (f"line/{name}.png", f"gt/{name}.png", f"seg/{name}.png", f"seg/{name}.json"):
                if not (DATA / character / path).is_file():
                    raise FileNotFoundError(DATA / character / path)
        for kind in ("gt", "line"):
            sheet = DATA / character / "ref" / kind / "0000.png"
            if not sheet.is_file():
                raise FileNotFoundError(sheet)
        batches = [[1, 2], *chunks(list(range(3, 300)), BATCH_SIZE)]
        for index, batch in enumerate(batches):
            for method in ("history_and_fallback", "raft640", "automatic"):
                work.append((method, character, index, batch))
            if index == 0:
                work.append(("sequence", character, 0, windows[:1]))
        for index, batch in enumerate(chunks(windows[1:], SEQUENCE_BATCH_SIZE), start=1):
            work.append(("sequence", character, index, batch))
    return work


def preprocess(character, frame, design=False):
    from inference_line_frames import extract_color_dict, extract_seg_from_line
    from paint.utils import colorize_label_image

    name = frame_name(frame)
    source = DATA / character / ("ref" if design else "")
    folder = ROOT / "cache" / character / ("design" if design else "frames") / name
    folder.mkdir(parents=True, exist_ok=True)
    line = source / "line" / f"{name}.png"
    labels = folder / "seg.png"
    colors = folder / "seg.json"
    reference = folder / "gt.png"
    marker = folder / "complete.json"
    if not (marker.is_file() and all(path.is_file() for path in (labels, colors, reference))):
        extract_seg_from_line(str(line), str(labels))
        extract_color_dict(str(source / "gt" / f"{name}.png"), str(labels))
        colorize_label_image(str(labels), str(colors), str(reference))
        write_json(marker, {"completed": now()})
    return line, labels, colors, reference


def copy_frame(clip, index, prepared, color=False):
    line, segmentation, palette, reference = prepared
    name = frame_name(index)
    paths = [(line, f"line/{name}.png"), (segmentation, f"seg/{name}.png")]
    if color:
        paths.extend(((palette, f"seg/{name}.json"), (reference, f"gt/{name}.png")))
    for source, target in paths:
        dest = clip / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file():
            shutil.copy2(source, dest)


def make_pair(root, target, reference, target_frame):
    clip = root / frame_name(target_frame)
    copy_frame(clip, 0, reference, color=True)
    copy_frame(clip, 1, target)


def run_inference(root, mode="forward", resolution=320, backup=None):
    if not root.is_dir():
        return
    args = [sys.executable, "-u", "inference_line_frames.py", "--path", str(root),
            "--skip_seg", "--multi_clip", "--mode", mode, "--raft_res", str(resolution),
            "--palette_seed", "42"]
    if backup is not None:
        args.extend(("--fallback_path", str(backup), "--fallback_flow_cycle_px", "3",
                     "--fallback_flow_min_bad_fraction", "0.50"))
    log = root.with_name(root.name + ".log")
    print(f"{now()} inference {root.relative_to(ROOT)}", flush=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n{now()} {subprocess.list2cmdline(args)}\n")
        handle.flush()
        completed = subprocess.run(args, cwd=CODE, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Inference error {completed.returncode}. See {log}")


def score(character, frame, method, prediction, reference="", window=""):
    source = DATA / character
    name = frame_name(frame)
    labels = source / "seg" / f"{name}.png"
    image = read_png(prediction, "RGBA")
    target = read_png(source / "gt" / f"{name}.png", "RGBA")
    segments = read_png(labels, "RGB")
    palette = json.loads(labels.with_suffix(".json").read_text(encoding="utf-8"))
    result = score_pair(image, target, segments, palette)
    row = dict(character=character, frame=name, method=method, reference=reference,
               sequence_window=window, prediction=prediction.relative_to(ROOT).as_posix(), **{key: getattr(result, key) for key in COUNTS},
               iris_correct_pixels="", iris_pixels="", iris_correct_regions="", iris_regions="")
    if character == "Bocchi" and frame == 41 and not window:
        roi = json.loads((CODE.parent / "manifests/iris_roi.json").read_text(encoding="utf-8"))
        iris = score_pair(image, target, segments, {str(i): palette[str(i)] for i in roi["segment_ids"]})
        row.update(iris_correct_pixels=iris.correct_pixels, iris_pixels=iris.foreground_pixels,
                   iris_correct_regions=iris.correct_regions, iris_regions=iris.foreground_regions)
    return row


def sequence(character, batch, folder, workers):
    frames = sorted(set(itertools.chain.from_iterable(range(left, right + 1) for left, right in batch)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        prepared = dict(zip(frames, pool.map(lambda i: preprocess(character, i), frames), strict=True))
    view = preprocess(character, 0, design=True)
    scoring = []
    for left, right in batch:
        name = f"{left:04}_{right:04}"
        for mode in ("forward", "nearest"):
            for frame in range(left, right + 1):
                copy_frame(folder / mode / name, frame, prepared[frame], color=frame in (left, right))
        for frame in range(left + 1, right):
            make_pair(folder / "static", prepared[frame], view, frame)
            scoring.extend([
                (frame, "forward", folder / "forward" / name / f"{frame:04}.png", "", name),
                (frame, "nearest", folder / "nearest" / name / f"{frame:04}.png", "", name),
                (frame, "static_design_0000", folder / "static" / frame_name(frame) / "0001.png", "design_0000", name),
            ])
    for mode in ("forward", "nearest", "static"):
        run_inference(folder / mode, mode="nearest" if mode == "nearest" else "forward")
    return [score(character, *args) for args in scoring]


def paired(character, batch, folder, workers, with_fallback):
    frames = sorted({max(0, frame - offset) for frame in batch for offset in range(3 if with_fallback else 2)})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        prepared = dict(zip(frames, pool.map(lambda i: preprocess(character, i), frames), strict=True))
    scoring = []
    for frame in batch:
        fallback_case = with_fallback and frame >= 2
        primary = folder / ("primary" if fallback_case else "single")
        make_pair(primary, prepared[frame], prepared[frame - 1], frame)
        output = primary / frame_name(frame)
        if fallback_case:
            make_pair(folder / "backup", prepared[frame], prepared[frame - 2], frame)
            scoring.extend([
                (frame, "history_320", output / "0001_primary.png", frame_name(frame - 1)),
                (frame, "backup_only_t_minus_2", output / "0001_backup.png", frame_name(frame - 2)),
                (frame, "alpha_fallback", output / "0001_alpha_fallback.png", f"{frame-1:04}/{frame-2:04}"),
                (frame, "flow_fallback", output / "0001.png", f"{frame-1:04}/{frame-2:04}"),
            ])
        else:
            scoring.append((frame, "history_320" if with_fallback else "history_640",
                            output / "0001.png", frame_name(frame - 1)))
    if with_fallback:
        run_inference(folder / "primary", backup=folder / "backup")
    run_inference(folder / "single", resolution=320 if with_fallback else 640)
    return [score(character, *args) for args in scoring]


def chosen_references(character):
    from select_reference_frames import embed_line_art

    output = ROOT / "cache" / character / "automatic_choices.json"
    if output.is_file():
        return json.loads(output.read_text(encoding="utf-8"))
    paths = [DATA / character / "line" / f"{i:04}.png" for i in range(300)]
    features = embed_line_art(paths, "cuda", 4)
    choices = {}
    for frame in range(1, 300):
        target = features[paths[frame]]
        similarities = {i: float(target @ features[paths[i]]) for i in range(max(0, frame - 4), frame)}
        selected = max(similarities, key=lambda i: (similarities[i], i))
        choices[str(frame)] = {"selected": selected, "cosine_similarity": similarities}
    output.parent.mkdir(exist_ok=True, parents=True)
    write_json(output, choices)
    return choices


def automatic(character, batch, index, folder):
    baseline = ROOT / "experiments" / "history_and_fallback" / character / f"{index:03}" / "scores.csv"
    with baseline.open(newline="", encoding="utf-8") as handle:
        predictions = {int(row["frame"]): ROOT / row["prediction"]
                       for row in csv.DictReader(handle) if row["method"] == "history_320"}
    choices = chosen_references(character)
    scoring = []
    for frame in batch:
        reference = choices[str(frame)]["selected"]
        if reference != frame - 1:
            make_pair(folder / "pairs", preprocess(character, frame), preprocess(character, reference), frame)
            predictions[frame] = folder / "pairs" / frame_name(frame) / "0001.png"
        scoring.append((frame, "openclip_history_320", predictions[frame], frame_name(reference)))
    run_inference(folder / "pairs")
    return [score(character, *entry) for entry in scoring]


def summarize():
    groups = defaultdict(lambda: [0] * 5)
    for source in (ROOT / "experiments").glob("*/*/*/scores.csv"):
        with source.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for character in (row["character"], "ALL"):
                    counts = groups[character, row["method"]]
                    counts[0] += 1
                    for i, key in enumerate(COUNTS, start=1):
                        counts[i] += int(row[key])
    rows = [dict(character=character, method=method, frames=n, correct_pixels=p, foreground_pixels=tp,
                 correct_regions=r, foreground_regions=tr, pixel_accuracy=p / tp, region_accuracy=r / tr)
            for (character, method), (n, p, tp, r, tr) in sorted(groups.items())]
    if rows:
        write_csv(ROOT / "summary_partial.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-units", type=int, help="Stop after this many newly completed batches")
    args = parser.parse_args()
    if args.workers < 1 or (args.max_units is not None and args.max_units < 1):
        parser.error("Workers and maximum units must be positive")
    work = plan()
    protocol = {
        "test_characters": 10, "test_frames": 3000, "sequence_targets_per_method": 2560,
        "history_and_raft_targets_per_method": 2990, "fallback_targets_per_method": 2980,
        "raft_resolution": 320, "palette_seed": 42, "static_design_view": "0000",
        "sequence": "Windows of up to 8 consecutive frames with shared endpoint anchors",
        "alternate_reference": "t-2", "automatic_history": 4,
        "flow_cycle_pixels": 3, "flow_min_bad_fraction": 0.5,
        "units": [{"experiment": ex, "character": character, "batch": index, "inputs": batch}
                  for ex, character, index, batch in work],
    }
    write_json(ROOT / "plan.json", protocol)
    print(f"{len(work)} batches planned.", flush=True)
    if args.plan_only:
        return
    complete = sum((ROOT / "experiments" / ex / char / f"{idx:03}" / "scores.csv").is_file()
                   for ex, char, idx, _ in work)
    new = 0
    for experiment, character, index, batch in work:
        folder = ROOT / "experiments" / experiment / character / f"{index:03}"
        folder.mkdir(parents=True, exist_ok=True)
        csv_file = folder / "scores.csv"
        if csv_file.is_file():
            continue
        state = dict(experiment=experiment, character=character, batch=index, completed_batches=complete,
                     total_batches=len(work))
        write_json(ROOT / "progress.json", {**state, "status": "running", "updated": now()})
        print(f"{now()} {experiment}/{character}/{index:03}", flush=True)
        try:
            if experiment == "sequence":
                rows = sequence(character, batch, folder, args.workers)
            elif experiment == "automatic":
                rows = automatic(character, batch, index, folder)
            else:
                rows = paired(character, batch, folder, args.workers, experiment == "history_and_fallback")
            write_csv(csv_file, rows)
        except Exception as error:
            write_json(ROOT / "progress.json", {**state, "status": "failed", "error": str(error), "updated": now()})
            raise
        complete += 1
        new += 1
        summarize()
        write_json(ROOT / "progress.json", {**state, "status": "batch_completed",
                                            "completed_batches": complete, "updated": now()})
        if args.max_units == new:
            return
    if complete == len(work):
        shutil.copy2(ROOT / "summary_partial.csv", ROOT / "summary_final.csv")
        write_json(ROOT / "progress.json", {"status": "complete", "completed_batches": complete,
                                            "total_batches": len(work), "updated": now()})


if __name__ == "__main__":
    import msvcrt

    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "runner.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("Another benchmark process is already using this output directory")
        main()
