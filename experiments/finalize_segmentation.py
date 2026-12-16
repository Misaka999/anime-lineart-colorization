"""Resume the PaintBucket benchmark when needed and package its final results."""

import argparse
from collections import defaultdict
import csv
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from filelock import FileLock, Timeout
from PIL import Image, ImageDraw, ImageFont

from evaluation.evaluate_pairs import packed_channels, read_png
from experiments.benchmark_segmentation import recover_interrupted_row, segment, sequences, validate_references
from experiments.segmentation_results import FIELDS, MODES, read_rows, result_keys, summarize


def finish(args, expected):
    """Wait for a running benchmark, or explicitly resume missing rows before packaging."""
    output = args.output
    command = [
        sys.executable, "-m", "experiments.benchmark_segmentation", "--archive", str(args.archive),
        "--basicpbc", str(args.basicpbc), "--output", str(output), "--device", args.device, "--split", args.split,
    ]
    if args.checkpoint:
        command.extend(["--checkpoint", str(args.checkpoint)])
    csv_path = output / "per_frame.csv"
    stalled = 0
    last_count = -1
    while True:
        with FileLock(output / "benchmark.lock"):
            if args.resume:
                recover_interrupted_row(csv_path)
            rows = [r for r in read_rows(csv_path) if args.split in ("all", r["split"])]
            keys = result_keys(rows)
            if keys - expected:
                raise ValueError("The run includes frame IDs outside the selected archive")
            if keys == expected:
                with ZipFile(args.archive) as archive:
                    validate_references(sequences(archive.namelist(), args.split), rows)
                    publish(archive, args.basicpbc, output, args.bundle, args.search_limit, args.split)
                return
            if not args.resume:
                raise ValueError(f"Missing {len(expected - keys)} rows. Use --resume to run incomplete targets.")
            stalled = stalled + 1 if len(keys) <= last_count else 0
            if stalled >= 3:
                raise RuntimeError("No progress after three resume attempts. Inspect resume.log.")
            last_count = len(keys)

        print(f"Resuming at {last_count}/{len(expected)} rows. See resume.log for progress.", flush=True)
        with (output / "resume.log").open("a", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode == 2:
            raise RuntimeError("Benchmark configuration failed. Inspect resume.log.")


def dominant_ids(official, estimate):
    covered = (official > 0) & (estimate > 0)
    joint = (official[covered].astype(np.uint64) << 32) | estimate[covered].astype(np.uint64)
    values, counts = np.unique(joint, return_counts=True)
    choices = {}
    for combination, count in zip(values.tolist(), counts.tolist(), strict=True):
        label, inferred = combination >> 32, combination & 0xffffffff
        if count > choices.get(label, (0, 0))[0]:
            choices[label] = count, inferred
    return {label: inferred for label, (_, inferred) in choices.items()}


def rank_cases(rows, split, event):
    groups = defaultdict(dict)
    for row in rows:
        if row["split"] == split and row["status"] == "ok":
            groups[(split, row["character"], row["target"])][row["mode"]] = row
    candidates = []
    for key, modes in groups.items():
        if set(modes) != set(MODES):
            continue
        baseline, closing = modes["default"], modes["closing"]
        merges = int(closing["merged_model_regions"]) - int(baseline["merged_model_regions"])
        pixels = int(closing["correct_pixels"]) - int(baseline["correct_pixels"])
        if event == "repair":
            rank = (merges < 0, pixels > 0, -merges, pixels)
        else:
            rank = (merges > 0, pixels < 0, merges, -pixels)
        candidates.append((rank, key, modes))
    return [(key, modes) for _, key, modes in sorted(candidates, reverse=True)]


def local_change(truth, estimates, bridges, event):
    nearest = {mode: dominant_ids(truth, items) for mode, items in estimates.items()}
    before, after = nearest["default"], nearest["closing"]
    y, x = np.nonzero(bridges)
    # Test every sampled added-ink pixel against nearby official regions.
    stride = max(1, len(x) // 1600)
    best = None
    for cx, cy in zip(x[::stride], y[::stride], strict=True):
        dst = truth[max(0, cy - 10):cy + 11, max(0, cx - 10):cx + 11]
        labels, counts = np.unique(dst, return_counts=True)
        local = sorted(((int(c), int(a)) for a, c in zip(labels, counts, strict=True)
                        if a in before and a in after and c >= 5), reverse=True)[:5]
        for index, (size_a, a) in enumerate(local):
            for size_b, b in local[index + 1:]:
                was_joined, now_joined = before[a] == before[b], after[a] == after[b]
                if (was_joined, now_joined) != ((True, False) if event == "repair" else (False, True)):
                    continue
                score = min(size_a, size_b)
                if best is None or score > best[0]:
                    best = score, int(cx), int(cy), a, b
    return best, nearest


def font(size, bold=False):
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render_case(key, event, modes, line, truth, estimates, bridges, point, nearest):
    _, cx, cy, a, b = point
    # Cyan/amber stand for the two official regions; a fused region takes cyan.
    ink, cyan, amber = (40, 45, 65), (82, 204, 216), (247, 183, 82)
    width = 6 * 228 + 22
    board = Image.new("RGB", (width, 323), "#f1f4f9")
    draw = ImageDraw.Draw(board)
    title = "Short gap closed: two official regions separate" if event == "repair" else "False connection: two official regions merge"
    draw.text((12, 9), title, font=font(26, True), fill="#1a2e48")
    draw.text((12, 47), f"{key[0]} / {key[1]} / {key[2]}     Reference {modes['default']['reference']}     "
              f"Official regions {a} and {b}     Pink marks pixels added by closing",
              font=font(17), fill="#36516e")
    radius = 43
    region = np.s_[max(0, cy - radius):cy + radius, max(0, cx - radius):cx + radius]
    paper = np.full((*line[region].shape[:2], 3), 248, dtype=np.uint8)
    paper[line[region][:, :, 3] >= 127] = ink
    marked = paper.copy()
    marked[bridges[region]] = (221, 45, 133)

    def overlay(labels, left, right, split=False):
        pane = np.full_like(paper, 234)
        crop = labels[region]
        pane[crop == 0] = (249, 249, 249) if split else ink
        pane[crop == right] = amber
        pane[crop == left] = cyan
        return pane

    panels = [("Original line", paper), ("Closing bridge", marked),
              ("Official regions", overlay(truth, a, b, split=True))]
    for mode in MODES:
        left, right = nearest[mode].get(a, -1), nearest[mode].get(b, -2)
        panels.append((mode, overlay(estimates[mode], left, right)))
    for index, (label, pane) in enumerate(panels):
        x = 12 + 228 * index
        draw.text((x, 83), label, font=font(19, True), fill="#1a2e48")
        zoom = Image.fromarray(pane).resize((215, 215), Image.Resampling.NEAREST)
        board.paste(zoom, (x, 108))
    return board


def make_examples(archive, basicpbc, rows, destination, search_limit, splits=("test", "train")):
    sys.path.insert(0, str(basicpbc))
    from paint.closing import closing_bridges
    from paint.utils import read_line_2_np

    examples, missing = [], []
    used = set()
    with TemporaryDirectory(dir=destination) as directory:
        scratch = Path(directory)
        source = scratch / "source.png"
        for split in splits:
            for event in ("repair", "false_merge"):
                for key, modes in rank_cases(rows, split, event)[:search_limit]:
                    if key in used:
                        continue
                    _, character, frame = key
                    prefix = f"PaintBucket_Char_v2/{split}/PaintBucket_Char_v2/{character}"
                    source.write_bytes(archive.read(f"{prefix}/line/{frame}.png"))
                    line = read_line_2_np(source)
                    bridges = closing_bridges(line)
                    if not bridges.any():
                        continue
                    truth = packed_channels(read_png(BytesIO(archive.read(f"{prefix}/seg/{frame}.png")), "RGB"))
                    color_dir = "json_color" if split == "train" else "seg"
                    colors = json.loads(archive.read(f"{prefix}/{color_dir}/{frame}.json"))
                    truth[~np.isin(truth, [int(k) for k, v in colors.items() if v[3] > 0])] = 0
                    estimates = {mode: segment(source, scratch, mode, scratch / f"{mode}.png", frame)
                                 for mode in ("default", "closing")}
                    point, nearest = local_change(truth, estimates, bridges, event)
                    if point is None:
                        continue
                    estimates["trappedball"] = segment(source, scratch, "trappedball",
                                                       scratch / "trappedball.png", frame)
                    nearest["trappedball"] = dominant_ids(truth, estimates["trappedball"])
                    case = destination / f"{split}_{event}_{character}_{frame}.png"
                    render_case(key, event, modes, line, truth, estimates, bridges, point, nearest).save(case)
                    used.add(key)
                    examples.append(case)
                    break
                else:
                    missing.append(f"{split} / {event}")
    return examples, missing


def publish(archive, basicpbc, output, archive_output, search_limit, split="all"):
    rows = [r for r in read_rows(output / "per_frame.csv") if split in ("all", r["split"])]
    report = output / "handoff"
    report.mkdir(exist_ok=True)
    splits = ("train", "test") if split == "all" else (split,)
    frame_table = report / "per_frame.csv"
    with frame_table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    table = report / "summary.csv"
    summarize(frame_table, table, splits, require_common=True)
    with table.open(encoding="utf-8", newline="") as stream:
        summary = list(csv.DictReader(stream))
    for split_name in splits:
        with (report / f"{split_name}_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, list(summary[0]))
            writer.writeheader()
            writer.writerows(row for row in summary if row["split"] == split_name)
    examples, missing = make_examples(archive, basicpbc, rows, report, search_limit, splits)
    summary_names = [f"{name}_summary.csv" for name in splits]
    instructions = (
        "PaintBucket-Character v2 segmentation comparison\n\n"
        + " and ".join(summary_names) + "\nThe tables compare default, trappedball (radius 4), and closing "
        "(3 by 3 rectangular kernel). Rates are fractions in the CSV. Metrics are pooled over "
        "the same successfully evaluated targets for all three modes within each split. "
        "Per-frame results list failed cases and their reasons.\n\n"
        "Mean CIEDE2000 uses annotated foreground where truth and prediction are opaque. "
        "Unfilled rate is the fraction of opaque annotated truth foreground with prediction alpha below 255.\n\n"
        "Diagnostic images show the original contour, added bridge pixels and local segmentation maps. "
        "Cyan and amber correspond to the two labeled truth regions. A common fill color shows that a mode assigns "
        "both regions the same dominant segment. Examples are selected by observed topology around the bridge.\n"
        + (f"No verified example among the selected candidates for: {', '.join(missing)}.\n" if missing else "")
    )
    (report / "README.txt").write_text(instructions, encoding="utf-8")
    files = [report / name for name in (*summary_names, "README.txt")]
    files.extend(examples)
    files.append(frame_table)
    partial = archive_output.with_suffix(".zip.partial")
    with ZipFile(partial, "w", ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.name)
    with ZipFile(partial) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("ZIP validation failed")
    partial.replace(archive_output)
    print(f"Final package ready: {archive_output} ({len(examples)} diagnostic figures).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "output", "bundle"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--basicpbc", type=Path, default=Path("BasicPBC"))
    parser.add_argument("--search-limit", type=int, default=16)
    parser.add_argument("--split", choices=("all", "test", "train"), default="test")
    parser.add_argument("--resume", action="store_true", help="Start inference if rows are missing")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--checkpoint", type=Path, help="Override the weights used during resume")
    args = parser.parse_args()
    if args.bundle.suffix.lower() != ".zip" or args.bundle.resolve() == args.archive.resolve():
        parser.error("Use a separate .zip path for the output bundle")
    if args.search_limit < 1:
        parser.error("--search-limit must be positive")
    args.basicpbc = args.basicpbc.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.bundle.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        expected = {
            (group.split("/")[1], group.split("/")[-1], frame, mode)
            for group, frames in sequences(archive.namelist(), args.split).items()
            for frame in frames[1:] for mode in MODES
        }
    if not expected:
        parser.error("No matching PaintBucket v2 frame pairs were found")
    try:
        with FileLock(args.output / "supervisor.lock", timeout=0):
            finish(args, expected)
    except Timeout:
        parser.error("Another finalizer is active for this output directory")
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
