"""Run or resume the M3 reference-selection comparison"""

import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

from PIL import Image

from select_reference_frames import read_pairs, select_references, write_csv


CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
HANDOFF = PROJECT / "M3_BasicPBC_Dev_Handoff"
DATA = PROJECT.parent / "PaintBucket_Char_v2/PaintBucket_Char_v2/test/PaintBucket_Char_v2"
STRATEGIES = ("temporal", "visual", "dinov2_global", "dinov2_local")


def valid_prediction(path):
    try:
        with Image.open(path, formats=["PNG"]) as image:
            image.load()
    except (OSError, ValueError):
        return False
    return True


def colorize(tasks, output):
    work = output / "inference_batches"
    work.mkdir(exist_ok=True)
    predictions = {
        image.parent.name: image
        for image in sorted(work.glob("*/*/0001.png"))
        if valid_prediction(image)
    }
    pending = tasks.keys() - predictions.keys()
    print(f"Reusing {len(tasks) - len(pending)}/{len(tasks)} completed target/reference pairs.", flush=True)
    if not pending:
        return predictions
    batch = Path(mkdtemp(prefix="batch_", dir=work))
    for key in sorted(pending):
        shutil.copytree(tasks[key], batch / key)
    log = batch.with_suffix(".log")
    print(f"Running {len(pending)} pending pairs. Log: {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(
            [sys.executable, "-u", "inference_line_frames.py", "--path", str(batch), "--multi_clip",
             "--mode", "forward", "--raft_res", "320", "--palette_seed", "42"],
            cwd=CODE, stdout=stream, stderr=subprocess.STDOUT, check=True,
        )
    for key in pending:
        image = batch / key / "0001.png"
        if not valid_prediction(image):
            raise ValueError(f"Missing or invalid prediction: {image}")
        predictions[key] = image
    return predictions


def run(output, device, batch_size):
    if not output.exists():
        select_references(read_pairs(HANDOFF / "dev_pairs.csv"), DATA, output, 4, device, batch_size,
                          include_dinov2=True)

    scoring = {}
    tasks = {}
    for strategy in STRATEGIES:
        with (output / f"{strategy}_pairs.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        scoring[strategy] = {}
        for row in rows:
            pair_id = row["pair_id"]
            key = f'{pair_id}__ref_{row["ref_frame"]}'
            tasks.setdefault(key, output / strategy / pair_id)
            scoring[strategy][pair_id] = key
    predictions = colorize(tasks, output)

    summary = []
    for strategy, pairs in scoring.items():
        folder = output / "predictions" / strategy
        folder.mkdir(parents=True, exist_ok=True)
        for pair_id, key in pairs.items():
            shutil.copyfile(predictions[key], folder / f"{pair_id}.png")
        scores = output / f"{strategy}_scores.csv"
        subprocess.run(
            [sys.executable, str(HANDOFF / "evaluate_pairs.py"), "--pairs", str(output / f"{strategy}_pairs.csv"),
             "--data-root", str(DATA), "--predictions", str(folder), "--output", str(scores)],
            cwd=CODE, check=True,
        )
        with scores.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        counts = {metric: sum(int(row[metric]) for row in rows) for metric in
                  ("correct_pixels", "foreground_pixels", "correct_regions", "foreground_regions")}
        summary.append(dict(strategy=strategy, frames=len(rows), **counts,
                            pixel_accuracy=counts["correct_pixels"] / counts["foreground_pixels"],
                            region_accuracy=counts["correct_regions"] / counts["foreground_regions"]))
    pending_summary = output / "summary.tmp"
    write_csv(pending_summary, summary)
    pending_summary.replace(output / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "reference_selection_run/dinov2_m3")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Device for reference feature extraction")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    os.environ.setdefault("PYTHONUTF8", "1")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    import msvcrt

    with output.with_suffix(".lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.exit(1, "Another process is using this output directory\n")
        run(output, args.device, args.batch_size)


if __name__ == "__main__":
    main()
