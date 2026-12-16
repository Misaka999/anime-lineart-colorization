"""Measure which test-region colors occur in the same character's first frame.

This diagnostic uses annotations only. It does not measure model accuracy.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from PIL import Image


TEST = "PaintBucket_Char_v2/test/PaintBucket_Char_v2/"
FIELDS = (
    "character", "targets", "first_frame_unique_foreground_rgba",
    "regions_with_color_in_first_frame", "foreground_regions",
    "pixels_with_color_in_first_frame", "foreground_pixels",
    "region_coverage_pct", "area_weighted_coverage_pct",
)


def foreground_areas(archive, name, frame):
    """Return (RGBA, area) per visible region, keeping same-color regions separate."""
    base = f"{TEST}{name}/seg/{frame:04d}"
    labels = json.loads(archive.read(base + ".json"))
    with Image.open(BytesIO(archive.read(base + ".png")), formats=["PNG"]) as image:
        histogram = image.convert("RGB").getcolors(maxcolors=65536)
    if not histogram:
        raise ValueError(f"Invalid region map at {base}")
    areas = []
    for count, rgb in histogram:
        label = int.from_bytes(bytes(rgb), "big")
        if label and str(label) in labels and labels[str(label)][3] > 0:
            areas.append((tuple(labels[str(label)]), count))
    if not areas:
        raise ValueError(f"No annotated foreground at {base}")
    return areas


def analyze(archive, name, frames, totals):
    palette = {rgba for rgba, _ in foreground_areas(archive, name, 0)}
    hits_r = hits_px = regions = pixels = 0
    for frame in frames[1:]:
        areas = foreground_areas(archive, name, frame)
        n = sum(area for _, area in areas)
        if totals is not None and totals.get((name, frame)) != (len(areas), n):
            raise ValueError(f"Missing or inconsistent foreground counts for {name} {frame:04d}")
        regions += len(areas)
        pixels += n
        for rgba, area in areas:
            if rgba in palette:
                hits_r += 1
                hits_px += area
    return [name, len(frames) - 1, len(palette), hits_r, regions, hits_px, pixels]


def coverage(archive_path, output, per_frame=None):
    totals = None
    if per_frame is not None:
        with per_frame.open(encoding="utf-8-sig", newline="") as stream:
            totals = {(r["character"], int(r["target"])): (int(r["foreground_regions"]), int(r["foreground_pixels"]))
                      for r in csv.DictReader(stream)
                      if r["split"] == "test" and r["mode"] == "default" and r["status"] == "ok"}

    with ZipFile(archive_path) as archive:
        groups = defaultdict(list)
        for path in archive.namelist():
            if not path.startswith(TEST) or not path.endswith(".png"):
                continue
            parts = path[len(TEST):].split("/")
            if len(parts) == 3 and parts[1] == "seg" and parts[2][:-4].isdigit():
                groups[parts[0]].append(int(parts[2][:-4]))
        if not groups:
            raise ValueError("No PaintBucket-Character v2 test sequences found")
        for name, frames in groups.items():
            frames.sort()
            if len(frames) < 2 or frames != list(range(len(frames))):
                raise ValueError(f"Expected contiguous frames starting at 0000 for {name}")

        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(lambda name: analyze(archive, name, groups[name], totals), sorted(groups)))

    targets = sum(row[1] for row in rows)
    if totals is not None and targets != len(totals):
        raise ValueError("The score table and test archive have different target sets")
    rows.append(["ALL", targets, ""] + [sum(row[i] for row in rows) for i in range(3, 7)])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for row in rows:
            writer.writerow(row + [f"{100 * row[3] / row[4]:.6f}", f"{100 * row[5] / row[6]:.6f}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Official PaintBucket-Character v2 ZIP")
    parser.add_argument("--output", type=Path, required=True, help="Coverage CSV")
    parser.add_argument("--per-frame", type=Path, help="Cross-check counts against the segmentation per_frame.csv")
    args = parser.parse_args()
    try:
        coverage(args.archive, args.output, args.per_frame)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.error(str(error))
    print(f"Saved palette coverage to {args.output}")


if __name__ == "__main__":
    main()
