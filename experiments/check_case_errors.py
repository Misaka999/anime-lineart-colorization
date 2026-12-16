"""Print changed pixel counts and the four largest remaining errors per Amy target."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.evaluate_pairs import packed_channels, read_png
from experiments.run_comparison import PAIRS, read_csv


def largest_errors(regions, errors):
    """Return region IDs, incorrect pixel counts and inclusive region bounds."""
    ids, counts = np.unique(regions[errors], return_counts=True)
    for count, label in sorted(zip(counts.tolist(), ids.tolist()), reverse=True)[:4]:
        y, x = np.where(regions == label)
        yield label, count, (int(x.min()), int(y.min()), int(x.max()), int(y.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Output of experiments.run_comparison")
    args = parser.parse_args()
    for pair in read_csv(PAIRS):
        pid = pair["pair_id"]
        work = args.run / "selection/temporal" / pid
        target = read_png(args.data_root / pair["target_gt"], "RGBA")
        seg_path = args.data_root / pair["target_seg"]
        regions = packed_channels(read_png(seg_path, "RGB"))
        colors = json.loads(seg_path.with_suffix(".json").read_text(encoding="utf-8"))
        foreground = np.isin(regions, [int(k) for k, val in colors.items() if int(k) > 0 and val[3] > 0])
        primary = read_png(work / "0001_primary.png", "RGBA")
        backup = read_png(work / "0001_backup.png", "RGBA")
        fallback = read_png(work / "0001.png", "RGBA")
        for name, prediction in (("primary", primary), ("backup", backup), ("fallback", fallback)):
            changed = np.any(primary != prediction, axis=-1)
            errors = foreground & np.any(target != prediction, axis=-1)
            print(pid, name, "changed", changed.sum(), "foreground errors", errors.sum(),
                  "largest (region, errors, bounds)", list(largest_errors(regions, errors)))


if __name__ == "__main__":
    main()
