"""Rebuild the small, renumbered BasicPBC inputs from the official test directory."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile

from evaluation.collect_predictions import OUTPUT_MAP


def prepare(run, data_root, output):
    """Copy only reference colors and line art. Leave target colors for scoring."""
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty destination for each experiment")
    with OUTPUT_MAP.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["run"] == run]
    if not rows:
        raise ValueError(f"No clip mapping for {run}")
    sources = {}
    for row in rows:
        base = data_root / row["clip_id"]
        folder = output / row["clip"]
        anchor = row["reference_frame"]
        ref = base / "ref" if anchor.startswith("design_sheet_") else base
        anchor = anchor.removeprefix("design_sheet_")
        for kind in ("gt", "line"):
            sources[folder / kind / "0000.png"] = ref / kind / f"{anchor}.png"
        sources[folder / "line" / (row["output_frame"] + ".png")] = (
            base / "line" / (row["source_target_frame"] + ".png")
        )
    if run == "forward":
        # Preserve the full 0040–0047 clip. Forward skips the known endpoint.
        for kind in ("gt", "line"):
            sources[output / "bocchi_0040_0047" / kind / "0007.png"] = data_root / "Bocchi" / kind / "0047.png"
    for src in sources.values():
        if not src.is_file():
            raise FileNotFoundError(src)
    for dest, src in sources.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        copyfile(src, dest)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("dev", "static", "forward", "nearest", "iris"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = prepare(args.run, args.data_root, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Prepared {count} targets in {args.output}")


if __name__ == "__main__":
    main()
