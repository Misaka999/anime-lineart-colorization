"""Map the M3 clip outputs back to target IDs and write a scoring manifest."""

import argparse
import csv
from pathlib import Path
import shutil


OUTPUT_MAP = Path(__file__).resolve().parents[1] / "manifests" / "output_map.csv"


def collect(run, run_directory, output_directory):
    with OUTPUT_MAP.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["run"] == run]
    if not rows or len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate pair IDs for {run}")

    # Refuse a partial run before copying any files. Otherwise old predictions
    # from another method could be scored in place of missing ones.
    sources = [run_directory / row["clip"] / (row["output_frame"] + ".png") for row in rows]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing predictions\n" + "\n".join(missing))

    output_directory.mkdir(parents=True, exist_ok=True)
    fields = ("pair_id", "split", "clip_id", "ref_frame", "target_frame", "target_gt", "target_seg")
    with (output_directory / "pairs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row, source in zip(rows, sources, strict=True):
            name, frame = row["clip_id"], row["source_target_frame"]
            shutil.copyfile(source, output_directory / (row["pair_id"] + ".png"))
            # The reference column records the colored anchor of each branch.
            writer.writerow(dict(pair_id=row["pair_id"], split="dev", clip_id=name,
                                 ref_frame=row["reference_frame"], target_frame=frame,
                                 target_gt=f"{name}/gt/{frame}.png", target_seg=f"{name}/seg/{frame}.png"))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("dev", "static", "forward", "nearest", "iris"))
    parser.add_argument("run_directory", type=Path, help="M3 runs/<run> directory after inference")
    parser.add_argument("output_directory", type=Path, help="Separate destination for this method")
    args = parser.parse_args()
    try:
        count = collect(args.run, args.run_directory, args.output_directory)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Collected {count} predictions and pairs.csv in {args.output_directory}")


if __name__ == "__main__":
    main()
