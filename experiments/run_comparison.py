"""Replay the Amy reference-selection and regional fallback experiments."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "manifests/fresh_pairs.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def history(target):
    return [f"{i:04d}" for i in range(int(target) - 4, int(target))]


def select_backup(choice, candidates):
    """Keep the most recent primary and choose the best other visual match."""
    refs = {r["ref_frame"]: float(r["cosine_similarity"])
            for r in candidates if r["pair_id"] == choice["pair_id"]}
    frames = history(choice["target_frame"])
    primary, visual = choice["temporal_ref"], choice["visual_ref"]
    if sorted(refs) != frames or primary != frames[-1] or visual not in refs:
        raise ValueError(f"{choice['pair_id']} requires the four preceding colored frames")
    # Reuse the selector's full-precision choice if it differs from the primary.
    if visual != primary:
        return visual
    return max(frames[:-1], key=lambda key: (refs[key], int(key)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basicpbc", type=Path, default=ROOT / "BasicPBC")
    parser.add_argument("--checkpoint", type=Path, help="Override BasicPBC's ckpt/basicpbc.pth")
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing amy/")
    parser.add_argument("--output", type=Path, required=True, help="New or empty run directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--selector-device", choices=("auto", "cpu", "cuda"),
                        help="Override --device for the OpenCLIP selector only")
    args = parser.parse_args()
    data, output = args.data_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use an empty output directory to avoid reusing stale selections or predictions.")

    def run(script, *flags):
        subprocess.run([sys.executable, script, *map(str, flags)], cwd=args.basicpbc, check=True)

    selection = output / "selection"
    run("select_reference_frames.py", "--pairs", PAIRS, "--data-root", data,
        "--output", selection, "--history", 4, "--device", args.selector_device or args.device)
    candidates = read_csv(selection / "candidate_scores.csv")
    choices = read_csv(selection / "selections.csv")
    primary_root = selection / "temporal"
    backup_root = output / "backup"
    for row in choices:
        backup = select_backup(row, candidates)
        row.update(fallback_primary_ref=row["temporal_ref"], fallback_backup_ref=backup)
        folder = backup_root / row["pair_id"]
        for kind in ("line", "gt"):
            (folder / kind).mkdir(parents=True)
            copyfile(data / "amy" / kind / f"{backup}.png", folder / kind / "0000.png")
        copyfile(data / "amy/line" / (row["target_frame"] + ".png"), folder / "line/0001.png")

    checkpoint = ("--checkpoint", args.checkpoint.resolve()) if args.checkpoint else ()
    run("inference_line_frames.py", "--path", primary_root, "--fallback_path", backup_root,
        "--multi_clip", "--mode", "forward", "--raft_res", 320, "--palette_seed", 42,
        "--fallback_min_score", 0.50, "--fallback_min_margin", 0.10, "--device", args.device,
        *checkpoint)

    # A single paired inference produces the primary, backup and repaired outputs.
    for row in choices:
        pid = row["pair_id"]
        same = row["visual_ref"] == row["temporal_ref"]
        sources = {
            "temporal": "0001_primary.png",
            "automatic": "0001_primary.png" if same else "0001_backup.png",
            "fallback": "0001.png",
        }
        for method, filename in sources.items():
            dest = output / "predictions" / method / f"{pid}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            copyfile(primary_root / pid / filename, dest)
    with (output / "actual_references.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(choices[0]))
        writer.writeheader()
        writer.writerows(choices)


if __name__ == "__main__":
    main()
