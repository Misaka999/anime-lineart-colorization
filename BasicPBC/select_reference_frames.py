"""Select historical references from line art and prepare BasicPBC input pairs."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from shutil import copyfile
from tempfile import TemporaryDirectory


MODEL = "convnext_large_d_320"
PRETRAINED = "laion2b_s29b_b131k_ft_soup"
REQUIRED_COLUMNS = {
    "pair_id", "ref_frame", "ref_color", "ref_line", "target_frame", "target_line",
}


@dataclass(frozen=True)
class Candidate:
    line: Path
    color: Path


def manifest_path(value):
    path = Path(value)
    windows_path = PureWindowsPath(value)
    if not value or path.is_absolute() or windows_path.anchor or ".." in windows_path.parts:
        raise ValueError(f"Expected a path relative to the dataset root: {value!r}")
    return path


def read_pairs(manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Pair manifest is missing columns: {', '.join(sorted(missing))}")
        pairs = list(reader)

    seen = set()
    for pair in pairs:
        pair_id = pair["pair_id"]
        if not pair_id or not all(char.isascii() and (char.isalnum() or char in "_-") for char in pair_id):
            raise ValueError(f"Invalid pair_id: {pair_id!r}")
        if pair_id.casefold() in seen:
            raise ValueError(f"Duplicate pair_id: {pair_id}")
        seen.add(pair_id.casefold())
    if not pairs:
        raise ValueError("The pair manifest is empty.")
    return pairs


def find_candidates(pair, data_root, history):
    target = manifest_path(pair["target_line"])
    reference_line = manifest_path(pair["ref_line"])
    reference_color = manifest_path(pair["ref_color"])
    target_id = int(pair["target_frame"])
    reference_id = int(pair["ref_frame"])
    if (
        target.parent != reference_line.parent
        or int(target.stem) != target_id
        or int(reference_line.stem) != reference_id
        or int(reference_color.stem) != reference_id
    ):
        raise ValueError(f"{pair['pair_id']}: manifest paths and frame IDs must agree.")
    if not (data_root / target).is_file():
        raise FileNotFoundError(data_root / target)

    candidates = []
    for frame in range(target_id - 1, max(-1, target_id - history - 1), -1):
        line = reference_line.with_name(f"{frame:0{len(reference_line.stem)}d}{reference_line.suffix}")
        color = reference_color.with_name(f"{frame:0{len(reference_color.stem)}d}{reference_color.suffix}")
        if (data_root / line).is_file() and (data_root / color).is_file():
            candidates.append(Candidate(line, color))
    if not candidates:
        raise ValueError(f"{pair['pair_id']}: no complete references in the previous {history} frames.")
    return target, candidates


def prepare_line_art(path):
    from PIL import Image, ImageChops

    with Image.open(path) as source:
        rgba = source.convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    background = Image.new("RGB", rgb.size, "white")
    difference = ImageChops.difference(rgb, background).convert("L")
    bounds = difference.point(lambda value: 255 if value > 10 else 0).getbbox()
    if bounds is None:
        raise ValueError(f"No visible line art in {path}")
    crop = rgb.crop(bounds)
    side = max(crop.size)
    side += 2 * max(1, round(side * 0.05))
    square = Image.new("RGB", (side, side), "white")
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return square


def embed_line_art(paths, device_name, batch_size):
    import torch
    from torch.nn.functional import normalize
    import open_clip

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    encoder = model.visual.to(device).eval()
    del model

    paths = list(dict.fromkeys(paths))
    features = {}
    with torch.inference_mode():
        for offset in range(0, len(paths), batch_size):
            batch = paths[offset:offset + batch_size]
            images = torch.stack([preprocess(prepare_line_art(path)) for path in batch]).to(device)
            vectors = normalize(encoder(images).float(), dim=-1).cpu()
            if not torch.isfinite(vectors).all():
                raise ValueError(f"Nonfinite visual features for batch starting at {batch[0]}")
            features.update(zip(batch, vectors, strict=True))
    return features


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_pair(destination, data_root, target, reference):
    (destination / "gt").mkdir(parents=True)
    (destination / "line").mkdir()
    copyfile(data_root / reference.color, destination / "gt/0000.png")
    copyfile(data_root / reference.line, destination / "line/0000.png")
    copyfile(data_root / target, destination / "line/0001.png")


def select_references(pairs, data_root, output, history, device, batch_size):
    inputs = [(pair, *find_candidates(pair, data_root, history)) for pair in pairs]
    paths = [
        data_root / path
        for _, target, candidates in inputs
        for path in (target, *(candidate.line for candidate in candidates))
    ]
    features = embed_line_art(paths, device, batch_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "selection"
        staging.mkdir()
        selections, comparisons = [], []
        manifests = {"temporal": [], "visual": []}
        for pair, target, candidates in inputs:
            pair_id = pair["pair_id"]
            target_vector = features[data_root / target]
            scores = [float(target_vector.dot(features[data_root / ref.line])) for ref in candidates]
            temporal = candidates[0]
            # Candidates are ordered from newest to oldest, so exact ties favor recency.
            best = max(range(len(scores)), key=scores.__getitem__)
            visual = candidates[best]
            for ref, score in zip(candidates, scores, strict=True):
                comparisons.append(dict(pair_id=pair_id, target_frame=pair["target_frame"],
                                        ref_frame=ref.line.stem, cosine_similarity=f"{score:.8f}",
                                        temporal_selected=ref == temporal, visual_selected=ref == visual))
            selections.append(dict(pair_id=pair_id, target_frame=pair["target_frame"],
                                   candidate_count=len(candidates), temporal_ref=temporal.line.stem,
                                   visual_ref=visual.line.stem, temporal_similarity=f"{scores[0]:.8f}",
                                   visual_similarity=f"{scores[best]:.8f}"))
            for strategy, ref in (("temporal", temporal), ("visual", visual)):
                prepare_pair(staging / strategy / pair_id, data_root, target, ref)
                manifests[strategy].append(dict(pair, ref_frame=ref.line.stem,
                                                ref_line=ref.line.as_posix(), ref_color=ref.color.as_posix()))

        for strategy, rows in manifests.items():
            write_csv(staging / f"{strategy}_pairs.csv", rows)
        write_csv(staging / "selections.csv", selections)
        write_csv(staging / "candidate_scores.csv", comparisons)
        staging.rename(output)
    changed = sum(row["temporal_ref"] != row["visual_ref"] for row in selections)
    print(f"Prepared {len(selections)} targets. Visual selection differs from temporal on {changed}.")
    print(f"Results: {output}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run BasicPBC forward inference with --multi_clip on each prepared strategy directory.",
    )
    parser.add_argument("--pairs", type=Path, required=True, help="M3-style target pair CSV")
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing the character directories")
    parser.add_argument("--output", type=Path, required=True, help="New directory for pairs and selection CSVs")
    parser.add_argument("--history", type=int, default=4, help="Number of preceding frame IDs to search (default: 4)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4, help="Visual embedding batch size (default: 4)")
    args = parser.parse_args()
    if args.history < 1 or args.batch_size < 1:
        parser.error("--history and --batch-size must be positive.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        select_references(read_pairs(args.pairs), args.data_root, args.output,
                          args.history, args.device, args.batch_size)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
