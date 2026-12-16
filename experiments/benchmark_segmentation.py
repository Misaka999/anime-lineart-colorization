"""Compare BasicPBC segmentation modes on adjacent PaintBucket v2 frames."""

import argparse
from collections import Counter, defaultdict
import csv
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
from filelock import FileLock, Timeout
from PIL import Image

from evaluation.evaluate_pairs import packed_channels, read_png, score_pair
from experiments.segmentation_results import FIELDS, MODES, read_rows, result_keys, summarize


def sequences(names, split="all"):
    """Use main sequence frames, with each sequence's first frame as an anchor."""
    groups = defaultdict(list)
    for name in names:
        parts = name.split("/")
        if (len(parts) == 6 and parts[1] in ("train", "test") and split in ("all", parts[1]) and parts[4] == "line"
                and name.endswith(".png") and Path(parts[5]).stem.isdecimal()):
            groups["/".join(parts[:4])].append(Path(parts[5]).stem)
    return {group: sorted(frames, key=int) for group, frames in sorted(groups.items())}


def validate_references(groups, rows):
    """Protect a resumed benchmark from a different archive or reference protocol."""
    references = {}
    for group, frames in groups.items():
        _, split, _, name = group.split("/")
        for ref, target in zip(frames, frames[1:]):
            references[split, name, target] = ref
    for row in rows:
        key = row["split"], row["character"], row["target"]
        if references.get(key) != row["reference"]:
            raise ValueError(f"Archive and existing scores disagree at {key}. Use a separate run directory.")


def palette(rgba, labels):
    # Sorting packed (segment, RGBA) reproduces the upstream modal-color
    # vote, including its lowest-RGBA tie break.
    combined = (labels.astype(np.uint64) << 32) | packed_channels(rgba)
    bins, counts = np.unique(combined, return_counts=True)
    result = np.zeros((int(labels.max()) + 1, 4), dtype=np.uint8)
    best = np.zeros(len(result), dtype=np.int64)
    for item, count in zip(bins.tolist(), counts.tolist(), strict=True):
        label = item >> 32
        if label > 0 and count > best[label]:
            result[label] = list((item & 0xffffffff).to_bytes(4, "big"))
            best[label] = count
    result[0] = [0, 0, 0, 255]
    return result


def overlap_audit(truth, labels, colors):
    """Count substantial splits and merges on annotated truth foreground."""
    foreground = np.isin(truth, [int(k) for k, v in colors.items() if int(k) > 0 and v[3] > 0])
    assigned = foreground & (labels > 0)
    joint = (truth[assigned].astype(np.uint64) << 32) | labels[assigned].astype(np.uint64)
    bins, counts = np.unique(joint, return_counts=True)
    truth_ids, areas = np.unique(truth[foreground], return_counts=True)
    truth_areas = dict(zip(truth_ids.tolist(), areas.tolist(), strict=True))
    splits = Counter()
    merges = Counter()
    for item, count in zip(bins.tolist(), counts.tolist(), strict=True):
        truth_id, inferred = item >> 32, item & 0xffffffff
        if count >= 5 and count * 10 >= truth_areas[truth_id]:
            splits[truth_id] += 1
            merges[inferred] += 1
    return sum(n > 1 for n in splits.values()), sum(n > 1 for n in merges.values())


def frame_data(archive, group, frame):
    return read_png(BytesIO(archive.read(f"{group}/gt/{frame}.png")), "RGBA")


def crop_region_ids(dataset, line_path, labels):
    line = read_png(line_path, "RGB")
    _, cropped, _ = dataset._square_img_data(line, labels)
    ids = np.unique(cropped)
    return ids[ids > 0]


def segment(line_path, scratch, mode, target, frame):
    from inference_line_frames import extract_seg_from_color, label_line_art, trappedball_fill
    from paint.utils import np_2_labelpng, read_line_2_np, read_seg_2_np

    if mode == "trappedball":
        # The upstream filler constructs its region map with a random palette.
        # Keep each frame's palette independent of evaluation order and resume.
        state = np.random.get_state()
        try:
            np.random.seed(42 + int(frame))
            trappedball_fill(str(line_path), str(scratch / "fill.png"), radius=4, contour=True)
        finally:
            np.random.set_state(state)
        extract_seg_from_color(str(scratch / "fill.png"), str(line_path), str(target))
        labels = read_seg_2_np(target)
    else:
        labels = label_line_art(read_line_2_np(line_path), 3 if mode == "closing" else None)
        Image.fromarray(np_2_labelpng(labels)).save(target)
    return labels


def run(archive, groups, output, model, limit, split="all"):
    import torch
    from torch.utils.data import default_collate
    from basicsr.data.pbc_inference_dataset import AnimeInferenceDataset
    from basicsr.models.pbc_model import ModelInference
    from basicsr.models.reference_fallback import winning_colors
    from paint.utils import read_seg_2_np

    per_frame = output / "per_frame.csv"
    previous = result_keys(read_rows(per_frame))
    model_inference = ModelInference(model, None)
    dataset = AnimeInferenceDataset()
    dataset.palette_seed = 42
    completed = 0
    summary_splits = ("train", "test", "all") if split == "all" else (split,)
    with per_frame.open("a", newline="", encoding="utf-8") as stream, TemporaryDirectory(dir=output) as tmp:
        writer = csv.DictWriter(stream, FIELDS)
        if not stream.tell():
            writer.writeheader()
        scratch = Path(tmp)
        for group, frames in groups.items():
            _, split, _, character = group.split("/")
            cached_ref = {}
            for index, (reference, target) in enumerate(zip(frames, frames[1:])):
                key = (split, character, target)
                pending = [mode for mode in MODES if key + (mode,) not in previous]
                if not pending:
                    continue
                try:
                    for name, frame in (("reference", reference), ("target", target)):
                        (scratch / f"{name}.png").write_bytes(archive.read(f"{group}/line/{frame}.png"))
                    target_truth = frame_data(archive, group, target)
                    ref_truth = frame_data(archive, group, reference)
                    truth_seg = read_png(BytesIO(archive.read(f"{group}/seg/{target}.png")), "RGB")
                    truth_ids = packed_channels(truth_seg)
                    json_dir = "json_color" if split == "train" else "seg"
                    colors = json.loads(archive.read(f"{group}/{json_dir}/{target}.json"))
                    source_error = ""
                except (KeyError, ValueError, OSError, BadZipFile) as error:
                    source_error = str(error)
                for mode in pending:
                    row = dict(zip(FIELDS[:3], key), reference=reference, mode=mode)
                    try:
                        if source_error:
                            raise ValueError(source_error)
                        slot = index % 2
                        seg_ref = scratch / f"{mode}_{1 - slot}.png"
                        seg_target = scratch / f"{mode}_{slot}.png"
                        if cached_ref.get(mode) == reference:
                            labels_ref = read_seg_2_np(seg_ref)
                        else:
                            labels_ref = segment(scratch / "reference.png", scratch, mode, seg_ref, reference)
                        labels = segment(scratch / "target.png", scratch, mode, seg_target, target)
                        cached_ref[mode] = target
                        rgba_colors = palette(ref_truth, labels_ref)
                        ref_color = scratch / "reference_color.png"
                        Image.fromarray(rgba_colors[labels_ref]).save(ref_color)
                        dataset.data_list = [dict(line=str(scratch / "target.png"), seg=str(seg_target),
                                                  line_ref=str(scratch / "reference.png"), seg_ref=str(seg_ref),
                                                  gt_ref=str(ref_color), file_name=target, file_name_ref=reference)]
                        ref_ids = crop_region_ids(dataset, scratch / "reference.png", labels_ref)
                        target_ids = crop_region_ids(dataset, scratch / "target.png", labels)
                        with torch.inference_mode():
                            votes = model_inference._reference_votes(
                                default_collate([dataset[0]]),
                                {str(i): rgba_colors[label].tolist() for i, label in enumerate(ref_ids, 1)},
                            )
                        chosen_colors = winning_colors(*votes)
                        if len(chosen_colors) != len(target_ids):
                            raise ValueError("Model output regions do not align with the target crop")
                        output_colors = np.zeros((int(labels.max()) + 1, 4), dtype=np.uint8)
                        output_colors[0] = [0, 0, 0, 255]
                        output_colors[target_ids] = chosen_colors
                        prediction = output_colors[labels]
                        score = score_pair(prediction, target_truth, truth_seg, colors, lab=True)
                        split_count, merge_count = overlap_audit(truth_ids, labels, colors)
                        row.update(status="ok", correct_pixels=score.correct_pixels, foreground_pixels=score.foreground_pixels,
                                   correct_regions=score.correct_regions, foreground_regions=score.foreground_regions,
                                   delta_e00_sum=score.lab.delta_e00_sum, delta_e00_pixels=score.lab.opaque_matches,
                                   opaque_truth_pixels=score.lab.opaque_truth, model_regions=int(labels.max()),
                                   split_truth_regions=split_count, merged_model_regions=merge_count)
                    except (ValueError, OSError, RuntimeError, IndexError, AssertionError) as error:
                        cached_ref.pop(mode, None)
                        row.update(status="failed", reason=" ".join(str(error).splitlines()))
                        print(f"{key} {mode} failed: {error}", flush=True)
                    writer.writerow(row)
                    stream.flush()
                completed += 1
                if completed == 1 or completed % 20 == 0 or (limit and completed == limit):
                    print(f"{completed} new targets finished, latest {split}/{character}/{target}", flush=True)
                    summarize(per_frame, output / "summary.csv", summary_splits)
                if limit and completed == limit:
                    return
    summarize(per_frame, output / "summary.csv", summary_splits)


def recover_interrupted_row(path):
    """Preserve valid rows and discard a partial final write under the writer lock."""
    if not path.is_file():
        return
    contents = path.read_bytes()
    if not contents or contents.endswith(b"\n"):
        return
    start = contents.rfind(b"\n") + 1
    try:
        row = next(csv.reader([contents[start:].decode("utf-8")], strict=True))
    except (csv.Error, UnicodeError):
        row = []
    if len(row) == len(FIELDS):
        with path.open("ab") as stream:
            stream.write(b"\n")
    elif start and contents.startswith(",".join(FIELDS).encode()):
        with path.open("r+b") as stream:
            stream.truncate(start)
    else:
        raise ValueError(f"Cannot recover unrecognized score table {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="PaintBucket-Character v2 ZIP")
    source.add_argument("--summarize", type=Path, metavar="CSV", help="Pool per-frame scores without inference")
    parser.add_argument("--basicpbc", type=Path, default=Path("BasicPBC"))
    parser.add_argument("--checkpoint", type=Path, help="Override BasicPBC/ckpt/basicpbc.pth")
    parser.add_argument("--output", type=Path, required=True, help="Run directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--split", choices=("all", "test", "train"), default="test")
    parser.add_argument("--limit", type=int, help="Stop after this many new targets for a smoke test")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        splits = ("train", "test", "all") if args.split == "all" else (args.split,)
        if not args.summarize.is_file() or args.summarize.resolve() == output / "summary.csv":
            parser.error("--summarize needs a readable per-frame table distinct from the output")
        try:
            summarize(args.summarize, output / "summary.csv", splits, require_common=True)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Summary written to {output / 'summary.csv'}")
        return
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    archive_path = args.archive.resolve()
    basicpbc = args.basicpbc.resolve()
    checkpoint = (args.checkpoint or basicpbc / "ckpt/basicpbc.pth").resolve()
    for path in (archive_path, basicpbc / "inference_line_frames.py", checkpoint):
        if not path.is_file():
            parser.error(f"Required file missing: {path}")
    try:
        with FileLock(output / "benchmark.lock", timeout=0), ZipFile(archive_path) as archive:
            groups = sequences(archive.namelist(), args.split)
            if not any(len(frames) > 1 for frames in groups.values()):
                parser.error("No matching PaintBucket v2 frame pairs were found")
            recover_interrupted_row(output / "per_frame.csv")
            existing = [r for r in read_rows(output / "per_frame.csv") if args.split in ("all", r["split"])]
            validate_references(groups, existing)
            sys.path.insert(0, str(basicpbc))
            os.chdir(basicpbc)  # BasicPBC loads the RAFT checkpoint relative to its root.
            import torch
            from basicsr.archs.basicpbc_arch import BasicPBC
            from inference_line_frames import load_params

            if args.device == "cuda" and not torch.cuda.is_available():
                parser.error("CUDA unavailable. Select --device cpu or install GPU-enabled PyTorch.")
            model = BasicPBC(ch_in=6, descriptor_dim=128, keypoint_encoder=[32, 64, 128], GNN_layer_num=9,
                             use_clip=True, encoder_resolution=(640, 640), raft_resolution=(320, 320),
                             clip_resolution=(320, 320))
            model.load_state_dict(load_params(checkpoint))
            model = model.to(args.device).eval()
            print(f"{sum(map(len, groups.values())):,} frames in {len(groups)} sequences, on {args.device}", flush=True)
            run(archive, groups, output, model, args.limit, args.split)
            rows = [r for r in read_rows(output / "per_frame.csv") if args.split in ("all", r["split"])]
            failed = sum(row["status"] == "failed" for row in rows)
            if failed:
                print(f"{failed} failed mode-frame rows. See {output / 'per_frame.csv'}", file=sys.stderr)
                return 1
    except Timeout:
        parser.error(f"Another benchmark is writing to {output}")


if __name__ == "__main__":
    raise SystemExit(main())
