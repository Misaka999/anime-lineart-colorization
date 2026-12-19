"""Compare forward propagation with and without alpha fallback from predicted frames"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from basicsr.data.pbc_inference_dataset import AnimeInferenceDataset
from basicsr.models.reference_fallback import aggregate_color_votes, fill_unmatched_regions, winning_colors
from basicsr.archs.basicpbc_arch import BasicPBC
from basicsr.models.pbc_model import ModelInference
from inference_line_frames import load_params
from paint.utils import colorize_label_image, read_seg_2_np


CODE = Path(__file__).resolve().parent
import run_benchmark as bench
from evaluate_pairs import packed_channels, read_png, score_pair

BENCHMARK = bench.ROOT


OUTPUT = BENCHMARK / "propagation_alpha_fallback"
METHODS = ("forward", "forward_alpha_fallback")
METRICS = (*bench.COUNTS, "unfilled_pixels")


def match_regions(model, dataset, target, reference, keyframe):
    line, labels = target
    ref_line, ref_labels = reference
    dataset.data_list = [dict(file_name=str(line.with_suffix("")), line=str(line), seg=str(labels),
                              file_name_ref=str(ref_line.with_suffix("")), line_ref=str(ref_line),
                              seg_ref=str(ref_labels), gt_ref=str(keyframe) if keyframe else None)]
    sample = model.dis_data_to_cuda(default_collate([dataset[0]]))
    return model.model(sample)["match_scores"].cpu().numpy()


def evaluate(prediction, target, labels, colors):
    image = read_png(prediction, "RGBA")
    scores = score_pair(image, target, labels, colors)
    foreground_ids = [int(label) for label, color in colors.items() if int(label) > 0 and color[3] > 0]
    missed = np.count_nonzero(np.isin(packed_channels(labels), foreground_ids) & (image[..., 3] == 0))
    return dict(**{key: getattr(scores, key) for key in bench.COUNTS}, unfilled_pixels=int(missed))


@torch.inference_mode()
def run_character(model, character, end):
    folder = OUTPUT / character
    folder.mkdir(exist_ok=True)
    frames = bench.DATA / character
    cache = BENCHMARK / "cache" / character / "frames"
    inputs = [(frames / "line" / f"{i:04}.png", cache / f"{i:04}" / "seg.png") for i in range(end + 1)]
    keyframe = cache / "0000" / "gt.png"
    seed = json.loads((cache / "0000" / "seg.json").read_text(encoding="utf-8"))
    previous = {method: seed for method in METHODS}
    backup = None
    rows = []
    dataset = AnimeInferenceDataset()
    dataset.palette_seed = 42
    recover = True
    for frame in range(1, end + 1):
        name = f"{frame:04}"
        result = folder / f"{name}.json"
        paths = {method: folder / method / f"{name}.png" for method in METHODS}
        if recover and result.is_file() and all(path.is_file() for path in paths.values()):
            record = json.loads(result.read_text(encoding="utf-8"))
        else:
            recover = False
            primary_scores = match_regions(model, dataset, inputs[frame], inputs[frame - 1],
                                           keyframe if frame == 1 else None)
            baseline = winning_colors(*aggregate_color_votes(primary_scores, previous["forward"]))
            repaired = baseline
            fills = []
            if frame >= 2:
                if previous[METHODS[1]] != previous["forward"]:
                    repaired = winning_colors(*aggregate_color_votes(primary_scores, previous[METHODS[1]]))
                labels = read_seg_2_np(str(inputs[frame][1]))
                border = set(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
                eligible = any(index + 1 not in border for index in np.flatnonzero(repaired[:, 3] == 0))
                if eligible and any(color[3] == 255 for color in backup.values()):
                    backup_scores = match_regions(model, dataset, inputs[frame], inputs[frame - 2],
                                                  keyframe if frame == 2 else None)
                    repaired, fills = fill_unmatched_regions(repaired, *aggregate_color_votes(backup_scores, backup),
                                                              labels, 0.50, 0.10)

            # The target ground truth is opened only after both predictions have been made
            truth = read_png(frames / "gt" / f"{name}.png", "RGBA")
            official_seg = frames / "seg" / f"{name}.png"
            labels = read_png(official_seg, "RGB")
            colors = json.loads(official_seg.with_suffix(".json").read_text(encoding="utf-8"))
            record = {"rows": [], "palettes": {}, "fills": fills}
            for method, prediction in zip(METHODS, (baseline, repaired), strict=True):
                image = paths[method]
                image.parent.mkdir(exist_ok=True)
                palette = model._color_dict(prediction)
                palette_path = image.with_suffix(".json")
                bench.write_json(palette_path, palette)
                pending_image = image.with_suffix(".tmp.png")
                colorize_label_image(str(inputs[frame][1]), str(palette_path), str(pending_image))
                pending_image.replace(image)
                record["palettes"][method] = palette
                record["rows"].append(dict(character=character, frame=frame, method=method,
                                           prediction=image.relative_to(OUTPUT).as_posix(),
                                           filled_regions=len(fills) if method == METHODS[1] else 0,
                                           **evaluate(image, truth, labels, colors)))
            bench.write_json(result, record)
            print(f"{character} {frame:04}/{end:04} done ({len(fills)} fallback fills)", flush=True)
        backup = previous[METHODS[1]]
        previous = record["palettes"]
        rows.extend(record["rows"])
    bench.write_csv(folder / f"scores_{end:03}.csv", rows)
    return rows


def summarize(rows, output, extra_counts=()):
    counts = ("filled_regions", *METRICS, *extra_counts)
    totals = defaultdict(lambda: dict(frames=0, **dict.fromkeys(counts, 0)))
    for row in rows:
        for character in (row["character"], "ALL"):
            total = totals[character, row["method"]]
            total["frames"] += 1
            for field in counts:
                total[field] += row[field]
    bench.write_csv(output, [
        dict(character=character, method=method, **total,
             pixel_accuracy=total["correct_pixels"] / total["foreground_pixels"],
             region_accuracy=total["correct_regions"] / total["foreground_regions"],
             unfilled_rate=total["unfilled_pixels"] / total["foreground_pixels"])
        for (character, method), total in sorted(totals.items())
    ])


def load_inference_model():
    model = BasicPBC(ch_in=6, descriptor_dim=128, keypoint_encoder=[32, 64, 128], GNN_layer_num=9,
                     use_clip=True, encoder_resolution=(640, 640), raft_resolution=(320, 320),
                     clip_resolution=(320, 320)).cuda()
    model.load_state_dict(load_params(str(CODE / "ckpt/basicpbc.pth")))
    return ModelInference(model, None)


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=299, help="Target frames per character, starting at 0001")
    args = parser.parse_args()
    if not 1 <= args.frames <= 299:
        parser.error("--frames must be between 1 and 299")
    os.chdir(CODE)
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "runner.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.exit(1, "Another propagation experiment is using this output directory\n")
        inference = load_inference_model()
        characters = sorted(path.name for path in bench.DATA.iterdir() if path.is_dir())
        rows = []
        status_path = OUTPUT / f"progress_{args.frames:03}.json"
        for index, character in enumerate(characters):
            bench.write_json(status_path, dict(status="running", character=character,
                                               complete_characters=index, total_characters=len(characters)))
            rows.extend(run_character(inference, character, args.frames))
            summarize(rows, OUTPUT / f"summary_{args.frames:03}_partial.csv")
        summarize(rows, OUTPUT / f"summary_{args.frames:03}.csv")
        bench.write_json(status_path, dict(status="complete", complete_characters=len(characters),
                                           total_characters=len(characters)))


if __name__ == "__main__":
    main()
