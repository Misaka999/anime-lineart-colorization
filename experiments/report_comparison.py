"""Score the six Amy targets and render two representative comparisons."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluation.evaluate_pairs import Scores, read_png, score_pair
from experiments.run_comparison import PAIRS, history, read_csv, select_backup


METHODS = ("temporal", "automatic", "fallback")


def evaluate_run(dataset, run):
    pairs = read_csv(PAIRS)
    choices = read_csv(run / "actual_references.csv")
    selected = {row["pair_id"]: row for row in choices}
    if len(selected) != len(choices) or set(selected) != {p["pair_id"] for p in pairs}:
        raise ValueError("Run targets do not match the Amy manifest")
    candidates = read_csv(run / "selection/candidate_scores.csv")
    reports = []
    for pair in pairs:
        pid = pair["pair_id"]
        pick = selected[pid]
        if (pick["target_frame"] != pair["target_frame"]
                or pick["fallback_primary_ref"] != pair["ref_frame"]
                or pick["fallback_backup_ref"] != select_backup(pick, candidates)):
            raise ValueError(f"{pid} has inconsistent references")
        seg_path = dataset / pair["target_seg"]
        seg = read_png(seg_path, "RGB")
        gt = read_png(dataset / pair["target_gt"], "RGBA")
        colors = json.loads(seg_path.with_suffix(".json").read_text(encoding="utf-8"))
        predictions = {m: read_png(run / "predictions" / m / f"{pid}.png", "RGBA") for m in METHODS}
        if (pick["temporal_ref"] == pick["visual_ref"]
                and not np.array_equal(predictions["temporal"], predictions["automatic"])):
            raise ValueError(f"{pid} has different predictions for the same reference")
        scores = {m: score_pair(img, gt, seg, colors) for m, img in predictions.items()}
        audit = run / "selection/temporal" / pid / "0001_fallback.json"
        fills = len(json.loads(audit.read_text(encoding="utf-8"))["filled_regions"])
        reports.append(dict(pick=pick, gt=gt, predictions=predictions, scores=scores,
                            fills=fills, line=read_png(dataset / pair["target_line"], "RGBA")))
    return reports


def percentages(score):
    return (100 * score.correct_pixels / score.foreground_pixels,
            100 * score.correct_regions / score.foreground_regions)


def pooled(scores):
    return Scores(sum(s.correct_pixels for s in scores), sum(s.foreground_pixels for s in scores),
                  sum(s.correct_regions for s in scores), sum(s.foreground_regions for s in scores))


def row_for(group, left, right, target="TOTAL", primary="", alternative="", backup="", filled=""):
    pixel_a, region_a = percentages(left)
    pixel_b, region_b = percentages(right)
    return dict(
        clip="amy_0104–0113", target_frame=target, comparison=group,
        candidate_frames=" ".join(history(target)) if target.isdigit() else "",
        reference_a=primary, reference_b=alternative, fallback_backup=backup,
        pixel_correct_a=left.correct_pixels, pixel_correct_b=right.correct_pixels,
        foreground_pixels=left.foreground_pixels, pixel_a_pct=f"{pixel_a:.4f}",
        pixel_b_pct=f"{pixel_b:.4f}", pixel_delta_pp=f"{pixel_b - pixel_a:+.4f}",
        region_correct_a=left.correct_regions, region_correct_b=right.correct_regions,
        foreground_regions=left.foreground_regions, region_a_pct=f"{region_a:.4f}",
        region_b_pct=f"{region_b:.4f}", region_delta_pp=f"{region_b - region_a:+.4f}",
        filled_model_regions=filled,
    )


def summarize(reports):
    baseline = [r["scores"]["temporal"] for r in reports]
    rows = []
    for method, group in (("automatic", "nearest_history_vs_automatic"), ("fallback", "fallback_off_vs_on")):
        fallback = method == "fallback"
        compared = [r["scores"][method] for r in reports]
        for r, left, right in zip(reports, baseline, compared, strict=True):
            pick = r["pick"]
            rows.append(row_for(group, left, right, pick["target_frame"], pick["temporal_ref"],
                                pick["temporal_ref" if fallback else "visual_ref"],
                                pick["fallback_backup_ref"] if fallback else "", r["fills"] if fallback else ""))
        rows.append(row_for(group, pooled(baseline), pooled(compared),
                            filled=sum(r["fills"] for r in reports) if fallback else ""))
    return rows


def representative_cases(reports):
    def change(r, method):
        return abs(percentages(r["scores"][method])[1] - percentages(r["scores"]["temporal"])[1])

    first = max(reports, key=lambda r: (r["pick"]["temporal_ref"] != r["pick"]["visual_ref"],
                                       change(r, "automatic")))
    second = max((r for r in reports if r is not first),
                 key=lambda r: (r["fills"] > 0, change(r, "fallback"), r["fills"],
                                -percentages(r["scores"]["fallback"])[1]))
    return first, second


def face_box(gt):
    # Locate Amy's face using the teal hair for display only, after scoring.
    r, g, b, alpha = np.moveaxis(gt.astype(np.int16), -1, 0)
    y, x = np.where((g > r + 34) & (b > r + 34) & (alpha > 0))
    if not x.size:
        return (0, 0, gt.shape[1], gt.shape[0])
    center = int(np.median(x))
    top = max(0, int(y.min()) - 10)
    extent = max(125, int(x.max() - x.min()) + 15)
    return (max(0, center - extent // 2), top,
            min(gt.shape[1], center + extent // 2), min(gt.shape[0], top + extent))


def font(size, bold=False):
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold
                 else ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_comparison(reports, path):
    regular, heading, title = font(16), font(20, True), font(31, True)
    sheet = Image.new("RGB", (1350, 1090), "#eef2f7")
    draw = ImageDraw.Draw(sheet)
    ink, muted = "#142843", "#425672"
    draw.text((15, 11), "BasicPBC | Amy controlled reference comparison", font=title, fill=ink)
    draw.text((15, 56), "Clip 0104–0113   |   Six targets   |   Four historical candidates per target",
              font=regular, fill=muted)
    names = ("Target line art", "Ground truth", "Most recent", "Automatic reference", "Regional fallback")
    for i, label in enumerate(names):
        draw.text((15 + 267 * i, 92), label, font=heading, fill=ink)

    for i, report in enumerate(representative_cases(reports)):
        y = 128 + 470 * i
        pick = report["pick"]
        draw.text((15, y), f"Target {pick['target_frame']}   |   nearest {pick['temporal_ref']}   "
                  f"auto {pick['visual_ref']}   fallback backup {pick['fallback_backup_ref']}   "
                  f"filled {report['fills']} model regions", font=heading, fill=ink)
        box = face_box(report["gt"])
        panels = (report["line"], report["gt"], *(report["predictions"][m] for m in METHODS))
        for col, source in enumerate(panels):
            x = 15 + 267 * col
            img = Image.fromarray(source)
            white = Image.new("RGBA", img.size, "white")
            white.alpha_composite(img)
            zoom = white.crop(box)
            white.thumbnail((251, 251), Image.Resampling.LANCZOS)
            sheet.paste(white, (x, y + 36))
            if col >= 2:
                pixel, region = percentages(report["scores"][METHODS[col - 2]])
                draw.text((x, y + 290), f"Pixel {pixel:.2f}%  |  Region {region:.2f}%", font=regular, fill=muted)
            scale = min(250 / zoom.width, 146 / zoom.height)
            zoom = zoom.resize((round(zoom.width * scale), round(zoom.height * scale)), Image.Resampling.LANCZOS)
            draw.rectangle((x, y + 314, x + 250, y + 460), fill="white")
            sheet.paste(zoom, (x + (251 - zoom.width) // 2, y + 314))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Output of experiments.run_comparison")
    parser.add_argument("--output", type=Path, required=True, help="Destination for CSV and PNG")
    args = parser.parse_args()
    reports = evaluate_run(args.data_root, args.run)
    rows = summarize(reports)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "Amy_Controlled_Comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render_comparison(reports, args.output / "Amy_Controlled_Comparison.png")
    print(f"Scored {len(reports)} Amy targets. Report saved to {args.output}")


if __name__ == "__main__":
    main()
