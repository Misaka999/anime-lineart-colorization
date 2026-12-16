"""Read and pool the shared target set without importing BasicPBC."""

import csv

MODES = ("default", "trappedball", "closing")
FIELDS = (
    "split", "character", "target", "reference", "mode", "status", "reason",
    "correct_pixels", "foreground_pixels", "correct_regions", "foreground_regions",
    "delta_e00_sum", "delta_e00_pixels", "opaque_truth_pixels",
    "model_regions", "split_truth_regions", "merged_model_regions",
)


def read_rows(path):
    """Reject duplicates and partial rows instead of silently biasing a comparison."""
    if not path.exists() or not path.stat().st_size:
        return []
    rows = []
    seen = set()
    references = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Unexpected per-frame header in {path}")
        for row in reader:
            if (None in row or None in row.values() or row["status"] not in ("ok", "failed")
                    or row["mode"] not in MODES or row["split"] not in ("train", "test")):
                raise ValueError(f"Incomplete or invalid record in {path} at line {reader.line_num}")
            key = (row["split"], row["character"], row["target"])
            if references.setdefault(key, row["reference"]) != row["reference"]:
                raise ValueError(f"Mismatched reference for {key}")
            if (*key, row["mode"]) in seen:
                raise ValueError(f"Duplicate record for {key}, {row['mode']}")
            seen.add((*key, row["mode"]))
            rows.append(row)
    return rows


def result_keys(rows):
    return {(r["split"], r["character"], r["target"], r["mode"]) for r in rows}


def summarize(csv_path, output, splits=("train", "test", "all"), *, require_common=False):
    rows = read_rows(csv_path)
    if not rows:
        raise ValueError(f"No per-frame scores in {csv_path}")
    successes = {(r["split"], r["character"], r["target"], r["mode"]): r
                 for r in rows if r["status"] == "ok"}
    attempted = {(r["split"], r["character"], r["target"]) for r in rows}
    common = {k for k in attempted if all(k + (m,) in successes for m in MODES)}
    if require_common:
        for split in splits:
            if not any(split == "all" or key[0] == split for key in common):
                raise ValueError(f"No successful three-way comparison for {split}. Inspect {csv_path}.")
    counts = ("foreground_pixels", "foreground_regions", "opaque_truth_pixels")
    for key in common:
        areas = {tuple(successes[key + (m,)][field] for field in counts) for m in MODES}
        if len(areas) != 1:
            raise ValueError(f"Different foreground denominators for {key}")
    table = []
    for split in splits:
        ids = sorted(k for k in common if split == "all" or k[0] == split)
        for mode in MODES:
            hits = [successes[k + (mode,)] for k in ids]
            totals = {key: sum(int(h[key]) for h in hits) for key in
                      ("correct_pixels", "foreground_pixels", "correct_regions", "foreground_regions",
                       "delta_e00_pixels", "opaque_truth_pixels", "split_truth_regions", "merged_model_regions")}
            pixel, region = totals["foreground_pixels"], totals["foreground_regions"]
            opaque, shared = totals["opaque_truth_pixels"], totals["delta_e00_pixels"]
            table.append(dict(split=split, mode=mode, common_targets=len(ids),
                              successful_targets=sum(k[3] == mode and (split == "all" or k[0] == split) for k in successes),
                              total_targets_attempted=sum(split == "all" or k[0] == split for k in attempted),
                              **totals,
                              pixel_accuracy=totals["correct_pixels"] / pixel if pixel else "",
                              region_accuracy=totals["correct_regions"] / region if region else "",
                              mean_delta_e00=sum(float(r["delta_e00_sum"]) for r in hits) / shared if shared else "",
                              unfilled_rate=(opaque - shared) / opaque if opaque else ""))
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    temp.replace(output)
