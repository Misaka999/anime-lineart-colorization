# Automatic reference-frame selection

For each target line drawing, the selector looks for up to four preceding frames in the same line-art directory. A candidate must have both line art and an existing color image. It crops each line drawing to its visible content, pads it to a square, and extracts a normalized feature vector with the pretrained OpenCLIP image encoder already used by BasicPBC. The visual strategy chooses the highest cosine similarity, with ties resolved by temporal proximity. The temporal baseline chooses the most recent eligible frame from the same candidates. Neither strategy reads the target color image.

### Prepare and colorize the pairs

Run in the BasicPBC repository with the `basicPBC` environment active. These PowerShell paths refer to the local M3 handoff and the official PaintBucket-Character v2 test data.

```powershell
$data = '../../PaintBucket_Char_v2/PaintBucket_Char_v2/test/PaintBucket_Char_v2'
$handoff = '../M3_BasicPBC_Dev_Handoff'
$run = '../reference_selection_run'
python select_reference_frames.py --pairs "$handoff/dev_pairs.csv" --data-root $data --output $run --history 4
if ($LASTEXITCODE -ne 0) { throw 'Reference selection failed.' }

foreach ($strategy in 'temporal', 'visual') {
    $clips = "$run/$strategy"
    python inference_line_frames.py --path $clips --multi_clip --mode forward --raft_res 320 --palette_seed 42
    if ($LASTEXITCODE -ne 0) { throw "Inference failed for $strategy." }
    $predictions = "$run/predictions/$strategy"
    New-Item -ItemType Directory -Path $predictions | Out-Null
    Get-ChildItem -LiteralPath $clips -Directory | ForEach-Object {
        Copy-Item -LiteralPath "$($_.FullName)/0001.png" -Destination "$predictions/$($_.Name).png" -ErrorAction Stop
    }
    python "$handoff/evaluate_pairs.py" --pairs "$run/${strategy}_pairs.csv" --data-root $data --predictions $predictions --output "$run/${strategy}_scores.csv"
    if ($LASTEXITCODE -ne 0) { throw "Scoring failed for $strategy." }
}
```

`--palette_seed 42` fixes the random palette mapping for each inference input. On the Windows lab environment, set `$env:MKL_THREADING_LAYER = 'SEQUENTIAL'` if the Conda and PyTorch OpenMP libraries conflict. An already cached OpenCLIP checkpoint can be used with `$env:HF_HUB_OFFLINE = '1'`.

`selections.csv` lists the two references chosen for every target, and `candidate_scores.csv` records each candidate's cosine similarity. Both pair manifests retain the original frame IDs and evaluation paths. In each prepared inference directory, `0000.png` is the reference, and `line/0001.png` is the target.

### Fill unmatched regions from a backup reference

Prepare the primary and backup inputs in the same two-frame layout. Each root must contain the same target line art, with its own colored reference at `gt/0000.png`. A batch run with `--multi_clip` pairs subdirectories by name.

```powershell
python inference_line_frames.py --path ../example/primary --fallback_path ../example/backup --mode forward --raft_res 320 --palette_seed 42
```

The primary match supplies the default color for every region. For an interior region assigned zero alpha by the primary match, the backup can fill it if an opaque color has at least 0.50 of the vote and leads the next competing vote by at least 0.10. The competitor can be another opaque color or the combined vote for all nonopaque colors. Regions touching the image border remain unchanged. You can set the two thresholds with `--fallback_min_score` and `--fallback_min_margin`.

The primary output directory contains `0001_primary.png`, `0001_backup.png`, and the fused result `0001.png`. The audit in `0001_fallback.json` lists the filled region IDs, sizes, colors, and votes. Existing preprocessed pairs can be used with `--skip_seg` when both copies have identical target segmentation.
