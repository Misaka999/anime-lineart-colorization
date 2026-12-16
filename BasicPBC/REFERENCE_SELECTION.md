# Automatic reference-frame selection

For each target line drawing, the selector looks for up to four preceding frames in the same line-art directory. A candidate must have both line art and an existing color image. It crops each line drawing to its visible content, pads it to a square, and extracts a normalized feature vector with the pretrained OpenCLIP image encoder already used by BasicPBC. The visual strategy chooses the highest cosine similarity, with ties resolved by temporal proximity. The temporal baseline chooses the most recent eligible frame from the same candidates. Neither strategy reads the target color image.

### Prepare the reference pairs

Run in the BasicPBC repository with the `basicPBC` environment active. These PowerShell paths refer to the local M3 handoff and the official PaintBucket-Character v2 test data.

```powershell
$data = '../../PaintBucket_Char_v2/PaintBucket_Char_v2/test/PaintBucket_Char_v2'
$handoff = '../M3_BasicPBC_Dev_Handoff'
$run = '../reference_selection_run'
$strategies = 'temporal', 'visual'
python select_reference_frames.py --pairs "$handoff/dev_pairs.csv" --data-root $data --output $run --history 4
if ($LASTEXITCODE -ne 0) { throw 'Reference selection failed.' }
```

### Compare DINOv2 global and local features

Use this block to prepare all four strategies with the same candidate window. Install the optional dependency once. The first DINOv2 run needs access to Hugging Face to cache `facebook/dinov2-small`. Leave `HF_HUB_OFFLINE` unset until the checkpoint is cached. Choose a fresh output directory for each run.

```powershell
python -m pip install "transformers>=4.46,<5"
$data = '../../PaintBucket_Char_v2/PaintBucket_Char_v2/test/PaintBucket_Char_v2'
$handoff = '../M3_BasicPBC_Dev_Handoff'
$run = '../reference_selection_run/dinov2_m3'
$strategies = 'temporal', 'visual', 'dinov2_global', 'dinov2_local'
python select_reference_frames.py --pairs "$handoff/dev_pairs.csv" --data-root $data --output $run --history 4 --dinov2
if ($LASTEXITCODE -ne 0) { throw 'Reference selection failed.' }
```

Both DINOv2 strategies reuse one forward pass per distinct line drawing. They use the same crop and square padding, resized to 224 by 224 without a center crop. `dinov2_global` ranks by cosine similarity between CLS tokens. `dinov2_local` keeps patches containing at least one pixel below 245 in grayscale. It finds each patch's best cosine match in the other drawing, averages those scores in each direction and takes their mean. Both methods break ties by recency. Selection uses line art only.

On Windows, `python run_dinov2_comparison.py` runs selection, inference and scoring together. Repeat the same command to resume. It reuses the saved selection and complete PNGs from earlier attempts, and shares predictions across strategies that chose the same reference. The final table is `../reference_selection_run/dinov2_m3/summary.csv`. Model files are cached under `../reference_selection_run/model_cache`.

For the full official test set, run `python run_dinov2_full_test.py` in the same environment after completing the PaintBucket v2 benchmark. All four strategies score the same 2,990 targets with at least one prior frame. They use the same history window and one-step forward inference. The full-test runner reuses the archived temporal and OpenCLIP scores and predictions for matching target/reference pairs. New pairs use the benchmark's frozen BasicPBC snapshot, RAFT 320, palette seed 42, and existing segmentation cache.

The full-test output is in `../../PaintBucket_v2_Full_Test/dinov2_full_test/`. Each character's `selections.csv` and each complete prediction PNG serve as checkpoints. Repeat the command to resume. Each character's `scores.csv` links to predictions relative to the original benchmark root. The runner writes `summary_partial.csv` as characters finish and `summary_final.csv` when the run is complete.

### Colorize and score the pairs

After either preparation block, run the same inference and evaluation loop. The visual strategy is the OpenCLIP baseline.

```powershell
foreach ($strategy in $strategies) {
    $clips = "$run/$strategy"
    python inference_line_frames.py --path $clips --multi_clip --mode forward --raft_res 320 --palette_seed 42
    if ($LASTEXITCODE -ne 0) { throw "Inference failed for $strategy." }
    $predictions = "$run/predictions/$strategy"
    New-Item -ItemType Directory -Path $predictions -Force | Out-Null
    Get-ChildItem -LiteralPath $clips -Directory | ForEach-Object {
        Copy-Item -LiteralPath "$($_.FullName)/0001.png" -Destination "$predictions/$($_.Name).png" -ErrorAction Stop
    }
    python "$handoff/evaluate_pairs.py" --pairs "$run/${strategy}_pairs.csv" --data-root $data --predictions $predictions --output "$run/${strategy}_scores.csv"
    if ($LASTEXITCODE -ne 0) { throw "Scoring failed for $strategy." }
}
```

`--palette_seed 42` fixes the random palette mapping for each inference input. On the Windows lab environment, set `$env:MKL_THREADING_LAYER = 'SEQUENTIAL'` if the Conda and PyTorch OpenMP libraries conflict. An already cached OpenCLIP checkpoint can be used with `$env:HF_HUB_OFFLINE = '1'`.

`selections.csv` lists the selected reference for every strategy and target. `candidate_scores.csv` records each candidate's scores and selection flags. The pair manifests retain the original frame IDs and evaluation paths. In each prepared inference directory, the reference is `gt/0000.png` with `line/0000.png`, and the target is `line/0001.png`. Scored predictions are in `predictions/<strategy>/` under the run directory.

### Fill unmatched regions from a backup reference

Prepare the primary and backup inputs in the same two-frame layout. Each root must contain the same target line art, with its own colored reference at `gt/0000.png`. A batch run with `--multi_clip` pairs subdirectories by name.

```powershell
python inference_line_frames.py --path ../example/primary --fallback_path ../example/backup --mode forward --raft_res 320 --palette_seed 42
```

The primary match supplies the default color for every region. For an interior region assigned zero alpha by the primary match, the backup can fill it if an opaque color has at least 0.50 of the vote and leads the next competing vote by at least 0.10. The competitor can be another opaque color or the combined vote for all nonopaque colors. Regions touching the image border remain unchanged. You can set the two thresholds with `--fallback_min_score` and `--fallback_min_margin`.

The primary output directory contains `0001_primary.png`, `0001_backup.png`, and the fused result `0001.png`. The audit in `0001_fallback.json` lists the filled region IDs, sizes, colors, and votes. Existing preprocessed pairs can be used with `--skip_seg` when both copies have identical target segmentation.

### Check bidirectional flow before replacing an opaque color

Add `--fallback_flow_cycle_px 3 --fallback_flow_min_bad_fraction 0.50` to the fallback command above to enable this check with the full BasicPBC model. The primary prediction reuses the existing RAFT flow from target to reference and computes the reverse flow. A target pixel is inconsistent if its match falls outside the reference image or its round trip misses the starting point by more than three pixels at the RAFT resolution.

An interior opaque region becomes eligible for replacement when at least half of its pixels are inconsistent. Its backup color must pass the same vote and margin thresholds used for transparent regions. The previous transparent-only result is also saved as `0001_alpha_fallback.png` for a paired comparison. The audit records whether each repair was triggered by transparency or flow and includes its fraction of inconsistent pixels.

### Compare sequential propagation from one colored keyframe

The two runs start with the same colored frame `0000` for each PaintBucket v2 test character. Both propagate from their own previous prediction. The alpha fallback run can also vote from its own frame `t−2` and pass the repaired palette into the next prediction. At frame `0002`, its fallback reference is the original seed. Starting at `0003`, both reference palettes are predicted. Target colors and official region labels are used for scoring. The inference segmentation is the benchmark's cached line-art segmentation.

```powershell
python run_propagation_fallback.py --frames 8
python run_propagation_fallback.py --frames 299
```

Run from this directory in the `basicPBC` environment after completing the test benchmark preprocessing. The first command scores the first eight target frames across all ten characters. The second extends those same trajectories through frame `0299`. Rerun either command to resume from the last complete frame of each character. Predictions, palettes, fill audits, and summaries are saved independently in `PaintBucket_v2_Full_Test/propagation_alpha_fallback/`. The summaries report pixel accuracy, region accuracy, and the fraction of annotated foreground pixels left fully transparent.

### Correct opaque colors with a fixed reference

```powershell
python run_opaque_anchor_pilot.py
```

This Ichika pilot compares separate forward trajectories with a fixed first frame, a full-body design reference (`ref/0000`), or a frontal face detail (`ref/0004`). All trajectories start from the same colored frame `0000`. Each corrected palette becomes the next frame's history. The original forward and alpha-only trajectories are read from the completed eight-frame propagation test.

An opaque region inside the image can change to a different opaque color when the fixed reference vote is at least 0.60, its lead over the next candidate is at least 0.15, and it exceeds the history winner's vote by at least 0.12. The vote comparison is a heuristic across two separate model passes. Target colors are used only for evaluation. The runner saves each trajectory, pixel and region scores, and per-region vote audits in `PaintBucket_v2_Full_Test/opaque_anchor_pilot/Ichika/`. Rerunning the same command resumes from the last completed frame.

```powershell
python -u run_opaque_anchor_pilot.py --full-test
```

The full-test command uses the pilot's `first_frame` method on all 10 official test characters. Each character supplies only colored frame `0000` for inference and contributes 299 scored targets. The command writes to `PaintBucket_v2_Full_Test/first_frame_opaque_full_test/`. The console reports all newly completed frames, and `summary_partial.csv` includes every complete character. `summary_final.csv` includes all 2,990 targets. Rerun the same command to resume. Add `--plan-only` to check the dataset and existing line-art cache without launching inference.

```powershell
python -u run_opaque_anchor_pilot.py --forward-full-test
```

This command runs plain forward propagation on the same 2,990 targets, using colored frame `0000` to start each character and the previous predicted palette for every subsequent target. It uses the same line-art segmentation, model, and scorer as the first-frame correction experiment. Frames and scores are written to `PaintBucket_v2_Full_Test/single_keyframe_forward_full_test/`, with resumable checkpoints and the same partial and final summary filenames.

```powershell
python -u run_opaque_anchor_pilot.py --combined-pilot
```

The combined pilot runs `0001–0299` for Bocchi and Ichika. It starts from colored frame `0000` and propagates its own repaired palettes. Starting at `0002`, one additional match to `0000` supplies both the opaque correction votes and the transparent fill votes. Transparent fills use the original 0.50 minimum vote and 0.10 minimum margin. The opaque correction thresholds match the previous first-frame experiment. Results and per-frame checkpoints are stored in `PaintBucket_v2_Full_Test/first_frame_fill_and_correct_pilot/`. The summary reports `filled_regions` and `opaque_replacements` separately, and frame checkpoints contain both audits. Rerun the same command to resume. Add `--plan-only` to validate the inputs without running inference.

Run `python -u run_opaque_anchor_pilot.py --combined-full-test` to extend that run to all ten characters in the same directory. Complete characters are reused from their existing scores, frame checkpoints, and predictions. Incomplete sequences resume from their saved frame checkpoints. The full run writes `progress_full.json`, `summary_full_partial.csv`, and `summary_full_final.csv`, leaving the pilot summaries in place. Add `--plan-only` to list which completed characters will be reused.

Run `python -u run_opaque_anchor_pilot.py --fill-only-full-test` for the transparent-fill-only ablation on the same 2,990 targets. This uses the same first-frame match and fill thresholds as the combined method, preserves the initial colors of already opaque regions, and propagates the filled result to the next frame. Output goes to `PaintBucket_v2_Full_Test/first_frame_fill_only_full_test/`. Rerun the same command to resume.

### Fixed first-frame baseline (independent colorization)

From the repository's BasicPBC directory, use the same pretrained weights and
Python environment as the other full-test experiments. If ckpt/basicpbc.pth is
absent, run python download_pretrained_models.py first.

By default, the runners expect PaintBucket_Char_v2 and anime-lineart-colorization
to be sibling directories, with the official test character folders under
PaintBucket_Char_v2/PaintBucket_Char_v2/test/PaintBucket_Char_v2.
If the dataset or output is in another location, set these environment
variables to your own absolute paths (optional):

```powershell
$env:PAINTBUCKET_TEST_DATA = 'D:/data/PaintBucket_Char_v2/test/PaintBucket_Char_v2'
$env:PAINTBUCKET_BENCHMARK_DIR = 'D:/results/PaintBucket_v2_Full_Test'
```

```powershell
python -u run_opaque_anchor_pilot.py --fixed-first-frame-full-test --plan-only
python -u run_opaque_anchor_pilot.py --fixed-first-frame-full-test
```

The preflight checks the 10 official test characters and 2,990 targets.
The baseline uses frame 0000's original line art and its true color palette
as the reference for every target (0001 through 0299). It runs a single
BasicPBC match at RAFT 320, palette seed 42 and default line segmentation,
selects the winning region colors, and never uses the previous prediction as
input. The fixed reference palette is extracted using the same preprocessing
as the long-sequence forward and combined experiments. Only scoring reads
the target ground-truth colors and official labels.

This mode works without any previous benchmark results: it reuses the shared
line-art segmentation cache when available and prepares missing segmentations
from line art. Output is written to fixed_first_frame_full_test/ under the
benchmark directory. Rerun the command to resume from saved frame checkpoints.
Compare summary_final.csv there with single_keyframe_forward_full_test/
summary_final.csv and first_frame_fill_and_correct_pilot/summary_full_final.csv
on the same 2,990 targets. The metrics are pooled foreground pixel accuracy,
region accuracy, and unfilled rate.

The full benchmark runner, evaluator, and Bocchi iris ROI are now versioned
in BasicPBC/ (run_benchmark.py, evaluate_pairs.py, iris_roi.json). Historical
output directories may contain older copies for provenance; the repository
runners import the versioned modules.
