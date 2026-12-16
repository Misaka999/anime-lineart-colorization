# Reference-guided anime line art colorization

We study how segmentation, reference choice and region-level color transfer affect a frozen BasicPBC model. This repository contains the inference code, evaluation tools, experiment manifests and selected results for our EEP 596A project.

**Start here.** You can check the reported segmentation results on a CPU using the committed scores. Running the model requires separate weights. The long-sequence first-frame correction experiments use a separate implementation and are outside the scope of these benchmarks.

## Verify the results without a GPU

Run from the repository root with Python 3.10 or newer, preferably in a fresh virtual environment.

```bash
python -m pip install -r requirements-evaluation.txt
python -m unittest discover -s tests -v
python -m experiments.benchmark_segmentation --summarize results/segmentation/per_frame.csv --output runs/check
```

The last command writes `runs/check/summary.csv`. The tests recompute the [published table](results/segmentation/test_summary.csv) from [8,970 per-frame records](results/segmentation/per_frame.csv), check a known 476-pixel error, and cover ties, transparency, frame mapping, closing, failed rows and paired aggregation. This check reads saved counts. To generate new predictions, follow the inference instructions below.

## Segmentation results

Each target receives the **previous ground-truth color frame** and the current line art. All three methods use the same 2,990 targets from 10 characters in the PaintBucket-Character v2 test split. Each character contributes 299 targets after its initial frame. The development examples overlap this split. This is a paired comparison under our one-step protocol.

| Segmentation | Pixel accuracy ↑ | Region accuracy ↑ | Mean ΔE00 ↓ | Unfilled ↓ |
| --- | ---: | ---: | ---: | ---: |
| Default | **95.55%** | **69.91%** | **1.1007** | 1.02% |
| Trapped ball, radius 4 | 95.30% | 63.45% | 1.3153 | **0.93%** |
| Closing, 3 × 3 | 95.28% | 67.63% | 1.2002 | 1.09% |

Default labels connected fill regions. Closing temporarily bridges gaps in the ink mask before labeling and then assigns the added pixels to nearby fill regions. The model still sees the original strokes. Closing separated two regions in [timmy 0186](results/segmentation/test_repair_timmy_0186.png) and joined two regions in [Bocchi 0253](results/segmentation/test_false_merge_Bocchi_0253.png). Pink marks added barriers. Cyan and amber identify regions in these segmentation diagrams. The examples illustrate changes in connectivity. They do not establish the correctness of the assigned colors.

### Scoring rules

- **Foreground** includes positive region IDs with nontransparent annotations. Ink and transparent background are excluded. Background overfill requires a separate check.
- **Pixel accuracy** requires an exact RGBA match. **Region accuracy** gives each annotated region one vote. The unique most frequent predicted RGBA value must match the annotation. A tie counts as an error.
- **Mean ΔE00** averages CIEDE2000 over foreground pixels with alpha 255 in both images. **Unfilled** counts predictions with alpha below 255 among opaque foreground targets. Read these two metrics together.
- **Aggregation** pools correct counts and denominators across common successful targets. Accuracy and unfilled columns in the segmentation CSV are fractions. A split or merge requires overlaps of at least five pixels and at least 10% of the corresponding annotated region.

## Set up model inference

1. Install a compatible PyTorch and torchvision pair for your device. Run `python -m pip install -r requirements-inference.txt` from the project root.
2. Download the standard [BasicPBC checkpoint](BasicPBC/README.md#pretrained-model) to `BasicPBC/ckpt/basicpbc.pth`. The RAFT checkpoint is included. OpenCLIP downloads its pretrained ConvNeXt-L weights on first use. An existing cache can be used offline with `HF_HUB_OFFLINE=1`.
3. Obtain [PaintBucket-Character v2](BasicPBC/dataset/README.md#data-download). The commands below use `data/PaintBucket_Char_v2_full.zip` for the original archive and `data/PaintBucket_Char_v2/test/PaintBucket_Char_v2` for the extracted test root containing `Bocchi/`, `amy/` and the other characters. Adjust those paths as needed.

Use a writable copy of a clip for inference. BasicPBC creates segmentations and preprocessed references inside each clip. The preparation scripts below copy the necessary inputs into `runs/` so the source dataset stays unchanged.

For a quick model check without PaintBucket, run `python inference_line_frames.py --path dataset/test/laughing_girl --mode forward` from `BasicPBC/` on the included example. To try the closing variant, add `--seg_type closing --closing-size 3`.

### Run the three segmentation modes

```bash
python -m experiments.benchmark_segmentation --archive data/PaintBucket_Char_v2_full.zip --split test --device cuda --output runs/segmentation --limit 1
python -m experiments.benchmark_segmentation --archive data/PaintBucket_Char_v2_full.zip --split test --device cuda --output runs/segmentation
python -m experiments.finalize_segmentation --archive data/PaintBucket_Char_v2_full.zip --split test --output runs/segmentation --bundle runs/segmentation.zip
```

The first command runs a one-target check. The second resumes the same run. The third verifies coverage against the archive, renders diagnostic examples and packages the tables. The benchmark uses RAFT at 320 × 320 and a palette seed of 42. It stores scores and counts, discarding intermediate predictions after evaluation.

- Use `--device cpu` for a CPU run or `--checkpoint PATH` for external weights. The default split is `test`. Use separate output directories for different settings.
- The finalizer needs the inference dependencies for segmentation. By default it waits for a running writer and reports missing rows. Add `--resume` to launch inference for missing rows. Pass the same device and checkpoint when resuming.
- Recorded failures stay visible and are excluded from the common target set. Resume skips recorded failures. After fixing an error, use a fresh directory to rerun those experiments.

### Prepare and score a development run

This example uses the 20 independent pairs in [dev_pairs.csv](manifests/dev_pairs.csv). The first five pairs form the [initial manifest](manifests/pairs.csv) and have [archived baseline scores](results/baseline/baseline_scores.csv).

```bash
python -m experiments.prepare_clips dev --data-root data/PaintBucket_Char_v2/test/PaintBucket_Char_v2 --output runs/dev
cd BasicPBC
python inference_line_frames.py --path ../runs/dev --multi_clip --mode forward --palette_seed 42
cd ..
python -m evaluation.collect_predictions dev runs/dev runs/dev-scores
python -m evaluation.evaluate_pairs --pairs runs/dev-scores/pairs.csv --data-root data/PaintBucket_Char_v2/test/PaintBucket_Char_v2 --predictions runs/dev-scores --output runs/dev-scores/scores.csv --lab
```

Use a new directory for each run. The scorer accepts a directory of `<pair_id>.png` files or a ZIP containing `predictions/<pair_id>.png`. Omit `--lab` for the original exact-match table. Missing predictions get a failed row and a nonzero exit code.

The [frame map](manifests/output_map.csv) also supports these substitutions for `dev` in the example. The exported `ref_frame` is the colored anchor of a branch.

| Run | Targets and references |
| --- | --- |
| `static` | Bocchi 0041–0046, each paired with a preselected side or front design sheet |
| `forward` | Same six targets, propagated from 0040 |
| `nearest` | Two branches from 0040 and 0047. The later branch is reversed during preparation, so both use `--mode forward` |
| `iris` | Bocchi 0041 with four alternative references, 0037–0040 |

After collecting an iris run, compare the [seven annotated iris regions](manifests/iris_roi.json) with `python -m evaluation.score_iris --data-root data/PaintBucket_Char_v2/test/PaintBucket_Char_v2 runs/iris-scores/iris_ref_0040.png runs/iris-scores/iris_ref_0039.png`.

The [four-reference check](results/iris/0041.csv) used default segmentation, RAFT 320 and palette seed 42 on CUDA. With 0040 as the reference, no iris pixels matched. References 0039 and 0038 each recovered 319 of 380 iris pixels, but both lowered whole-frame foreground accuracy. All four rows refer to the same target.

### Replay the Amy comparison

For [six Amy targets](manifests/fresh_pairs.csv), the selector ranks the previous four frames using line art. A separate comparison holds the latest reference fixed and toggles transparent-region fallback. See the [method description](BasicPBC/REFERENCE_SELECTION.md), [scores](results/reference_comparison/Amy_Controlled_Comparison.csv) and [comparison figure](results/reference_comparison/Amy_Controlled_Comparison.png).

```bash
python -m experiments.run_comparison --data-root data/PaintBucket_Char_v2/test/PaintBucket_Char_v2 --output runs/amy --device cpu
python -m experiments.report_comparison --data-root data/PaintBucket_Char_v2/test/PaintBucket_Char_v2 --run runs/amy --output runs/amy/report
python -m experiments.check_case_errors --data-root data/PaintBucket_Char_v2/test/PaintBucket_Char_v2 --run runs/amy
```

The run records the selected references in `actual_references.csv`. In the archived run only target 0112 changed reference. No regions triggered fallback. These six targets serve as a development check.

### Check first-frame palette coverage

```bash
python -m evaluation.palette_coverage --archive data/PaintBucket_Char_v2_full.zip --per-frame results/segmentation/per_frame.csv --output runs/palette_coverage.csv
```

In the [coverage table](results/palette/palette_coverage.csv), 98.99% of annotated target regions use a color present in the same character's first frame. Weighting by area gives 99.92%. This measures availability in the annotations. It says nothing about whether the model selects the correct color.

## Source and credits

[BasicPBC](BasicPBC/) is based on [ykdai/BasicPBC](https://github.com/ykdai/BasicPBC) at `223bf783dea63770fcced4612ecf153883ce91cf` and retains the [upstream license](BasicPBC/LICENSE). The project includes frame-ID mapping and nearest-ordering fixes, deterministic palette sampling, visual reference selection, regional fallback, and morphological closing. The [original integration patch](patches/README.md) predates the closing and device changes. Use the checked-in code for these experiments.
