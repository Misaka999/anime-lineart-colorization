# Anime Line Art Colorization

The project source is in [BasicPBC/](BasicPBC/), copied from [ykdai/BasicPBC](https://github.com/ykdai/BasicPBC) at commit `223bf783dea63770fcced4612ecf153883ce91cf` with our local changes. It retains the [upstream license](BasicPBC/LICENSE).

Run the project from `BasicPBC/`. Use the upstream [dependency setup](BasicPBC/README.md#installation) and [checkpoint instructions](BasicPBC/README.md#pretrained-model) from this directory. The source and the upstream RAFT checkpoint are included here. Install the dependencies and download the BasicPBC model weights into `ckpt/`. To run the bundled example after setup:

```powershell
cd BasicPBC
python inference_line_frames.py --path dataset/test/laughing_girl --mode forward
```

See [REFERENCE_SELECTION.md](BasicPBC/REFERENCE_SELECTION.md) for the other reference selection and repair experiments.

The source includes the upstream frame-ID mapping fix and our nearest-mode ordering fix, fixed palette sampling, automatic reference selection, and regional fallback. The [patch](patches/basicpbc-project.patch) remains available for applying the local changes to a separate checkout of the pinned revision.

## Fixed first frame + temporal fill

Only frame 0000 supplies ground-truth colors. We match each drawing to 0000 first.
Starting at 0002, we use the previous output to fill transparent regions away from
the image border. An opaque color needs at least 50% of the vote and a lead of
10 percentage points. We keep all existing colors, including mistakes.

Run from `BasicPBC/` with CUDA, `ckpt/basicpbc.pth` and the [PaintBucket-Character v2 test set](BasicPBC/README.md#data-download).
Point `PAINTBUCKET_TEST_DATA` at the directory containing the ten character folders.

```powershell
$env:PAINTBUCKET_TEST_DATA = 'D:/data/PaintBucket_Char_v2/test/PaintBucket_Char_v2'
$env:PAINTBUCKET_BENCHMARK_DIR = 'D:/results/paintbucket'
python run_fixed_temporal.py --plan-only
python run_fixed_temporal.py --character amy --frames 8
python run_fixed_temporal.py
```

The last command runs all 2,990 targets. It builds or reuses the fixed predictions in
`fixed_first_frame_full_test/` and resumes each sequence from its last complete frame.
The full run writes `fixed_temporal/summary_final.csv` under the benchmark directory.
Use a fresh directory if you change the inputs or weights.

| Method | Pixel accuracy | Region accuracy | Unfilled foreground |
| --- | ---: | ---: | ---: |
| Forward | 19.91% | 12.02% | 53.67% |
| Fixed first frame | 63.51% | 40.34% | 9.88% |
| Fixed + temporal fill | 64.34% | 42.91% | 7.94% |

We pool counts over the annotated foreground. Of the newly filled foreground pixels,
42.50% matched the exact target RGBA. In the [Amy crops](results/fixed_temporal/amy.png),
the sock in 0042 gets the right color, but the shirt in 0045 turns teal.

[Six-way comparison](results/fixed_temporal/summary.csv) · [Per character](results/fixed_temporal/by_character.csv) · [Frame ranges](results/fixed_temporal/frame_ranges.png) ([CSV](results/fixed_temporal/frame_ranges.csv))

Run the tests from `BasicPBC/` with `python -m unittest discover -s tests -p "test_fixed_temporal.py"`. They use synthetic inputs and need no weights or dataset.
