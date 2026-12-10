# Anime Line Art Colorization

The project source is in [BasicPBC/](BasicPBC/), copied from [ykdai/BasicPBC](https://github.com/ykdai/BasicPBC) at commit `223bf783dea63770fcced4612ecf153883ce91cf` with our local changes. It retains the [upstream license](BasicPBC/LICENSE).

Run the project from `BasicPBC/`. Use the upstream [dependency setup](BasicPBC/README.md#installation) and [checkpoint instructions](BasicPBC/README.md#pretrained-model) from this directory. The source and the upstream RAFT checkpoint are included here. Install the dependencies and download the BasicPBC model weights into `ckpt/`. To run the bundled example after setup:

```powershell
cd BasicPBC
python inference_line_frames.py --path dataset/test/laughing_girl --mode forward
```

See [REFERENCE_SELECTION.md](BasicPBC/REFERENCE_SELECTION.md) for the automatic reference selection and regional fallback commands. Full experiment reproduction uses the separately shared handoff and dataset.

The source includes the upstream frame-ID mapping fix and our nearest-mode ordering fix, fixed palette sampling, automatic reference selection, and regional fallback. The [patch](patches/basicpbc-project.patch) remains available for applying the local changes to a separate checkout of the pinned revision.
