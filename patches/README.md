# BasicPBC project patch

This patch preserves the original project integration at `ea1fa91`. The working
source under [BasicPBC](../BasicPBC/) also includes the later segmentation and
device changes. Use that directory for the [evaluation commands](../README.md).

The project patch applies to BasicPBC commit `223bf783dea63770fcced4612ecf153883ce91cf`. It contains the nearest-mode ordering fix, fixed palette sampling, OpenCLIP reference selection, regional fallback, and the compatibility changes used for the project runs.

From the outer `anime-lineart-colorization` repository, use a fresh BasicPBC checkout:

```powershell
git clone https://github.com/ykdai/BasicPBC.git upstream
git -C upstream checkout --detach 223bf783dea63770fcced4612ecf153883ce91cf
git -C upstream apply --check ../patches/basicpbc-project.patch
git -C upstream apply ../patches/basicpbc-project.patch
```

Set up the environment and pretrained weights using `upstream/README.md`. The patched checkout includes `upstream/REFERENCE_SELECTION.md` with commands for selection, inference, scoring, and regional fallback.
