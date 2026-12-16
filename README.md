# EU-Deforestation-Regulation

Finds forest cleared after 31 December 2020, the cut-off date of the EU Deforestation Regulation, using only open
Sentinel-1 (radar) and Sentinel-2 (optical) images. Screening tool, not a legal decision.

**Status: milestone 1, dataset foundation.** The data pipeline works end to end on a 35-tile pilot. The full dataset
(950 tiles) is not downloaded, and **no model is trained yet**, so there are no accuracy figures.

## What works today
- A fixed 10 m grid over four regions of the Brazilian Amazon, split into 20 km blocks with a 5 km buffer between
  train and validation, and one whole region kept for testing.
- One cloud-free optical image per dry season, 2020 to 2025.
- One radar image per month, with the acquisition dates kept.
- Yearly masks from PRODES of everything cleared so far, including clearings before 2008.
- PyTorch datasets for optical, radar and both together, also readable through TorchGeo.

## Quick start
Needs Python 3.11, [uv](https://docs.astral.sh/uv/), and an Earth Engine account (free for non-commercial use).

```bash
uv sync --extra deep
uv run pytest -q
uv run earthengine authenticate
uv run python -m eudr.io.build_series_dataset --per-group 1   # 7 tiles; use 5 for the pilot
uv run jupyter lab research/notebooks/pytorch-datasets.ipynb
```

The labels need two PRODES downloads from [TerraBrasilis](https://terrabrasilis.dpi.inpe.br/downloads/),
unpacked into `data/raw/`: `yearly_deforestation_biome_amazonia_*` (polygons) and `prodes_brasil_*` (raster).

## Where things are

| Path | Content |
|---|---|
| `configs/datasets/` | What to build, and the list of chosen tiles with their split |
| `src/eudr/io/` | Grid and split, Sentinel-1/2 images, download |
| `src/eudr/labels/` | Masks from PRODES |
| `src/eudr/datasets/` | PyTorch and TorchGeo datasets |
| `src/eudr/detectors/`, `src/eudr/eval/` | U-Net baselines, metrics, previews |
| `src/eudr/fields/`, `src/eudr/scoring/` | Crop-field model; alerts per farm plot |
| `research/notebooks/` | Explorations, listed in [research/README.md](research/README.md) |
| `data/` (not in git) | `raw/` PRODES, `datasets/` built datasets, `chips/` older two-date chips, `cache/`, `results/` |

## Docs
- [Data pipeline](docs/DATA_PIPELINE.md): how the datasets are made, and their known limits
- [Decisions](docs/DECISIONS.md): what was chosen, and why
- [Project brief](docs/PROJECT_BRIEF.md)
- [Resources](docs/RESOURCES.md): datasets, papers, tools
