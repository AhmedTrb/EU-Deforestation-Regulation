# research/

Try methods out here, in notebooks, before they become code in `src/eudr/`.

## Rules
- Name notebooks `NN_topic.ipynb` (e.g. `01_s2_s1_timeseries.ipynb`, `05_cusum_try.ipynb`).
- Import data and helpers from `eudr` (`from eudr.io.stac import load_s2`). Do not copy loaders
  into notebooks.
- Once a method works in a notebook, move it into `src/eudr/detectors/<name>.py` with a test.
  Notebooks are for exploring, not for anything the pipeline depends on.
- Write figures to `research/figures/`. Larger outputs go in `data/` (gitignored).
- Clear outputs of large cells before committing, so the repo stays small.
- Each notebook starts with a markdown cell giving its question, its data (AOI, dates) and,
  at the end, its answer.

## Notebook CLI (cheap reads/edits, always valid JSON)
`uv run python scripts/nb.py list research/notebooks/pytorch-datasets.ipynb` — also `show`,
`grep`, `set`, `add`, `del`, `exec` (run code cells headless), `clear`. See the script docstring.

## Notebooks
| # | Notebook | Method | Status |
|---|---|---|---|
| - | `pytorch-datasets.ipynb` | **Start here.** Split maps, masks, radar series, TorchGeo and JRC comparison for `amazon_v2` | runs on the 35-tile pilot |
| - | `dataset-building.ipynb` | How one optical and one radar series are made, step by step, on one tile | done, summary in the last cell |
| - | `dataset-exploration.ipynb` | JRC + PRODES + two Sentinel windows: how one two-date sample is built | runs on the `trial30` data |
| - | `TrazoSA.ipynb` | Crop-field model on a sample area | demo |
| - | `kaggle_deforestation.ipynb` | SegNet on Sentinel-1, Sentinel-2 and late fusion | made for a Kaggle GPU |
| 01 | not in the repo | RADD radar alerts (Reiche et al. 2021) | negative result, kept in `docs/DECISIONS.md` (2026-11-21) |

## Start Jupyter
`uv run jupyter lab`
