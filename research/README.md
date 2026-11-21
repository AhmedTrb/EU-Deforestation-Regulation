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

## Start Jupyter
`uv run jupyter lab`
