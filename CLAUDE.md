# EUDR Plot Verification Engine

Portfolio R&D project: given farm plot polygons (GeoJSON), decide whether each plot was
forest on 31 Dec 2020 and whether it was deforested afterwards, using ONLY open
Sentinel-1 (radar) and Sentinel-2 (optical) data. Output per plot: verdict
(`clear` / `review` / `flagged`), calibrated confidence, change date, evidence chips.

Background: the EU Deforestation Regulation (EUDR, Reg. 2023/1115) applies from
30 Dec 2026 to large/medium operators of cattle, cocoa, coffee, oil palm, rubber, soy, wood.
Cut-off date: 31 Dec 2020. Full context: `docs/PROJECT_BRIEF.md`.

## Current phase
Milestone M1, dataset foundation (order of work: `docs/PROJECT_SCOPE.md` §8). Pipeline built and piloted on 35 tiles;
next: full download of `amazon_v2`, then M2/M3 (radar exploration, first models).
How the data is made: `docs/DATA_PIPELINE.md`. Progress: `docs/LEARNING_LOG.md`. Update this when the milestone changes.

## Stack
- Python 3.11, managed with `uv` (`uv sync`, `uv run ...`)
- Data: pystac-client, planetary-computer, odc-stac, xarray, rioxarray, geopandas, shapely
- ML: scikit-learn, PyTorch (+ Lightning later), torchgeo, terratorch (later)
- Demo: Streamlit + leafmap/folium
- Tests: pytest. Lint/format: ruff. CI: GitHub Actions.
- Planned, added in the week they are needed (see ROADMAP): MLflow (week 2), ONNX Runtime +
  Docker (week 3), FastAPI + Terraform/AWS + DVC (week 4).

## Commands
- `uv run pytest -q` — tests (must pass before every commit)
- `uv run ruff check . --fix && uv run ruff format .` — lint + format

Planned, not written yet: `eudr.cli` (build-plots, fetch, detect) and the demo app.

Cumulative-mask dataset `amazon_v2` (implemented; training needs `uv sync --extra deep`):
- `uv run python -m eudr.io.manifest` — blocks, splits, buffer -> `configs/datasets/amazon_v2_manifest.geojson`
- `uv run python -m eudr.io.build_series_dataset --per-group 5` — S2, S1, PRODES masks, JRC to
  `data/datasets/amazon_v2/` (resumable; drop `--per-group` for all 950 tiles)
- `uv run python -m eudr.detectors.unet_optical --epochs 20` — optical U-Net vs NDVI threshold
  (`--test` scores the unseen region: final model only)
- Explained end to end in `docs/DATA_PIPELINE.md`
- `research/notebooks/pytorch-datasets.ipynb` — split maps, overlays, radar series, TorchGeo, JRC comparison

Change-segmentation prototype (implemented; needs `uv sync --extra deep`):
- `uv run python -m eudr.io.build_change_dataset --limit 30 --years 2022 2025` — grid dataset, PRODES
  labels, to `data/chips/<name>/` (`--project` or `GEE_PROJECT_ID`; drop `--limit` for the full area)
- `uv run python -m eudr.io.gee_dataset --n 20` — older Hansen-label chips to `data/chips/gee/`
- `uv run python -m eudr.eval.preview` — preview PNGs + class balance in `data/results/preview_gee/`
- `uv run python -m eudr.detectors.unet_change --train data/chips/gee/train --val data/chips/gee/val` —
  U-Net + MLflow. Do not run before the user has reviewed the previews.

## Layout
```
configs/datasets/*.yaml    regions, dates, filters, split rules + the committed tile manifest
configs/aois/*.yaml        AOI bbox, date range, label sources
src/eudr/io/               STAC loaders (S1, S2), reference-layer readers, GEE chip builder
src/eudr/preprocess/       cloud mask, composites, dB conversion, chips
src/eudr/labels/           build plots.geojson from PRODES / JRC GFC2020 / Hansen
src/eudr/detectors/        one module per method, common interface
src/eudr/fields/           crop-field segmentation (TrazoSA) as a per-plot land-use signal
src/eudr/scoring/          plot aggregation, confidence, router
src/eudr/eval/             spatial splits, metrics, reports
src/eudr/serving/          FastAPI service (week 4)
research/notebooks/        method experiments (NN_topic.ipynb); promote to src/ once they work
app/                       Streamlit demo (reads precomputed results only)
infra/                     Terraform for AWS (week 4)
.github/workflows/         ci.yml (week 1), monitor.yml cron (week 3), deploy.yml (week 4)
data/                      GITIGNORED: raw/ (PRODES), datasets/, chips/, cache/, results/
docs/                      brief, roadmap, learning log, resource cards, decisions log
```

## Detector interface (all methods must follow it)
```python
class Detector(Protocol):
    name: str

    def fit(self, train: PlotDataset) -> None: ...  # no-op for rule methods
    def predict(self, plots: PlotDataset) -> pd.DataFrame: ...

    # columns: plot_id, p_change (0-1), change_date (or NaT), method
```
Planned methods (4-week scope): `threshold` (NDVI + VH drop), `rf` (features), one deep model
chosen by the week-1 research gate. Calibration + verdict router in `scoring/`. `cusum` and the
ensemble are in the backlog.

## Data rules (non-negotiable)
- Never download full scenes. Always clip to plot bbox + 200 m buffer.
- Cache every fetched chip under `data/cache/` keyed by (plot_id, sensor, date range).
- Work in the local UTM CRS (`gdf.estimate_utm_crs()`), 10 m resolution. Store CRS with data.
- Sentinel-2: use L2A, mask SCL classes 3, 8, 9, 10 (shadow, cloud med/high, cirrus) and 0 (nodata).
- Sentinel-1: default collection `sentinel-1-grd` (no account). Convert linear -> dB
  (`10*log10`). Keep orbit direction (asc/desc) as a variable; never mix them in one series
  without noting it. `sentinel-1-rtc` needs a Planetary Computer account token.
- Google Earth Engine: non-commercial project, id in env `GEE_PROJECT_ID`. OK in `research/` and for
  reference layers (Hansen, JRC, RADD) and to build training chips (`eudr.io.gee_dataset`).
  Inference and serving must keep working without GEE (STAC).
- Notebooks: read/edit them with `scripts/nb.py` (list/show/grep/set/add/del/exec), never raw JSON.
- Dates: EUDR cut-off is 2020-12-31. PRODES year N = 1 Aug (N-1) to 31 Jul N.
- Labels from PRODES / Hansen are weak labels. Final metrics use the hand-checked set only.

## Evaluation rules
- Splits are spatial (by AOI or by grid block), never random pixels/plots.
- Report precision, recall, F1, and false-positive rate at 90% recall, per AOI.
- Every new method is compared against `threshold` baseline in the same table.
- Results go to `data/results/<run_id>/` with the config that produced them.

## Working style for Claude
The human builds this project to learn it. Use the `hands-on-learning-mentor` skill and the
session loop in `docs/ROADMAP.md` §6b:
- Start each session by reading `docs/LEARNING_LOG.md`, the ROADMAP boxes, `git log` and test
  status, then say which task is next and why.
- Scaffold (files, typed signatures, docstrings, failing test stubs). Do not write the core logic.
  Give graded hints, and a full solution only when asked.
- Review the human's diff, then ask for a 3–5 sentence explain-back. Update LEARNING_LOG.md and tick the box.
- Small steps: one module + its test per change. Run tests before saying "done".
- Before adding a dependency, say why. Prefer the stack above.
- When unsure about a band name, collection id or CRS, inspect the STAC item; do not guess.
- Log every non-obvious decision in `docs/DECISIONS.md` (date, decision, reason).
- Plain explanations: after each feature, explain in 3-5 sentences what it does and why,
  so the human can defend it in an interview.

## Skills in this repo
- `geo-data-conventions` — CRS, masks, caching, chip format (auto-loads for data code)
- `stac-sentinel-loader` — how to query and load S1/S2 from Planetary Computer
- `build-plot-labels` — build `plots.geojson` from reference layers
- `evaluate-detector` — spatial splits, metrics, report table
- `inspect-resource` — procedure to inspect a dataset/model/tool and write its card
