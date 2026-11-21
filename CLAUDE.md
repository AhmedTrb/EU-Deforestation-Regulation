# EUDR Plot Verification Engine

Portfolio R&D project: given farm plot polygons (GeoJSON), decide whether each plot was
forest on 31 Dec 2020 and whether it was deforested afterwards, using ONLY open
Sentinel-1 (radar) and Sentinel-2 (optical) data. Output per plot: verdict
(`clear` / `review` / `flagged`), calibrated confidence, change date, evidence chips.

Background: the EU Deforestation Regulation (EUDR, Reg. 2023/1115) applies from
30 Dec 2026 to large/medium operators of cattle, cocoa, coffee, oil palm, rubber, soy, wood.
Cut-off date: 31 Dec 2020. Full context: `docs/PROJECT_BRIEF.md`.

## Current phase
Phase 1 — data pipeline + baselines on ONE small AOI, run locally. Scale to Kaggle later.
Update this line when the phase changes.

## Stack
- Python 3.11, managed with `uv` (`uv sync`, `uv run ...`)
- Data: pystac-client, planetary-computer, odc-stac, xarray, rioxarray, geopandas, shapely
- ML: scikit-learn, PyTorch (+ Lightning later), torchgeo, terratorch (later)
- Demo: Streamlit + leafmap/folium
- Tests: pytest. Lint/format: ruff.

## Commands
- `uv run pytest -q` — tests (must pass before every commit)
- `uv run ruff check . --fix && uv run ruff format .` — lint + format
- `uv run python -m eudr.cli build-plots --aoi rondonia_01` — build labelled plots
- `uv run python -m eudr.cli fetch --aoi rondonia_01` — fetch + cache chips
- `uv run python -m eudr.cli detect --method all --aoi rondonia_01` — run detectors
- `uv run streamlit run app/app.py` — demo
(Create these as they are implemented; keep this list accurate.)

## Layout
```
configs/aois/*.yaml        AOI bbox, date range, label sources
src/eudr/io/               STAC loaders (S1, S2), reference-layer readers
src/eudr/preprocess/       cloud mask, composites, dB conversion, chips
src/eudr/labels/           build plots.geojson from PRODES / JRC GFC2020 / Hansen
src/eudr/detectors/        one module per method, common interface
src/eudr/scoring/          plot aggregation, confidence, router
src/eudr/eval/             spatial splits, metrics, reports
research/notebooks/        method experiments (NN_topic.ipynb); promote to src/ once they work
app/                       Streamlit demo (reads precomputed results only)
data/                      GITIGNORED: raw/, cache/, plots/, results/
docs/                      brief, resource cards, decisions log
```

## Detector interface (all methods must follow it)
```python
class Detector(Protocol):
    name: str

    def fit(self, train: PlotDataset) -> None: ...  # no-op for rule methods
    def predict(self, plots: PlotDataset) -> pd.DataFrame: ...

    # columns: plot_id, p_change (0-1), change_date (or NaT), method
```
Planned methods: `threshold` (NDVI + VH drop), `cusum` (S1), `rf_embed` (random forest
on features/embeddings), `utae` (deep, later). Ensemble + calibration in `scoring/`.

## Data rules (non-negotiable)
- Never download full scenes. Always clip to plot bbox + 200 m buffer.
- Cache every fetched chip under `data/cache/` keyed by (plot_id, sensor, date range).
- Work in the local UTM CRS (`gdf.estimate_utm_crs()`), 10 m resolution. Store CRS with data.
- Sentinel-2: use L2A, mask SCL classes 3, 8, 9, 10 (shadow, cloud med/high, cirrus) and 0 (nodata).
- Sentinel-1: default collection `sentinel-1-grd` (no account). Convert linear -> dB
  (`10*log10`). Keep orbit direction (asc/desc) as a variable; never mix them in one series
  without noting it. `sentinel-1-rtc` needs a Planetary Computer account token.
- Dates: EUDR cut-off is 2020-12-31. PRODES year N = 1 Aug (N-1) to 31 Jul N.
- Labels from PRODES / Hansen are weak labels. Final metrics use the hand-checked set only.

## Evaluation rules
- Splits are spatial (by AOI or by grid block), never random pixels/plots.
- Report precision, recall, F1, and false-positive rate at 90% recall, per AOI.
- Every new method is compared against `threshold` baseline in the same table.
- Results go to `data/results/<run_id>/` with the config that produced them.

## Working style for Claude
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
