# Prompts to paste into Claude Code, in order

Run each, review the result, commit, then move on. One prompt per step.

## 0. Orientation (first session)
Read CLAUDE.md, docs/PROJECT_BRIEF.md and docs/RESOURCES.md. Summarise the project back to
me in 10 lines, list what is missing to start Phase 1, and propose the first 5 tasks.
Do not write code yet.

## 1. Scaffold
Create the project skeleton described in CLAUDE.md: pyproject.toml for uv with the listed
dependencies, src/eudr package with empty modules, tests/ with one smoke test,
configs/aois/rondonia_01.yaml from docs/RESOURCES.md F1, .gitignore excluding data/.
Run the smoke test. Explain each file in one line.

## 2. Inspect imagery
Use the inspect-resource skill on A1, then on A2, for AOI F1. Write both cards.

## 3. Loader
Using the stac-sentinel-loader and geo-data-conventions skills, implement
src/eudr/io/stac.py with load_s2(plot, start, end) and load_s1(plot, start, end), with
caching. Add tests with a tiny polygon. Then make a notebook figure: monthly NDVI and VH dB
for one plot from 2020 to now.

## 4. Labels
Inspect resources B1, B4, B6 (one at a time). Then follow build-plot-labels to create
data/plots/rondonia_01.geojson with 50 plots. Show the summary.

## 5. Baseline
Implement detectors/threshold.py following the Detector interface, run it on the 50 plots,
and evaluate with the evaluate-detector skill. Explain the results simply.

## 6+. Next methods
Inspect D1, then implement detectors/cusum.py; then rf_embed; then scoring/ (ensemble,
calibration, router); then app/ (Streamlit demo on precomputed results).
