# Data pipeline — how the datasets are made

Review notes, state of 2026-12-16. Dataset: `amazon_v2`. Why each choice was made: `docs/DECISIONS.md`.
To see it: `research/notebooks/pytorch-datasets.ipynb`. In `docs/PROJECT_SCOPE.md` this covers dataset B (radar series) and
adds single-year optical images; dataset A (two dates) is task B in section 3 below.

## 1. The chain at a glance

```
configs/datasets/amazon_v2.yaml                  where, when, filter limits
        │
        ▼
[1] GRID + SPLIT        io/manifest.py           region → 2.56 km tiles → 20 km blocks → train / val / test
        │               └─► amazon_v2_manifest.geojson     950 tiles, kept in git
        ▼
[2] IMAGES              io/optical_series.py     Sentinel-2: 1 image per dry season
        │               io/sar_series.py         Sentinel-1: 1 image per month
        ▼
[3] LABELS              labels/cumulative.py     PRODES → clear_year → mask "cleared so far" per year
        │
        ▼
[4] FILES               io/build_series_dataset.py   GeoTIFFs, all layers of a tile on one grid
        │               └─► data/datasets/amazon_v2/
        ▼
[5] PYTORCH             datasets/series.py       OpticalDataset · SarSeriesDataset · MultimodalDataset
                        datasets/geo.py          the same files through TorchGeo
```

**The key idea:** one sample is one **(tile, year)**. The optical image, the radar series and the mask of that sample
have the same name (`<tile>_<year>.tif`) and the same pixels, so combining them needs no resampling.

## 2. Step by step

### [1] Grid and split
- **Tile:** 256 × 256 pixels of 10 m = 2.56 km, in the local UTM zone. Corners sit on multiples of 2560 m, so the same
  place always gives the same tile. Name: `<EPSG>_<x0>_<y0>`, the top-left corner in metres.
- **Block:** 8 × 8 tiles = 20.48 km. A whole block goes to one split.

| Region | Split | Tiles used |
|---|---|---|
| Novo Progresso (PA), Apuí (AM), Porto Velho (RO) | 80 % of blocks train, 20 % val | 200 train + 50 val each |
| Xingu (PA) | all test | 200 |

- **Buffer:** train tiles closer than 5.12 km to a val tile are dropped. Nearby land looks alike, so without the buffer the
  val score would be too good.
- **Xingu** is 246 km from the nearest training region: the test asks "does it work somewhere new?"
- **Enrichment, train only:** half of the train tiles must have at least 2 % clearing since PRODES 2021. Val and test are
  purely random, so their scores describe the real landscape.
- All six years of a tile are in the same split.

### [2] Images (Google Earth Engine)

| | Optical, Sentinel-2 | Radar, Sentinel-1 |
|---|---|---|
| For year Y | June to September of Y | 12 months, October Y-1 to September Y |
| Image filter | scene cloud ≤ 70 % | IW mode, has VH, **descending** orbit only |
| Pixel filter | Cloud Score+ `cs_cdf` ≥ 0.7 | none: radar sees through cloud |
| Combined by | **median** per band: ignores a missed cloud | **mean of linear power**, then dB: reduces speckle |
| Bands | B2 B3 B4 B8 B11 B12 | VV, VH |
| Quality band | `n_clear`: different days seen clear | `n_images` per month |

- **Never average dB directly.** It is a logarithm: the mean of -5 and -15 dB is -7.6 dB, not -10.
- **Why radar ends in September, not July:** some PRODES images date from August or September. Ending in July, the series
  can miss a clearing that the label already contains. This replaces the "August to July" rule in `PROJECT_SCOPE.md` §3.

### [3] Labels
Two PRODES sources are needed:
- **yearly polygons** (shapefile): clearings from 2008 on;
- **PRODES Brasil raster** (30 m): everything up to 2007, plus later "residues". Without it, 7–47 % of each region (old
  pasture) would be labelled as not cleared.

They become one raster per tile, **`clear_year`**: 0 = never cleared, 2007 = up to 2007, otherwise the PRODES year. If a pixel
was mapped twice, the first year wins. The mask of year Y follows from it:

| `clear_year` of the pixel | Mask for Y = 2022 | Meaning |
|---|---|---|
| 0 | 0 | never cleared |
| 2007 … 2022 | 1 | cleared so far |
| 2023 | 255 | ignore: may already be visible in August–September 2022 |
| 2024, 2025 | 0 | still intact in 2022 |
| 1 pixel each side of an outline | 255 | ignore: position error, mixed pixels |

Label 0 means "not cleared according to PRODES". It is **not** the same as forest: it includes water and savanna.

### [4] Files on disk

| Folder | One file per | Content | Type |
|---|---|---|---|
| `s2/` | tile, year | 6 bands (reflectance × 10000) + `n_clear` | int16, missing = -32768 |
| `s1/` | tile, year | 12 × (VV, VH in dB × 100, `n_images`); months and acquisition times in the tags | int16, missing = -32768 |
| `masks/` | tile, year | 0 / 1 / 255 | uint8 |
| `clear_year/` | tile | first clearing year | int16 |
| `jrc2020/` | tile | JRC GFC2020 V4, 1 = forest | uint8 |

Downloads can be stopped and restarted: existing image files are skipped. **If you change a filter or a date in the
config, delete the affected folder first**, or old and new files will be mixed. Labels are always rebuilt.

### [5] What the model receives

| Dataset | Main tensors |
|---|---|
| `OpticalDataset` | `image` (6, 256, 256), `mask` (256, 256), `observed`, `n_clear` |
| `SarSeriesDataset` | `image` (12, 2, 256, 256), `mask`, `observed` (12, 256, 256), `dates` (12), `n_images` |
| `MultimodalDataset` | both, as `optical_…` and `sar_…`, with one shared `mask` |

- **Scaling to 0..1:** optical = reflectance / 0.5; radar = (dB + 30) / 30. Both are clipped.
- **Missing data** is 0 in `image` and False in `observed`. An empty radar month keeps its place, so the order never shifts.
- **`dates`** = mean acquisition day, in days since 2019-01-01.
- The code refuses a series that is not 12 consecutive months, and optical/radar/mask files that are not on one grid.
- **TorchGeo** finds samples by coordinates instead of by file. `GridGeoSampler` returned exactly our samples;
  `RandomGeoSampler` adds random crops, useful as augmentation. Use one UTM zone at a time, otherwise it resamples.

## 3. Is the cumulative mask the right target?
Yes for a single image: it shows the **state** of the land, not when it changed. For EUDR the question is **change** after 2020.
Both come from `clear_year`, with no new download:

| Task | Input | Target | Status |
|---|---|---|---|
| A. What is cleared? | one optical image | cumulative mask of Y | dataset ready |
| B. What was cleared since 2020? | optical 2020 + optical Y | `2021 ≤ clear_year ≤ Y` | needs a small new Dataset class |
| C. Same as A, from radar | 12-month series | cumulative mask of Y | dataset ready |
| D. Fusion | optical + radar | as A or B | dataset ready for A |

**Suggested order:** A as a simple baseline, then B as the main EUDR task. Subtracting two maps from A also gives a change
map, but it adds up the errors of both maps. Comparing that with B would be a good experiment.

**JRC 2020** is a baseline, not the truth, and never enters a label. Two fair uses:
1. compare the model's 2020 map with JRC, both scored against PRODES;
2. report EUDR conversion = JRC forest in 2020 **and** not cleared in 2020 **and** cleared now
   (`converted_after_2020` in `eval/segmentation.py`).

## 4. Known limits to remember
- **PRODES is a weak label.** It never returns to "forest", so regrowth stays "cleared". Small or recent clearings can be
  missing. Final numbers need a hand-checked set.
- **The cut-off falls inside a PRODES year.** PRODES 2021 runs from about August 2020 to July 2021, so it cannot say
  whether a clearing happened before or after 31 December 2020. Monthly radar may help.
- **Late clearings in optical:** if the land is cleared in late August, most clear images still show forest, so the median
  may too, although the label says cleared.
- **2025 has no "next year" check:** PRODES 2026 does not exist yet, so clearings from August–September 2025 count as intact.
- **The radar signal fades** within months of a clearing. Use the whole series, not only first and last.
- **Xingu has missing radar months**, mostly in 2024–2025. A radar model is tested on gaps it rarely saw in training.
- **Six years of one tile are not six independent samples.** Count tiles, not files, when judging dataset size.
- **Earth Engine only.** The Planetary Computer route uses another cloud mask (SCL) and other radar processing (RTC). Do not
  mix the two, and check the difference before running a trained model on STAC data.

## 5. Status

| Part | State |
|---|---|
| Manifest, labels, datasets, TorchGeo | built, covered by tests |
| Pilot | 35 tiles (15 train, 15 val, 5 test). Radar is 202 of 210 files: stopped early, rerun `--per-group 5 --layers s1` to add the last 8 |
| Full dataset | **not downloaded**: 950 tiles, estimated ~15 GB and ~5 h with 16 workers, from the pilot |
| U-Net baseline (`detectors/unet_optical.py`) | written, **never trained**: the first try ran out of memory on the laptop |
| `n_clear` | fixed: counts days, not overlapping images |

## 6. Commands
```bash
uv run python -m eudr.io.manifest                                  # rebuild grid and split
uv run python -m eudr.io.build_series_dataset --per-group 5        # pilot
uv run python -m eudr.io.build_series_dataset --workers 16         # all 950 tiles
uv run python -m eudr.io.build_series_dataset --layers s2 labels   # only some layers
uv run python -m eudr.detectors.unet_optical --epochs 20           # needs a GPU (Kaggle) or a small --batch
```

## 7. Other datasets in the repo
| Dataset | Config or command | Difference |
|---|---|---|
| `amazon_v2` (**use this**) | `configs/datasets/amazon_v2.yaml` | cumulative masks, optical and radar separate |
| `amazon_v1` | `configs/datasets/amazon_v1.yaml` | only for the learning notebook `dataset-building.ipynb` |
| two-date chips | `io/build_change_dataset.py` | 2020 + later year in one array; change labels that **use** JRC, so not comparable with JRC |

## 8. Decisions still open
1. Task A or B as the main model (suggestion: A, then B).
2. Download all 950 tiles, or start with fewer (`--per-group 50` gives 350). The free Earth Engine tier allows 150
   compute-hours a month (`STUDY_GUIDE.md` §7). What a tile costs is **not measured**: look at the usage of the pilot
   in the Cloud Console first.
3. Where to train: Kaggle GPU.
4. Who hand-checks the final test labels, and how many.
