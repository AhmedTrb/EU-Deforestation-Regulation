---
name: build-plot-labels
description: Build the labelled plots.geojson (deforested-after-2020, stable forest, hard negatives) for an AOI from PRODES, JRC GFC2020 and Hansen loss-year layers. Use when creating or changing src/eudr/labels or when a new AOI is added.
---

# Building labelled plots for an AOI

Output: `data/plots/{aoi}.geojson` with columns
`plot_id, label (1/0), change_year, kind, aoi, source, area_ha, geometry_type`.

## Inputs (download once to data/raw/, see docs/RESOURCES.md for URLs)
- PRODES yearly deforestation polygons (Brazil AOIs) — TerraBrasilis shapefile
- JRC GFC2020 tile (10 m forest/non-forest at 2020-12-31) — forobs.jrc.ec.europa.eu/GFC
- Hansen GFC `lossyear` tile (30 m, year of loss) — storage.googleapis.com/earthenginepartners-hansen
- Optional: commodity maps (oil palm, cocoa) for hard negatives

## Recipe
1. Clip all inputs to the AOI bbox; reproject to UTM.
2. Positives (`kind=deforested_post2020`, label 1):
   - Brazil: PRODES polygons with year >= 2021 (remember PRODES year convention).
   - Elsewhere: pixels where GFC2020 == forest AND Hansen lossyear >= 21; polygonise.
   - Cut plots of 0.5-10 ha inside these areas (random rectangles/convex shapes).
3. Negatives (`kind=stable_forest`, label 0): sample plots fully inside GFC2020 forest with
   no Hansen loss since 2020 and no PRODES polygon.
4. Hard negatives (`kind=prior_agriculture`, label 0): plots that were non-forest in 2020
   (GFC2020 == 0), ideally inside commodity-map areas.
5. Realism: jitter vertices by 10-20 m; convert ~30% of plots < 4 ha to centroid points.
6. Balance: roughly 40% positives, 40% stable forest, 20% hard negatives. Seed everything.
7. Write a small summary (counts by kind, area histogram) to `data/plots/{aoi}_summary.md`.

## Then
Ask the human to visually check ~50-100 plots in QGIS with before/after S2 and record
`checked_label` in `data/plots/{aoi}_checked.csv`. Final metrics use only checked labels.
