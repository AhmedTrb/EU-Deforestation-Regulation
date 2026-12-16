---
name: geo-data-conventions
description: Conventions for any geospatial data code in this repo (CRS, masks, nodata, caching, chip format, dates). Use whenever writing or reviewing code that reads, reprojects, clips, masks or stores raster or vector data.
---

# Geospatial data conventions

Apply these every time you touch raster/vector data.

## CRS and grid
- Input plots arrive in EPSG:4326. Reproject to local UTM: `crs = gdf.estimate_utm_crs()`.
- All rasters for one plot share one grid: same CRS, 10 m pixels, aligned to the plot bbox
  + 200 m buffer. Use `odc.stac.load(..., crs=crs, resolution=10, bbox=bbox_4326)`.
- 20 m S2 bands are resampled to 10 m with bilinear; categorical layers (SCL, labels) with nearest.
- Assert after every load: `ds.rio.crs == crs` and pixel size == 10.

## Masks and nodata
- S2 L2A SCL: valid = not in {0, 3, 8, 9, 10}. Apply before any index or composite.
- S1: values <= 0 are nodata before dB conversion. dB = 10*log10(linear).
- Use NaN for missing values in float arrays; never 0.
- Check how each reference layer encodes "no event": GEE Hansen `lossyear` is MASKED where there was
  no loss (not 0) -> always `lossyear.unmask(0)` before comparisons, or masks silently drop stable forest.
- Monthly composites: S2 median of valid pixels; S1 mean in linear units, then dB.
  Record the count of valid observations per month as a separate variable.

## Caching and storage
- Cache path: `data/cache/{sensor}/{plot_id}_{start}_{end}.zarr` (or `.nc`).
- Before fetching, check cache; never refetch an existing chip.
- Save every chip with CRS, transform, time coordinate and band names.
- `data/` is gitignored. Never commit data.

## Dates
- EUDR cut-off: 2020-12-31. Analysis window default: 2020-01-01 to today.
- PRODES year N covers 1 Aug (N-1) to 31 Jul N.
- Store dates as UTC ISO strings / numpy datetime64.

## Sanity checks to run on new data code
1. Plot one chip (RGB + VH) and its plot outline; outline must sit on the right field.
2. Print valid-observation counts per month; flag months with 0.
3. Check value ranges: S2 reflectance 0-1 after scaling (or 0-10000 raw), S1 dB roughly -30 to 5.
