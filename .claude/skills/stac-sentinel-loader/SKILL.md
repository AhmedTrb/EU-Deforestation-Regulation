---
name: stac-sentinel-loader
description: How to search and load Sentinel-1 and Sentinel-2 data from the Microsoft Planetary Computer STAC API for a plot or AOI. Use when writing or debugging src/eudr/io loaders or fetching imagery.
---

# Loading Sentinel-1 / Sentinel-2 via STAC

## Endpoints and collections
- STAC: `https://planetarycomputer.microsoft.com/api/stac/v1`, open with
  `modifier=planetary_computer.sign_inplace` (no account needed for the collections below).
- Sentinel-2: `sentinel-2-l2a`. Bands used: B02, B03, B04, B08, B11, B12, SCL.
- Sentinel-1 default: `sentinel-1-grd` (bands `vv`, `vh`). Not terrain-corrected; fine for
  flat lowland AOIs. Filter `sar:instrument_mode = IW`.
- Sentinel-1 RTC: `sentinel-1-rtc` is terrain-corrected but requires a Planetary Computer
  account token (PC_SDK_SUBSCRIPTION_KEY). Use only if the human has set it.
- Fallback provider if PC is down: Copernicus Data Space STAC (needs free account).

## Steps
1. Read AOI/plot geometry, compute `bbox_4326` (plot bbox + 200 m buffer) and UTM crs.
2. Search with `bbox`, `datetime`, and for S2 `query={"eo:cloud_cover": {"lt": 80}}`.
3. ALWAYS inspect one returned item first: `item.assets.keys()` and properties, to confirm
   band names and orbit metadata (`sat:orbit_state`). Do not guess names.
4. Load with `odc.stac.load(items, bands=[...], bbox=bbox_4326, crs=crs, resolution=10,
   chunks={}, groupby="solar_day")`.
5. S1: split by `sat:orbit_state` (ascending/descending) before compositing.
6. Apply masks per `geo-data-conventions`, compute monthly composites, cache.

## Common failures
- 403 / expired URL: items were signed too long ago; re-sign or re-search.
- Empty search: bbox in wrong order (must be minx, miny, maxx, maxy in lon/lat).
- Huge memory: forgot `chunks={}` or loaded a full tile instead of the buffered bbox.
- Kaggle: notebook internet must be ON.
