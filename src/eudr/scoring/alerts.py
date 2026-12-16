"""Turn two consecutive probability maps into alerts on supplier plots (EUDR)."""

import geopandas as gpd
from rasterio.features import shapes
from shapely.geometry import shape


def alerts(prev_prob, prob, plots, transform, threshold=0.5, min_ha=0.5):
    """plots: GeoDataFrame of supplier plots, in the raster's metric CRS."""
    mask = ((prev_prob > threshold) & (prob > threshold)).astype("uint8")
    polys = [shape(g) for g, v in shapes(mask, mask=mask.astype(bool), transform=transform)]
    found = gpd.GeoDataFrame(geometry=polys, crs=plots.crs)
    found = found[found.area >= min_ha * 10_000]
    hits = gpd.overlay(plots, found, how="intersection")
    hits["cleared_ha"] = hits.area / 10_000
    return hits
