"""Cumulative PRODES labels: what had been cleared up to a given year.

One raster per tile, `clear_year`, holds the first year each pixel was mapped as cleared:
    0 = never, 2007 = in or before 2007, 2008..2025 = that PRODES year.
The mask of any year follows from it, and so does "cleared between two years".

JRC forest 2020 is deliberately NOT used here. It is a separate baseline, and labels built from it
could not be used to judge it.
"""

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from scipy.ndimage import binary_dilation, binary_erosion

from eudr.io.build_change_dataset import SIZE, TILE_M, Tile
from eudr.labels.change_mask import IGNORE

OLDEST = 2007  # the raster groups everything up to 2007 into its first classes
OUTSIDE = 255  # raster nodata: outside Brazil


def codes_to_years(codes: np.ndarray) -> np.ndarray:
    """PRODES raster classes -> clearing year, for what the yearly polygons do not contain.

    0..7   dYYYY, cleared up to 2007       -> 2007
    50..65 rYYYY, residue found in YYYY    -> 2010..2025
    others                                 -> 0 (8..25 come from the sharper polygons)
    """
    codes = codes.astype(np.int16)
    residue = (codes >= 50) & (codes <= 65)
    return np.select([codes <= 7, residue], [OLDEST, codes + 1960], default=0).astype(np.int16)


def read_old_clearing(raster, tile: Tile) -> np.ndarray:
    """The PRODES raster (30 m, degrees) on the tile's 10 m UTM grid. Nearest: these are classes."""
    with (
        rasterio.open(raster) as source,
        WarpedVRT(
            source,
            crs=f"EPSG:{tile.epsg}",
            transform=tile.transform,
            width=SIZE,
            height=SIZE,
            resampling=Resampling.nearest,
        ) as aligned,
    ):
        codes = aligned.read(1)
    if (codes == OUTSIDE).any():
        raise ValueError(f"tile {tile.id} is partly outside the PRODES map")
    return codes_to_years(codes)


def clear_year(tile: Tile, prodes, old: np.ndarray) -> np.ndarray:
    """First clearing year per pixel. `prodes`: yearly polygons in the tile's CRS."""
    near = prodes.cx[tile.x0 : tile.x0 + TILE_M, tile.y0 - TILE_M : tile.y0]
    # Later shapes overwrite earlier ones, so burn the oldest year last: it must win.
    near = near.assign(year=near["year"].astype(int)).sort_values("year", ascending=False)
    if near.empty:
        return old.copy()
    burned = rasterize(
        zip(near.geometry, near["year"], strict=True),
        out_shape=old.shape,
        transform=tile.transform,
        fill=0,
        dtype="int16",
    )
    never = np.iinfo(np.int16).max
    first = np.minimum(np.where(burned > 0, burned, never), np.where(old > 0, old, never))
    return np.where(first == never, 0, first).astype(np.int16)


def cumulative_mask(years: np.ndarray, year: int, edge_px: int = 1) -> np.ndarray:
    """0 = not cleared up to `year`, 1 = cleared in `year` or any year before, 255 = ignore.

    Ignored, because the image and PRODES can honestly disagree there:
    - pixels cleared in year + 1: PRODES year N + 1 starts in August N, while the optical image
      runs to September N, so some of these clearings are already visible;
    - `edge_px` pixels on each side of an outline, where position errors and mixed pixels dominate.
    """
    cleared = (years > 0) & (years <= year)
    label = cleared.astype(np.uint8)
    if edge_px and cleared.any():
        grown = binary_dilation(cleared, iterations=edge_px)
        shrunk = binary_erosion(cleared, iterations=edge_px, border_value=1)
        label[grown & ~shrunk] = IGNORE
    label[years == year + 1] = IGNORE
    return label
