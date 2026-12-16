"""PRODES polygons + 2020 forest mask -> pixel labels (0 forest, 1 cleared, 255 ignore)."""

import numpy as np
from rasterio.features import rasterize
from scipy.ndimage import binary_dilation, binary_erosion

IGNORE = 255


def burn(geoms, shape, transform):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, bool)
    return rasterize(
        geoms, out_shape=shape, transform=transform, fill=0, default_value=1, dtype="uint8"
    ).astype(bool)


def make_label(prodes, forest2020, shape, transform, target_year, edge_px=2):
    """prodes: GeoDataFrame in the raster CRS with an integer 'year' column."""
    year = prodes["year"].astype(int)
    new = burn(prodes[(year >= 2022) & (year <= target_year)].geometry, shape, transform)
    # PRODES 2021 runs Aug 2020 to Jul 2021, so it straddles the EUDR cut-off.
    unsure = burn(prodes[(year <= 2021) | (year > target_year)].geometry, shape, transform)

    label = np.zeros(shape, np.uint8)
    label[~forest2020] = IGNORE
    label[unsure] = IGNORE
    label[new & forest2020] = 1
    if edge_px and new.any():
        edge = binary_dilation(new, iterations=edge_px) & ~binary_erosion(new, iterations=edge_px)
        label[edge] = IGNORE
    return label
