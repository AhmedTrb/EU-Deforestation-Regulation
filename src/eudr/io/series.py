"""
Shared by both builders: turn a list of time windows into one (time, band, y, x) array.

windows  ->  one image per window  ->  download each  ->  stack

A "fetch" function downloads ONE window of ONE tile. Earth Engine and STAC each get their own
fetch function with the same inputs and output, so `build_stack` works with either.
"""

from collections.abc import Callable
from typing import Any

import ee
import numpy as np

from eudr.io.build_change_dataset import NODATA, Tile, download

Window = tuple[str, str]  # (start, end) as ISO dates, end exclusive
Composite = Callable[[ee.Geometry, str, str, Any], ee.Image]
Fetch = Callable[[Tile, str, str, Any], np.ndarray]


def ee_fetcher(composite: Composite) -> Fetch:
    """Given. Wrap a composite function so that it returns numpy, with NaN for missing pixels."""

    def fetch(tile: Tile, start: str, end: str, cfg: Any) -> np.ndarray:
        region = ee.Geometry.Rectangle(list(tile.bbox))
        data = download(composite(region, start, end, cfg), tile)
        return np.where(data == NODATA, np.nan, data)

    return fetch


def build_stack(tile: Tile, windows: list[Window], cfg: Any, fetch: Fetch) -> np.ndarray:
    """Fetch every window and stack them in time order.

    Returns a float32 array of shape (len(windows), band, y, x).

    Think about: which axis is new, and what would go wrong later if one window came back with
    a different number of bands? Raise ValueError if `windows` is empty.
    """
    if not windows:
        raise ValueError("windows cannot be empty")

    images = []
    for start, end in windows:
        data = fetch(tile, start, end, cfg)
        if data.ndim != 3:
            raise ValueError(f"Expected 3D array for {start}..{end}, got shape {data.shape}")
        images.append(data)
    # np.stack refuses images of different shapes; assigning into an array could broadcast them.
    return np.stack(images).astype("float32")
