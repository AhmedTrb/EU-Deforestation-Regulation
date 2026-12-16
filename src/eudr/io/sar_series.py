"""Dataset 2, radar: a regular Sentinel-1 time series, one image per time step.

    start..end -> monthly windows -> filter images -> mean in linear power -> dB -> (T, 3, 256, 256)

Radar sees through clouds, so there is no season and no cloud mask. The traps are different:
orbit direction, averaging decibels, and months without any image.

Do the optical tasks (1-5) first; `build_stack` is shared.
"""

import ee
import numpy as np
import pandas as pd

from eudr.io.build_change_dataset import SIZE, Tile
from eudr.io.dataset_config import SarConfig
from eudr.io.series import Window
from eudr.io.stac_composite import load_on_tile, tile_items

S1_COLLECTION = "COPERNICUS/S1_GRD"  # values are already in dB
POLARISATIONS = ["VV", "VH"]
COUNT_BAND = "n_images"


def time_windows(start: str, end: str, step_months: int) -> list[Window]:
    """Cut [start, end) into steps of `step_months` months, with no gap or overlap.

    ("2020-11-01", "2021-02-01"), 1 -> [("2020-11-01", "2020-12-01"), ("2020-12-01",
    "2021-01-01"), ("2021-01-01", "2021-02-01")]

    The last window must never go past `end`. Hint: pd.date_range or pd.DateOffset(months=...).
    """
    step, last = pd.DateOffset(months=step_months), pd.Timestamp(end)
    starts = pd.date_range(start, end, freq=step, inclusive="left")
    return [(f"{s:%Y-%m-%d}", f"{min(s + step, last):%Y-%m-%d}") for s in starts]


def power_to_db(power: np.ndarray) -> np.ndarray:
    """dB = 10 * log10(power). Zero and negative power become NaN, not -inf.

    A numpy warm-up for task 9, and the STAC route needs it because its values are linear.
    """
    power = np.asarray(power, dtype=float)
    return 10 * np.log10(np.where(power > 0, power, np.nan))


def sar_collection(region: ee.Geometry, start: str, end: str, cfg: SarConfig) -> ee.ImageCollection:
    """The usable Sentinel-1 images, keeping only POLARISATIONS.

    Filter on: region, dates, instrumentMode == "IW", "VH" present in
    transmitterReceiverPolarisation, orbitProperties_pass == cfg.orbit.
    API: ee.Filter.eq, ee.Filter.listContains

    Think about: the same forest looks different from the two orbit directions. What would a
    series that mixes them look like to a change detector?
    """
    return (
        ee.ImageCollection(S1_COLLECTION)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("orbitProperties_pass", cfg.orbit))
        .select(POLARISATIONS)
    )


def sar_composite(region: ee.Geometry, start: str, end: str, cfg: SarConfig) -> ee.Image:
    """One image for the window: VV, VH (mean, in dB) + COUNT_BAND.

    1. dB is a logarithm, so averaging dB is not averaging power. Convert to linear power,
       take the mean, convert back. API: ee.Image(10).pow(...), .mean(), .log10()
    2. Some months have NO image. The mean of an empty collection is an image with no bands, and
       the download fails. Find a way to always return three bands, masked when there is no data.
       Hint: ee.Image.constant([...]).rename(...).updateMask(0) and collection.merge(...)

    COUNT_BAND is the number of images behind each pixel.
    """
    collection = sar_collection(region, start, end, cfg)
    power = collection.map(
        lambda img: ee.Image(10).pow(img.divide(10)).rename(POLARISATIONS).toDouble()
    )
    # A fully masked image adds nothing to the mean or the count, but guarantees that the bands
    # exist in a month without images. It must be merged BEFORE reducing.
    placeholder = ee.Image.constant([0, 0]).rename(POLARISATIONS).toDouble().updateMask(0)
    power = power.merge(ee.ImageCollection([placeholder]))
    mean_db = power.mean().log10().multiply(10)
    n_images = power.select(POLARISATIONS[0]).count().rename(COUNT_BAND).unmask(0)
    return mean_db.addBands(n_images)


def stac_sar_fetch(tile: Tile, start: str, end: str, cfg: SarConfig) -> np.ndarray:
    """Same output as ee_fetcher(sar_composite), from Planetary Computer, without an account.

    Returns (3, 256, 256): VV, VH (mean, in dB) + COUNT_BAND. NaN where there is no image.
    Uses the terrain-corrected "sentinel-1-rtc", whose values differ from Earth Engine's:
    never mix the two sources in one training set.
    """
    query = {
        "sat:orbit_state": {"eq": cfg.orbit.lower()},
        "sar:instrument_mode": {"eq": "IW"},
    }
    items = tile_items("sentinel-1-rtc", tile, start, end, query)
    items = [item for item in items if {"vv", "vh"} <= item.assets.keys()]
    if not items:
        return np.concatenate([np.full((2, SIZE, SIZE), np.nan), np.zeros((1, SIZE, SIZE))])

    # One pass can be cut into several files; "solar_day" joins them into one image.
    ds = load_on_tile(items, tile, ["vv", "vh"], groupby="solar_day")
    power = np.stack([ds[b].where(ds[b] > 0).values for b in ("vv", "vh")], axis=1)
    n_images = np.isfinite(power).all(axis=1).sum(axis=0)
    total = np.nansum(power, axis=0)
    mean = np.divide(total, n_images, out=np.zeros_like(total), where=n_images > 0)
    return np.concatenate([power_to_db(mean), n_images[None]])  # power 0 becomes NaN
