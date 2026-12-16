"""
Dataset 1, optical: one cloud-free Sentinel-2 image per dry season.

years + season -> windows -> filter images -> mask cloudy pixels -> median -> (T, 7, 256, 256)

Storing every year gives both datasets at once: a before/after pair is 2020 plus any later year,
and the full stack is the multi-temporal version.

Implement the tasks in order. Try them in research/notebooks/dataset-building.ipynb.
"""

import warnings

import ee
import numpy as np

from eudr.io.build_change_dataset import SIZE, Tile
from eudr.io.dataset_config import OpticalConfig
from eudr.io.series import Window
from eudr.io.stac_composite import (
    BAD_SCL,
    S2_BANDS,
    baseline,
    load_on_tile,
    newest_versions,
    tile_items,
)

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CLOUD_BAND = "cs_cdf"  # 0 = cloudy, 1 = clear
BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]  # blue, green, red, NIR, SWIR1, SWIR2
COUNT_BAND = "n_clear"


def season_windows(years: tuple[int, ...], season: tuple[str, str]) -> list[Window]:
    """One (start, end) window per year.

    (2020, 2021), ("06-01", "10-01") -> [("2020-06-01", "2020-10-01"), ("2021-06-01", ...)]

    Edge case: a season like ("11-01", "02-01") ends in the NEXT year.
    """
    return [
        (f"{year}-{season[0]}", f"{year + (1 if season[1] < season[0] else 0)}-{season[1]}")
        for year in years
    ]


def mask_clouds(image: ee.Image, min_clear: float) -> ee.Image:
    """Hide the pixels whose CLOUD_BAND value is below `min_clear`.

    The image already carries CLOUD_BAND (task 3 attaches it).
    API: image.select(...), .gte(...), image.updateMask(...)
    """
    return image.updateMask(image.select(CLOUD_BAND).gte(min_clear))


def optical_collection(
    region: ee.Geometry, start: str, end: str, cfg: OpticalConfig
) -> ee.ImageCollection:
    """The usable Sentinel-2 images: right place, right dates, clouds masked.

    Steps: filter by region and dates; drop images above cfg.max_scene_cloud (property
    CLOUDY_PIXEL_PERCENTAGE); attach CLOUD_BAND; mask clouds in every image; keep only BANDS.
    API: .filterBounds, .filterDate, ee.Filter.lte, .linkCollection(clouds, [band]), .map

    Think about: why filter twice, once per image and once per pixel?
    """
    return (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", cfg.max_scene_cloud))
        .linkCollection(CLOUD_COLLECTION, [CLOUD_BAND])
        .map(lambda img: mask_clouds(img, cfg.min_clear))
        .select(BANDS)
    )


def observation_day(image: ee.Image) -> ee.Image:
    """The acquisition day as a pixel value, keeping the cloud mask of `image`.

    Neighbouring Sentinel-2 granules overlap, so one satellite pass can give two images of the same
    pixel. Both carry the same day, so counting distinct days counts that pass once.
    """
    day = image.date().difference(ee.Date("2015-01-01"), "day").floor()
    return ee.Image.constant(day).toInt().updateMask(image.select(BANDS[0]).mask()).rename("day")


def optical_composite(region: ee.Geometry, start: str, end: str, cfg: OpticalConfig) -> ee.Image:
    """Reduce the collection to one image: BANDS (median) + COUNT_BAND.

    COUNT_BAND says on how many different days each pixel was seen clear. A median of 1 image is
    far less trustworthy than a median of 15, and you cannot tell them apart without it.
    API: .median(), .count(), .rename(...), .addBands(...)

    Think about: why a median and not a mean?
    """
    collection = optical_collection(region, start, end, cfg)
    n_clear = collection.map(observation_day).reduce(ee.Reducer.countDistinct())
    return collection.median().addBands(n_clear.rename(COUNT_BAND).unmask(0))


def stac_optical_fetch(tile: Tile, start: str, end: str, cfg: OpticalConfig) -> np.ndarray:
    """Same output as ee_fetcher(optical_composite), from Planetary Computer, without an account.

    Returns (7, 256, 256): BANDS (median, reflectance x 10000) + COUNT_BAND. NaN where missing.
    Clouds come from the SCL class map, so cfg.min_clear (a Cloud Score+ value) is not used.
    """
    query = {"eo:cloud_cover": {"lte": cfg.max_scene_cloud}}
    items = newest_versions(tile_items("sentinel-2-l2a", tile, start, end, query))
    images, days = [], []
    # Since processing version 4.00 ESA adds 1000 to every value, so load both kinds separately.
    for offset in (0, 1000):
        group = [item for item in items if (baseline(item) >= 4) == (offset == 1000)]
        if not group:
            continue
        ds = load_on_tile(
            group,
            tile,
            [*S2_BANDS, "SCL"],
            groupby="id",
            nodata=0,
            resampling={"SCL": "nearest", "*": "bilinear"},
        )
        clear = ~ds.SCL.isin(BAD_SCL)
        bands = [ds[b].where(clear & (ds[b] > 0)).values - offset for b in S2_BANDS]
        images.append(np.stack(bands, axis=1))  # (time, band, y, x)
        days.append(ds.time.values.astype("datetime64[D]"))

    if not images:
        return np.concatenate(
            [np.full((len(BANDS), SIZE, SIZE), np.nan), np.zeros((1, SIZE, SIZE))]
        )
    series = np.concatenate(images)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a pixel that is never clear stays NaN
        median = np.nanmedian(series, axis=0)
    clear, day = np.isfinite(series[:, 0]), np.concatenate(days)
    # Overlapping granules of one pass share a day: count the day once.
    n_clear = sum(clear[day == d].any(axis=0).astype(int) for d in np.unique(day))
    return np.concatenate([median, n_clear[None]])
