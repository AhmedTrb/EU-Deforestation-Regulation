"""Find and read Sentinel-1/2 images on a tile, from Planetary Computer (STAC). Needs internet."""

from datetime import date, timedelta

import odc.stac
import planetary_computer
import pystac_client
from odc.geo.geobox import GeoBox

from eudr.io.build_change_dataset import SIZE, Tile

URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
BAD_SCL = [0, 1, 3, 8, 9, 10, 11]  # nodata, defective, shadow, cloud, cirrus, snow


def find(collection, bbox, dates, **kw):
    cat = pystac_client.Client.open(URL, modifier=planetary_computer.sign_inplace)
    return list(cat.search(collections=[collection], bbox=bbox, datetime=dates, **kw).items())


def tile_items(collection: str, tile: Tile, start: str, end: str, query: dict) -> list:
    """Catalogue entries over a tile. `end` is exclusive like in Earth Engine; may be empty."""
    last_day = date.fromisoformat(end) - timedelta(days=1)  # STAC includes the end day
    return find(collection, tile.bbox, f"{start}/{last_day}", query=query)


def load_on_tile(items: list, tile: Tile, bands: list[str], **kw):
    """Read only the tile's 256 x 256 pixels of each image, on exactly the tile's grid."""
    grid = GeoBox((SIZE, SIZE), tile.transform, f"EPSG:{tile.epsg}")
    return odc.stac.load(items, bands=bands, geobox=grid, pool=8, **kw)


def baseline(item) -> float:
    """ESA processing version of a Sentinel-2 image."""
    return float(item.properties["s2:processing_baseline"])


def newest_versions(items: list) -> list:
    """Keep one entry per image: ESA reprocessed some, and the catalogue lists both versions."""
    best = {}
    for item in sorted(items, key=baseline):
        best[item.datetime, item.properties["s2:mgrs_tile"]] = item
    return list(best.values())
