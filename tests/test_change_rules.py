import geopandas as gpd
import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import box

from eudr.labels.change_mask import IGNORE, make_label
from eudr.scoring.alerts import alerts

T = from_origin(0, 1280, 10, 10)


def prodes():
    return gpd.GeoDataFrame(
        {"year": [2019, 2021, 2023]},
        crs="EPSG:32722",
        geometry=[box(0, 0, 200, 200), box(300, 0, 500, 200), box(600, 600, 900, 900)],
    )


def test_label_rules():
    forest = np.ones((128, 128), bool)
    y = make_label(prodes(), forest, (128, 128), T, 2024, edge_px=0)
    assert y[127, 5] == IGNORE and y[127, 35] == IGNORE  # old and straddling clearing
    assert y[50, 70] == 1 and y[0, 0] == 0


def test_alert_needs_two_dates():
    p = np.zeros((128, 128))
    p[38:68, 60:90] = 0.9
    plots = gpd.GeoDataFrame({"plot_id": ["A"]}, geometry=[box(0, 0, 1280, 1280)], crs="EPSG:32722")
    assert len(alerts(np.zeros_like(p), p, plots, T)) == 0
    assert round(alerts(p, p, plots, T).cleared_ha.sum()) == 9
