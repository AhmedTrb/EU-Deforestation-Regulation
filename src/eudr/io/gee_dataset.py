"""Build 2020 vs 2025 change chips from Earth Engine.

python -m eudr.io.gee_dataset --n 20     (project: --project, else env EE_PROJECT)
Writes data/chips/gee/{train,val,test}/*.npz with x = (16, 256, 256), y = (256, 256).
"""

import argparse
import hashlib
import math
import os
from pathlib import Path

import ee
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

SIZE, RES, IGNORE, NODATA = 256, 10, 255, -9999
AOI = [-52.6, -7.2, -51.4, -6.0]  # pilot: Sao Felix do Xingu, Para
BEFORE = ("2020-06-01", "2020-10-01")
AFTER = ("2025-07-01", "2025-10-01")
S2 = ["B2", "B3", "B4", "B8", "B11", "B12"]
S1 = ["VV", "VH"]


def forest2020():
    return ee.Image("JRC/GFC2020/V4").select("Map").unmask(0).eq(1)


def lossyear():
    return ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("lossyear").unmask(0)


def composite(region, dates):
    clouds = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(*dates)
        .linkCollection(clouds, ["cs_cdf"])
        .map(lambda i: i.updateMask(i.select("cs_cdf").gte(0.6)))
        .select(S2)
        .median()
    )
    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(*dates)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(S1)
        .map(lambda i: ee.Image(10).pow(i.divide(10)))  # dB -> linear power
        .median()
        .log10()
        .multiply(10)
    )  # back to dB
    return s2.addBands(s1)


def centres(n, seed=42):
    """Half the chip centres on post-2020 loss, half on stable forest."""
    ly, forest = lossyear(), forest2020()
    cls = (
        ee.Image(0)
        .where(forest.And(ly.eq(0)), 1)
        .where(forest.And(ly.gte(21)), 2)
        .rename("cls")
        .selfMask()
    )
    fc = cls.stratifiedSample(
        numPoints=0,
        classBand="cls",
        region=ee.Geometry.Rectangle(AOI),
        scale=30,
        classValues=[1, 2],
        classPoints=[n // 2, n - n // 2],
        seed=seed,
        geometries=True,
        tileScale=8,
    )
    return [f["geometry"]["coordinates"] for f in fc.getInfo()["features"]]


def split_of(lon, lat, block=0.25):
    """Whole geographic blocks go to one split, so neighbours do not leak."""
    key = f"{math.floor(lon / block)}_{math.floor(lat / block)}"
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 10
    return "train" if h < 7 else "val" if h < 8 else "test"


def fetch(lon, lat):
    crs = f"EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1}"
    x, y = ee.Geometry.Point([lon, lat]).transform(crs, 1).coordinates().getInfo()
    x0 = round(x / RES) * RES - SIZE // 2 * RES
    y0 = round(y / RES) * RES + SIZE // 2 * RES
    region = ee.Geometry.Point([lon, lat]).buffer(SIZE * RES)
    img = (
        composite(region, BEFORE)
        .rename([f"b_{b}" for b in S2 + S1])
        .addBands(composite(region, AFTER).rename([f"a_{b}" for b in S2 + S1]))
        .addBands(forest2020().rename("forest"))
        .addBands(lossyear().rename("loss"))
        .toFloat()
        .unmask(NODATA)
    )
    arr = ee.data.computePixels(
        {
            "expression": img,
            "fileFormat": "NUMPY_NDARRAY",
            "grid": {
                "dimensions": {"width": SIZE, "height": SIZE},
                "crsCode": crs,
                "affineTransform": {
                    "scaleX": RES,
                    "shearX": 0,
                    "translateX": x0,
                    "shearY": 0,
                    "scaleY": -RES,
                    "translateY": y0,
                },
            },
        }
    )
    return np.stack([arr[n] for n in arr.dtype.names]).astype("float32"), crs, (x0, y0)


def to_chip(stack):
    """18 bands (8 before, 8 after, forest, loss year) -> model input and label."""
    img, forest, loss = stack[:16], stack[16] == 1, stack[17]
    bad = (img == NODATA).any(0)
    x = np.empty_like(img)
    for start in (0, 8):
        x[start : start + 6] = np.clip(img[start : start + 6] / 10000 / 0.5, 0, 1)
        x[start + 6 : start + 8] = np.clip((img[start + 6 : start + 8] + 30) / 30, 0, 1)
    x[:, bad] = 0

    new = forest & (loss >= 21)
    y = new.astype(np.uint8)
    if new.any():
        edge = binary_dilation(new, iterations=2) & ~binary_erosion(new, iterations=2)
        y[edge] = IGNORE
    y[~forest | ((loss > 0) & (loss < 21)) | bad] = IGNORE
    return x, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--project",
        default=os.environ.get("GEE_PROJECT_NAME")
        or os.environ.get("GEE_PROJECT_ID")
        or os.environ.get("GEE_PROJECT_NUMBER"),
    )
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--out", default="data/chips/gee")
    a = p.parse_args()
    if not a.project:
        p.error("pass --project or set GEE_PROJECT_NAME or GEE_PROJECT_ID or GEE_PROJECT_NUMBER")
    ee.Initialize(project=a.project, opt_url="https://earthengine-highvolume.googleapis.com")
    for i, (lon, lat) in enumerate(centres(a.n)):
        folder = Path(a.out) / split_of(lon, lat)
        folder.mkdir(parents=True, exist_ok=True)
        stack, crs, origin = fetch(lon, lat)
        x, y = to_chip(stack)
        valid = float((y != IGNORE).mean())
        if valid < 0.3:
            continue
        np.savez_compressed(folder / f"{lon:.4f}_{lat:.4f}.npz", x=x, y=y, crs=crs, origin=origin)
        print(i, folder.name, f"valid={valid:.0%} cleared={(y == 1).mean():.1%}")


if __name__ == "__main__":
    main()
