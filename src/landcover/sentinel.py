"""Sentinel-2 yearly composite for the study area (open data, read straight from cloud-optimised files).

For every reasonably clear scene of the year only the window over the area is read. Per 10 m pixel the
time series is reduced to a few numbers that describe what the surface does over a year:
- NDVI low / median / high: never green (paved, water), always green (grassland, forest),
  green part of the year (arable land);
- MNDWI median / high: open water (uses short-wave infrared, which an aerial camera does not have).
Scenes come from the Earth Search STAC catalogue; source data: Copernicus Sentinel-2 L2A.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.errors import RasterioError
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

from .config import Config

STAC = "https://earth-search.aws.element84.com/v1/search"
BANDS = ("green", "red", "nir", "swir16", "scl")
BAD_SCL = (0, 1, 3, 8, 9, 10, 11)        # no data, saturated, cloud shadow, clouds, cirrus, snow
LAYERS = ("ndvi_p10", "ndvi_median", "ndvi_p90", "mndwi_median", "mndwi_p90", "clear_count")


def utm_epsg(cfg: Config) -> int:
    """EPSG code of the UTM zone (north) under the middle of the area: the grid most scenes there come on."""
    n0, e0, n1, e1 = cfg.bbox
    lon, _ = Transformer.from_crs(2180, 4326, always_xy=True).transform((e0 + e1) / 2, (n0 + n1) / 2)
    return 32600 + int((lon + 180) // 6) + 1


def composite_path(cfg: Config) -> Path | None:
    return cfg.data_dir / "raw" / f"sentinel2_{cfg.sentinel_year}" / "composite.tif" if cfg.sentinel_year else None


def _search(cfg: Config, lonlat: tuple[float, float, float, float]) -> list[dict]:
    body = {
        "collections": ["sentinel-2-l2a"], "bbox": list(lonlat), "limit": 200,
        "datetime": f"{cfg.sentinel_year}-01-01T00:00:00Z/{cfg.sentinel_year}-12-31T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": cfg.sentinel_max_cloud}},
    }
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)["features"]


def build_composite(cfg: Config) -> Path | None:
    target = composite_path(cfg)
    if target is None:
        return None
    if target.exists():
        print(f"Sentinel-2 composite already present: {target}")
        return target
    n0, e0, n1, e1 = cfg.bbox
    utm = utm_epsg(cfg)
    to_utm = Transformer.from_crs(2180, utm, always_xy=True)
    xs, ys = to_utm.transform([e0, e0, e1, e1], [n0, n1, n0, n1])
    left, right = np.floor(min(xs) / 10) * 10 - 100, np.ceil(max(xs) / 10) * 10 + 100
    bottom, top = np.floor(min(ys) / 10) * 10 - 100, np.ceil(max(ys) / 10) * 10 + 100
    shape = (int((top - bottom) / 10), int((right - left) / 10))
    lon, lat = Transformer.from_crs(utm, 4326, always_xy=True).transform([left, right], [bottom, top])
    scenes = _search(cfg, (lon[0], lat[0], lon[1], lat[1]))
    print(f"{len(scenes)} Sentinel-2 scenes of {cfg.sentinel_year} under {cfg.sentinel_max_cloud}% cloud", flush=True)

    ndvi_stack, mndwi_stack = [], []
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="3"):
        for scene in sorted(scenes, key=lambda s: s["properties"]["datetime"]):
            bands = {}
            try:
                for name in BANDS:
                    with rasterio.open(scene["assets"][name]["href"]) as src:
                        if src.crs.to_epsg() != utm:
                            raise ValueError("scene is on another UTM grid")
                        window = from_bounds(left, bottom, right, top, src.transform)
                        resampling = Resampling.nearest if name == "scl" else Resampling.bilinear
                        bands[name] = src.read(1, window=window, out_shape=shape, resampling=resampling, boundless=True).astype(np.float32)
            except (RasterioError, OSError, ValueError, KeyError) as error:   # one bad scene must not stop the rest
                print(f"  skipped {scene['id']}: {error}", flush=True)
                continue
            # newer processing baselines store reflectance with +1000 added; the catalogue says whether it was removed
            offset = 0.0 if scene["properties"].get("earthsearch:boa_offset_applied", False) else 1000.0
            baseline = float(scene["properties"].get("s2:processing_baseline", "0") or 0)
            if baseline < 4.0:
                offset = 0.0
            green, red, nir, swir = (np.maximum(bands[b] - offset, 1.0) for b in ("green", "red", "nir", "swir16"))
            clear = ~np.isin(bands["scl"], BAD_SCL) & (bands["red"] > 0)
            if clear.mean() < 0.3:                   # mostly cloud over the area itself
                continue
            ndvi_stack.append(np.where(clear, (nir - red) / (nir + red), np.nan))
            mndwi_stack.append(np.where(clear, (green - swir) / (green + swir), np.nan))
            print(f"  {scene['properties']['datetime'][:10]} clear over the area: {100 * clear.mean():.0f}%", flush=True)
    if len(ndvi_stack) < 5:
        raise SystemExit("Too few clear Sentinel-2 scenes for a composite")
    ndvi, mndwi = np.stack(ndvi_stack), np.stack(mndwi_stack)
    with np.errstate(all="ignore"):
        layers = np.stack([
            np.nanpercentile(ndvi, 10, axis=0), np.nanmedian(ndvi, axis=0), np.nanpercentile(ndvi, 90, axis=0),
            np.nanmedian(mndwi, axis=0), np.nanpercentile(mndwi, 90, axis=0), np.isfinite(ndvi).sum(axis=0),
        ]).astype(np.float32)
    target.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(target, "w", driver="GTiff", height=shape[0], width=shape[1], count=len(LAYERS), dtype="float32",
                       crs=f"EPSG:{utm}", transform=from_origin(left, top, 10, 10), compress="deflate") as dst:
        dst.write(layers)
        for i, name in enumerate(LAYERS, start=1):
            dst.set_band_description(i, name)
    print(f"composite of {len(ndvi_stack)} scenes written to {target}")
    return target


def sentinel_features(x: np.ndarray, y: np.ndarray, path: Path | None) -> dict[str, np.ndarray]:
    """Composite values at each point (nearest 10 m pixel); NaN when there is no composite."""
    names = [f"s2_{name}" for name in LAYERS[:-1]]
    out = {name: np.full(len(x), np.nan, dtype=np.float32) for name in names}
    if path is None or not path.exists() or not len(x):
        return out
    with rasterio.open(path) as src:
        data = src.read()
        ux, uy = Transformer.from_crs(2180, src.crs, always_xy=True).transform(x, y)   # the composite's own UTM zone
        cols = ((ux - src.transform.c) / src.transform.a).astype(np.int64)
        rows = ((uy - src.transform.f) / src.transform.e).astype(np.int64)
    ok = (rows >= 0) & (rows < data.shape[1]) & (cols >= 0) & (cols < data.shape[2])
    for i, name in enumerate(names):
        out[name][ok] = data[i][rows[ok], cols[ok]]
    return out
