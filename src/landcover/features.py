"""Features describing every point of the cloud.

Three groups:
- per point: height above ground, intensity, return number and number of returns;
- geometric, from the k nearest neighbours in 3D (eigenvalues of the covariance matrix,
  Weinmann et al. 2015): is the neighbourhood flat (roof, ground), linear (wire, edge)
  or scattered (tree crown);
- contextual, from 1 m and 4 m grids: how many points, how high the cover reaches, what share
  of pulses gave multiple returns and what share reached the ground (a tree lets pulses through,
  a roof does not);
- voids: water absorbs the beam, so it shows up mostly as cells WITHOUT returns. For every point:
  the share of empty cells around it and the distance to the nearest empty patch.
RGB features are a separate group because colour in GUGiK data comes from photos, not the scanner.
NIR features come from an optional colour-infrared orthophoto (bands: near infrared, red, green).
S2 features come from an optional Sentinel-2 yearly composite (10 m pixels; see sentinel.py).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

from .cloud import Cloud
from .ground import Grid
from .sentinel import sentinel_features

POINT = ["hag", "intensity", "return_number", "num_returns", "rel_return"]
GEOMETRY = ["linearity", "planarity", "sphericity", "curvature", "verticality", "knn_radius", "knn_zstd"]
CELL1 = ["n1", "hag_max1", "int_mean1", "int_range1", "multi1", "ground1"]
CELL4 = ["n4", "hag_max4", "hag_mean4", "hag_std4", "int_mean4", "multi4", "ground4"]
RELATIVE = ["int_rel", "depth_below_top", "dem_slope", "dem_rel"]
VOID = ["void_frac", "void_dist"]
RGB = ["red", "green", "blue", "exg", "brightness"]
NIR = ["nir", "ndvi", "ndwi"]
S2 = ["s2_ndvi_p10", "s2_ndvi_median", "s2_ndvi_p90", "s2_mndwi_median", "s2_mndwi_p90"]

FEATURE_SETS: dict[str, list[str]] = {
    "lidar": POINT + GEOMETRY + CELL1 + CELL4 + RELATIVE + VOID,
    "lidar+rgb": POINT + GEOMETRY + CELL1 + CELL4 + RELATIVE + VOID + RGB,
    "lidar+nir": POINT + GEOMETRY + CELL1 + CELL4 + RELATIVE + VOID + NIR,
    "lidar+nir+s2": POINT + GEOMETRY + CELL1 + CELL4 + RELATIVE + VOID + NIR + S2,
    "lidar+rgb+s2": POINT + GEOMETRY + CELL1 + CELL4 + RELATIVE + VOID + RGB + S2,
}
ALL = FEATURE_SETS["lidar+rgb"] + NIR + S2


class CellStats:
    """Per-cell statistics computed by sorting (faster than ufunc.at)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, x0: float, y0: float, cell: float) -> None:
        cols = ((x - x0) / cell).astype(np.int64)
        rows = ((y - y0) / cell).astype(np.int64)
        self.flat = rows * (int(cols.max()) + 1) + cols
        self.order = np.argsort(self.flat, kind="stable")
        sorted_flat = self.flat[self.order]
        self.starts = np.flatnonzero(np.r_[True, sorted_flat[1:] != sorted_flat[:-1]])
        self.counts = np.diff(np.r_[self.starts, len(sorted_flat)])
        # group number of every point (in the original order)
        group_sorted = np.repeat(np.arange(len(self.starts)), self.counts)
        self.group = np.empty(len(x), dtype=np.int64)
        self.group[self.order] = group_sorted

    def count(self) -> np.ndarray:
        return self.counts[self.group].astype(np.float32)

    def reduce(self, values: np.ndarray, ufunc: np.ufunc) -> np.ndarray:
        return ufunc.reduceat(values[self.order], self.starts)[self.group]

    def mean(self, values: np.ndarray) -> np.ndarray:
        sums = np.add.reduceat(values[self.order].astype(np.float64), self.starts)
        return (sums / self.counts)[self.group]

    def std(self, values: np.ndarray) -> np.ndarray:
        v = values.astype(np.float64)
        mean = self.mean(v)
        return np.sqrt(np.maximum(self.mean((v - mean) ** 2), 0.0))


def knn_geometry(xyz: np.ndarray, query: np.ndarray, k: int, chunk: int = 400_000) -> dict[str, np.ndarray]:
    tree = cKDTree(xyz)
    n = len(query)
    out = {name: np.empty(n, dtype=np.float32) for name in GEOMETRY}
    xyz32 = xyz.astype(np.float32)
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        dist, idx = tree.query(query[sl], k=k, workers=-1)
        nb = xyz32[idx]                                   # (m, k, 3)
        centred = nb - nb.mean(axis=1, keepdims=True)
        cov = np.einsum("mki,mkj->mij", centred, centred) / k
        evals, evecs = np.linalg.eigh(cov.astype(np.float64))  # ascending: l3 <= l2 <= l1
        l3, l2, l1 = (np.maximum(evals[:, i], 0.0) for i in range(3))
        l1 = np.maximum(l1, 1e-9)
        out["linearity"][sl] = (l1 - l2) / l1
        out["planarity"][sl] = (l2 - l3) / l1
        out["sphericity"][sl] = l3 / l1
        out["curvature"][sl] = l3 / (l1 + l2 + l3)
        out["verticality"][sl] = 1.0 - np.abs(evecs[:, 2, 0])   # z component of the normal
        out["knn_radius"][sl] = dist[:, -1]
        out["knn_zstd"][sl] = centred[:, :, 2].std(axis=1)
    return out


def void_features(cloud: Cloud, valid: np.ndarray, dem: Grid, window: float = 15.0, max_dist: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Per point: share of empty 1 m cells within `window` metres and distance to the nearest empty patch.

    Cells outside the footprint of the tile itself (its convex hull) are "unknown", not empty, so the
    outer edge of the data does not look like water. Single empty cells are ignored (opening 3x3).
    """
    shape = dem.values.shape
    rows, cols = dem.index(cloud.x[valid], cloud.y[valid])
    occupied = np.zeros(shape, dtype=bool)
    occupied[rows, cols] = True
    # footprint of the core tile: convex hull of a thinned set of its points, tested per cell centre
    core_xy = np.column_stack([cloud.x[cloud.core], cloud.y[cloud.core]])[::200]
    hull = ConvexHull(core_xy)
    cy, cx = np.mgrid[0 : shape[0], 0 : shape[1]]
    centres = np.column_stack([dem.x0 + (cx.ravel() + 0.5) * dem.cell, dem.y0 + (cy.ravel() + 0.5) * dem.cell])
    inside = np.all(centres @ hull.equations[:, :2].T + hull.equations[:, 2] <= 0.5, axis=1).reshape(shape)
    empty = ndimage.binary_opening(~occupied & inside, structure=np.ones((3, 3), dtype=bool))
    size = round(window / dem.cell) | 1
    known = ndimage.uniform_filter(inside.astype(np.float32), size=size, mode="constant")
    frac = ndimage.uniform_filter(empty.astype(np.float32), size=size, mode="constant") / np.maximum(known, 1e-6)
    dist = ndimage.distance_transform_edt(~empty) * dem.cell if empty.any() else np.full(shape, max_dist)
    r, c = dem.index(cloud.x, cloud.y)
    return frac[r, c].astype(np.float32), np.minimum(dist[r, c], max_dist).astype(np.float32)


def ortho_features(x: np.ndarray, y: np.ndarray, ortho_dir: Path | None) -> dict[str, np.ndarray]:
    """Near infrared, NDVI and NDWI at each point, read from colour-infrared orthophoto sheets.

    Values are uncalibrated 8-bit numbers from JPEG-compressed files, so the indices are relative, not
    physical reflectance ratios. Points not covered by any sheet get NaN (the classifier handles it).
    """
    nir = np.full(len(x), np.nan, dtype=np.float32)
    red, green = nir.copy(), nir.copy()
    if ortho_dir is not None and len(x):
        logging.getLogger("rasterio").setLevel(logging.ERROR)
        x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
        for path in sorted(ortho_dir.glob("*.tif")):
            with rasterio.open(path) as src:
                b = src.bounds
                if b.right < x0 or b.left > x1 or b.top < y0 or b.bottom > y1:
                    continue
                window = from_bounds(max(b.left, x0), max(b.bottom, y0), min(b.right, x1), min(b.top, y1), src.transform).round_offsets().round_lengths()
                data = src.read((1, 2, 3), window=window)
                transform = src.window_transform(window)
            cols = ((x - transform.c) / transform.a).astype(np.int64)
            rows = ((y - transform.f) / transform.e).astype(np.int64)
            ok = (rows >= 0) & (rows < data.shape[1]) & (cols >= 0) & (cols < data.shape[2]) & np.isnan(nir)
            nir[ok], red[ok], green[ok] = (data[i][rows[ok], cols[ok]] for i in range(3))
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (nir - red) / (nir + red)
        ndwi = (green - nir) / (green + nir)
    return {"nir": nir / 255.0, "ndvi": ndvi, "ndwi": ndwi}


def compute_features(
    cloud: Cloud, hag: np.ndarray, is_ground: np.ndarray, valid: np.ndarray, dem: Grid, k: int,
    geometry_min_height: float = 0.0, ortho_dir: Path | None = None, sentinel_path: Path | None = None,
) -> np.ndarray:
    """Feature matrix (float32) for `cloud.core` points. `valid` keeps noise out of neighbourhoods."""
    core = cloud.core
    feats: dict[str, np.ndarray] = {}

    hag_c = np.clip(hag, -2.0, 80.0)
    multi = (cloud.num_returns > 1).astype(np.float32)
    feats["hag"] = hag_c
    feats["intensity"] = cloud.intensity
    feats["return_number"] = cloud.return_number.astype(np.float32)
    feats["num_returns"] = cloud.num_returns.astype(np.float32)
    feats["rel_return"] = cloud.return_number / np.maximum(cloud.num_returns, 1)

    # --- 1 m and 4 m grids (computed on non-noise points, assigned to all)
    v = valid
    for cell, tag in ((1.0, "1"), (4.0, "4")):
        stats = CellStats(cloud.x[v], cloud.y[v], dem.x0, dem.y0, cell)

        def spread(values: np.ndarray, fill: float = 0.0) -> np.ndarray:
            full = np.full(len(cloud), fill, dtype=np.float32)
            full[v] = values
            return full

        feats["n" + tag] = spread(stats.count() / (cell * cell))
        feats["hag_max" + tag] = spread(stats.reduce(hag_c[v], np.maximum))
        feats["int_mean" + tag] = spread(stats.mean(cloud.intensity[v]))
        feats["multi" + tag] = spread(stats.mean(multi[v]))
        feats["ground" + tag] = spread(stats.mean(is_ground[v].astype(np.float32)))
        if tag == "1":
            rng = stats.reduce(cloud.intensity[v], np.maximum) - stats.reduce(cloud.intensity[v], np.minimum)
            feats["int_range1"] = spread(rng)
        else:
            feats["hag_mean4"] = spread(stats.mean(hag_c[v]))
            feats["hag_std4"] = spread(stats.std(hag_c[v]))

    feats["int_rel"] = cloud.intensity - feats["int_mean4"]
    feats["depth_below_top"] = feats["hag_max4"] - hag_c

    # --- terrain: slope and height above the lowest spot within 25 m (water lies low and flat)
    gy, gx = np.gradient(dem.values, dem.cell)
    slope = Grid(dem.x0, dem.y0, dem.cell, np.hypot(gx, gy))
    window = round(50.0 / dem.cell) | 1
    rel = Grid(dem.x0, dem.y0, dem.cell, dem.values - ndimage.minimum_filter(dem.values, size=window, mode="nearest"))
    feats["dem_slope"] = slope.sample(cloud.x, cloud.y)
    feats["dem_rel"] = rel.sample(cloud.x, cloud.y)

    feats["void_frac"], feats["void_dist"] = void_features(cloud, valid, dem)
    feats.update(ortho_features(cloud.x, cloud.y, ortho_dir))
    feats.update(sentinel_features(cloud.x, cloud.y, sentinel_path))

    # --- colour
    r, g, b = cloud.rgb[:, 0], cloud.rgb[:, 1], cloud.rgb[:, 2]
    total = r + g + b + 1e-6
    feats["red"], feats["green"], feats["blue"] = r, g, b
    feats["exg"] = (2 * g - r - b) / total          # excess green on chromatic coordinates
    feats["brightness"] = total / 3.0

    # --- neighbourhood geometry: build the tree on non-noise points, query the tile's own points
    xyz = np.column_stack([cloud.x[v] - dem.x0, cloud.y[v] - dem.y0, cloud.z[v]])
    # only points above `geometry_min_height`: near the ground the shape says nothing new and this is the slow step
    wanted = core & (hag >= geometry_min_height)
    query = np.column_stack([cloud.x[wanted] - dem.x0, cloud.y[wanted] - dem.y0, cloud.z[wanted]])
    geometry = knn_geometry(xyz, query, k) if len(query) else {}
    for name in GEOMETRY:
        full = np.zeros(len(cloud), dtype=np.float32)
        if len(query):
            full[wanted] = geometry[name]
        feats[name] = full

    X = np.empty((int(core.sum()), len(ALL)), dtype=np.float32)
    for j, name in enumerate(ALL):
        X[:, j] = np.asarray(feats[name], dtype=np.float32)[core]
    return X
