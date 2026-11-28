"""Classes found by rules on a 0.5 m grid and laid over the land-cover map: open water, sealed
surfaces and railway ballast. Rules, not a trained classifier: the vendor labels have no such classes.

Open water. Water absorbs the near-infrared beam, so it shows as cells without any return inside
the surveyed area. The map built from points leaves those cells empty; here they become water.
Water that does return echoes (shallow, overgrown) and water under tree crowns is not found.

Sealed surfaces. Asphalt returns less than half the intensity of soil and grass, and is not green
in the colour-infrared photo. Intensity is uncalibrated, so the threshold is relative to the median
ground intensity of the area. Railway ballast is darker still. Lighter surfaces - old asphalt of
village streets, paving stones, gravel - are as bright as dark soil and are NOT found (see RESULTS.md).
"""
from __future__ import annotations

import csv

import numpy as np
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import Polygon

from .config import Config
from .features import ALL
from .process import load_tile
from .sentinel import composite_path, sentinel_features

MAX_EMPTY = 0.05                    # share of empty 0.5 m cells among their filled neighbourhood; above it the grid is 1 m
WATER, SEALED, RAIL, SAND = 1, 9, 10, 11     # legend codes (landcover.py)
GROUND_LEVEL = 0.3                  # m
MIN_GROUND_RETURNS = 3              # per cell, to trust its mean intensity
GREEN_NDVI = 0.2                    # colour-infrared photo: ground that is green (the intensity reference)
SEALED_INTENSITY = 0.50             # share of the median intensity of green ground (asphalt: 0.46 near Wroclaw, 0.37 in Gdansk)
RAIL_INTENSITY = 0.38
SEALED_NDVI = 0.0                   # colour-infrared photo: not green. Photo series differ in scale, so no finer threshold holds
S2_WATER = 0.2                      # yearly median MNDWI of Sentinel-2 above this: water
SAND_INTENSITY = 0.75               # share of the median intensity of green ground: sand is about as bright as grass
SAND_S2_NDVI = 0.3                  # yearly high NDVI of Sentinel-2 below this: nothing ever grows there
MIN_SAND_AREA = 100.0               # m2
WET_SAND_REACH = 15.0               # m: dark ground this close to both water and sand is wet sand, not asphalt
MIN_SEALED_AREA = 50.0              # m2
MIN_VOID_AREA = 2.0                 # m2
RAIL_WINDOW = 10.0                  # m: ballast is decided by the majority around
MIN_RAIL_LENGTH = 100.0             # m: a shorter patch of "ballast" is just a very dark spot


def _largest(mask: np.ndarray, min_area: float, cell: float) -> np.ndarray:
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    return np.isin(labels, np.flatnonzero(sizes >= min_area / cell**2)[1:])


def _long(mask: np.ndarray, min_length: float, cell: float) -> np.ndarray:
    """Connected groups whose extent (diagonal of the bounding box) is at least `min_length` metres."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), bool))
    keep = np.zeros(count + 1, dtype=bool)
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        keep[i] = np.hypot(box[0].stop - box[0].start, box[1].stop - box[1].start) * cell >= min_length
    return keep[labels]


def _tile_outlines(cfg: Config, area: str) -> list[Polygon]:
    """Outlines of the area's tiles from the downloaded index (empty if the index has none)."""
    path = cfg.raw_dir / "index.csv"
    if not path.exists():
        return []
    wanted = set(cfg.tiles(area))
    outlines = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            values = [float(v) for v in (row.get("outline") or "").split()]
            if row["godlo"] in wanted and len(values) >= 8:
                outlines.append(Polygon(zip(values[1::2], values[0::2], strict=True)).buffer(0.5))    # close the seams between sheets
    return outlines


def _halve(grid: np.ndarray) -> np.ndarray:
    """Sum 2 x 2 blocks: a grid of counts or sums at twice the cell size."""
    rows, cols = grid.shape[0] // 2 * 2, grid.shape[1] // 2 * 2
    return grid[:rows, :cols].reshape(rows // 2, 2, cols // 2, 2).sum(axis=(1, 3))


def overlay_codes(cfg: Config, area: str) -> tuple[np.ndarray, float, float, float]:
    """Grid of overlay codes (0 = nothing) with its west edge, north edge and cell size.

    The grid is 0.5 m where the scan fills such cells and 1 m where it does not (scan lines further
    apart than half a metre leave empty cells whatever the average density), so that an empty cell
    means something."""
    cell = 0.5
    extents = []
    for tile in cfg.tiles(area):
        t = load_tile(cfg, tile)
        extents.append((t["x"].min(), t["x"].max(), t["y"].min(), t["y"].max()))
    x0, y1 = float(np.floor(min(e[0] for e in extents))), float(np.ceil(max(e[3] for e in extents)))
    width = (int((max(e[1] for e in extents) - x0) / cell) // 2 + 1) * 2
    height = (int((y1 - min(e[2] for e in extents)) / cell) // 2 + 1) * 2
    size = width * height
    sums = [np.zeros(size) for _ in range(4)]            # returns, ground returns, their intensity, their NDVI
    for tile in cfg.tiles(area):
        t = load_tile(cfg, tile)
        flat = ((y1 - t["y"]) / cell).astype(np.int64) * width + ((t["x"] - x0) / cell).astype(np.int64)
        sums[0] += np.bincount(flat, minlength=size)
        low = (t["hag"] < GROUND_LEVEL) & ~t["noise"]
        sums[1] += np.bincount(flat[low], minlength=size)
        sums[2] += np.bincount(flat[low], weights=t["X"][low, ALL.index("intensity")].astype(np.float64), minlength=size)
        sums[3] += np.bincount(flat[low], weights=np.nan_to_num(t["X"][low, ALL.index("ndvi")].astype(np.float64)), minlength=size)
    grids = [v.reshape(height, width) for v in sums]
    has = grids[0] > 0
    filled = ndimage.binary_closing(has, structure=np.ones((5, 5), bool))
    if (filled & ~has).sum() > MAX_EMPTY * filled.sum():
        cell, grids = 1.0, [_halve(v) for v in grids]
    returns, ground, intensity, ndvi = grids
    shape = (int(returns.shape[0]), int(returns.shape[1]))
    intensity, ndvi = intensity / np.maximum(ground, 1), ndvi / np.maximum(ground, 1)
    codes = np.zeros(shape, dtype=np.uint8)

    # sealed: dark next to grass, and not green itself; as patches at least 1.5-2 m wide.
    # Intensity is uncalibrated, so "dark" is measured against the green ground of the same flight.
    known = ground >= MIN_GROUND_RETURNS
    green = known & (ndvi > GREEN_NDVI)
    reference = float(np.median(intensity[green])) if green.sum() >= 1000 else float(np.median(intensity[known])) * 1.2
    relative = intensity / max(reference, 1.0)
    quantiles = np.percentile(relative[known & (ndvi < SEALED_NDVI)], [5, 10, 25, 50]).round(2).tolist()
    print(f"{area}: overlay grid {cell} m; green-ground intensity {reference:.0f} ({int(green.sum())} cells), all ground {np.median(intensity[known]):.0f}; "
          f"non-green ground relative to it, 5/10/25/50%: {quantiles}", flush=True)
    square = np.ones((3, 3), bool) if cell < 1.0 else np.ones((2, 2), bool)
    window = int(RAIL_WINDOW / cell) | 1
    dark = known & (relative < SEALED_INTENSITY) & (ndvi < SEALED_NDVI)
    dark = _largest(ndimage.binary_opening(ndimage.binary_closing(dark, structure=square), structure=square), MIN_SEALED_AREA, cell)
    darkest = ndimage.uniform_filter((dark & (relative < RAIL_INTENSITY)).astype(np.float32), window)
    codes[dark] = SEALED
    rail = dark & (darkest > 0.5 * ndimage.uniform_filter(dark.astype(np.float32), window))
    if cfg.railway_ballast:                               # off by default: it holds only where ballast is darker than asphalt
        codes[_long(rail, MIN_RAIL_LENGTH, cell)] = RAIL        # a track is long; other very dark patches stay "sealed"

    # water 1: no returns at all inside the surveyed area - the sheets themselves where the index
    # has their outlines (so that open sea counts), otherwise the outline of the points with holes filled
    has = returns > 0
    outlines = _tile_outlines(cfg, area)
    if outlines:
        inside = features.rasterize(outlines, out_shape=shape, transform=from_origin(x0, y1, cell, cell), fill=0, default_value=1, dtype="uint8").astype(bool)
    else:
        step = int(2 / cell)
        coarse = np.pad(has[::step, ::step], 40)
        inside = ndimage.binary_fill_holes(ndimage.binary_closing(coarse, structure=np.ones((31, 31), bool)))[40:-40, 40:-40]
        inside = np.kron(inside, np.ones((step, step), bool))[: shape[0], : shape[1]]
        inside = np.pad(inside, ((0, shape[0] - inside.shape[0]), (0, shape[1] - inside.shape[1])))
    codes[_largest(ndimage.binary_opening(~has & inside, structure=np.ones((2, 2), bool)), MIN_VOID_AREA, cell)] = WATER

    # Sentinel-2 composite on the same grid (10 m pixels): water through the year, and never-vegetated ground
    composite = composite_path(cfg)
    if composite is not None and composite.exists():
        rows, cols = np.indices(shape)
        s2 = sentinel_features((x0 + (cols.ravel() + 0.5) * cell), (y1 - (rows.ravel() + 0.5) * cell), composite)
        with np.errstate(invalid="ignore"):
            s2_water = (s2["s2_mndwi_median"].reshape(shape) > S2_WATER) & inside
            barren = s2["s2_ndvi_p90"].reshape(shape) < SAND_S2_NDVI
        # sand: never vegetated, not green in the photo, and bright - unlike asphalt
        sand = known & barren & (ndvi < SEALED_NDVI) & (relative >= SAND_INTENSITY)
        sand = _largest(ndimage.binary_opening(ndimage.binary_closing(sand, structure=square), structure=square), MIN_SAND_AREA, cell)
        reach = int(WET_SAND_REACH / cell)
        wet = (codes == SEALED) & barren & ndimage.binary_dilation(sand, iterations=reach) & ndimage.binary_dilation(s2_water, iterations=reach)
        codes[sand | wet] = SAND
        # waves return echoes, so the sea is not empty in the scan: water is what Sentinel-2 sees as water
        codes[s2_water] = WATER
    return codes, x0, y1, cell


def apply_overlay(cover: np.ndarray, x0: float, y1: float, codes: np.ndarray, ox0: float, oy1: float, cell: float) -> np.ndarray:
    """Lay the overlay over a 1 m land-cover grid. Water fills empty cells; sealed surfaces and
    ballast replace ground classes only - what stands above the ground (trees, buildings) stays."""
    out = cover.copy()
    per = round(1 / cell)                                 # overlay cells per map cell, along one axis
    rows = ((oy1 - y1) / cell + per * np.arange(cover.shape[0])).astype(np.int64)
    cols = ((x0 - ox0) / cell + per * np.arange(cover.shape[1])).astype(np.int64)
    padded = np.pad(codes, ((0, per), (0, per)))
    valid_rows, valid_cols = (rows >= 0) & (rows < codes.shape[0]), (cols >= 0) & (cols < codes.shape[1])
    shifts = [(dr, dc) for dr in range(per) for dc in range(per)]
    block = np.zeros((len(shifts), *cover.shape), dtype=np.uint8)
    for k, (dr, dc) in enumerate(shifts):
        block[k][np.ix_(valid_rows, valid_cols)] = padded[np.ix_(rows[valid_rows] + dr, cols[valid_cols] + dc)]
    for code, allowed in ((WATER, (0, 5, 6, 7, 8)), (SEALED, (5, 6, 7, 8)), (RAIL, (5, 6, 7, 8)), (SAND, (5, 6, 7, 8))):
        out[((block == code).sum(axis=0) >= len(shifts) / 2) & np.isin(cover, allowed)] = code
    return out


def drop_stray_buildings(cover: np.ndarray, height: np.ndarray, min_area: float = 25.0, min_height: float = 2.5) -> np.ndarray:
    """Building cells that cannot be a building become "other": groups smaller than `min_area` m2
    (on a 1 m grid, after removing parts under 3 m wide) or lower than `min_height` m. These are
    parked vehicles, yard clutter and stray points; the same limits are used for building objects."""
    mask = cover == 2
    labels, count = ndimage.label(mask)
    if not count:
        return cover
    index = np.arange(1, count + 1)
    solid = ndimage.sum(ndimage.binary_opening(mask, structure=np.ones((3, 3), bool)), labels, index)
    typical = ndimage.median(height, labels, index)
    keep = np.r_[False, (solid >= min_area) & (typical >= min_height)]
    out = cover.copy()
    out[mask & ~keep[labels]] = 8
    return out
