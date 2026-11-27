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

import numpy as np
from scipy import ndimage

from .config import Config
from .features import ALL
from .process import load_tile

CELL = 0.5
WATER, SEALED, RAIL = 1, 9, 10      # legend codes (landcover.py)
GROUND_LEVEL = 0.3                  # m
MIN_GROUND_RETURNS = 3              # per cell, to trust its mean intensity
SEALED_INTENSITY = 0.50             # share of the area's median ground intensity
RAIL_INTENSITY = 0.38
SEALED_NDVI = -0.2                  # colour-infrared photo: not green
MIN_SEALED_AREA = 50.0              # m2
MIN_VOID_AREA = 2.0                 # m2
RAIL_WINDOW = 21                    # cells (10 m): ballast is decided by the majority around
MIN_RAIL_LENGTH = 100.0             # m: a shorter patch of "ballast" is just a very dark spot


def _largest(mask: np.ndarray, min_area: float) -> np.ndarray:
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    return np.isin(labels, np.flatnonzero(sizes >= min_area / CELL**2)[1:])


def _long(mask: np.ndarray, min_length: float) -> np.ndarray:
    """Connected groups whose extent (diagonal of the bounding box) is at least `min_length` metres."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), bool))
    keep = np.zeros(count + 1, dtype=bool)
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        keep[i] = np.hypot(box[0].stop - box[0].start, box[1].stop - box[1].start) * CELL >= min_length
    return keep[labels]


def overlay_codes(cfg: Config, area: str) -> tuple[np.ndarray, float, float]:
    """Grid of overlay codes (0 = nothing) with its west edge and north edge."""
    tiles = [load_tile(cfg, tile) for tile in cfg.tiles(area)]
    x0 = float(np.floor(min(t["x"].min() for t in tiles)))
    y1 = float(np.ceil(max(t["y"].max() for t in tiles)))
    width = int((max(t["x"].max() for t in tiles) - x0) / CELL) + 1
    height = int((y1 - min(t["y"].min() for t in tiles)) / CELL) + 1
    size = width * height
    returns, ground, intensity, ndvi = (np.zeros(size) for _ in range(4))
    for t in tiles:
        flat = ((y1 - t["y"]) / CELL).astype(np.int64) * width + ((t["x"] - x0) / CELL).astype(np.int64)
        returns += np.bincount(flat, minlength=size)
        low = (t["hag"] < GROUND_LEVEL) & ~t["noise"]
        ground += np.bincount(flat[low], minlength=size)
        intensity += np.bincount(flat[low], weights=t["X"][low, ALL.index("intensity")].astype(np.float64), minlength=size)
        ndvi += np.bincount(flat[low], weights=np.nan_to_num(t["X"][low, ALL.index("ndvi")].astype(np.float64)), minlength=size)
    shape = (height, width)
    returns, ground = returns.reshape(shape), ground.reshape(shape)
    intensity, ndvi = (v.reshape(shape) / np.maximum(ground, 1) for v in (intensity, ndvi))
    codes = np.zeros(shape, dtype=np.uint8)

    # sealed: dark and not green, as patches at least 1.5 m wide
    known = ground >= MIN_GROUND_RETURNS
    relative = intensity / max(float(np.median(intensity[known])), 1.0)
    square = np.ones((3, 3), bool)
    dark = known & (relative < SEALED_INTENSITY) & (ndvi < SEALED_NDVI)
    dark = _largest(ndimage.binary_opening(ndimage.binary_closing(dark, structure=square), structure=square), MIN_SEALED_AREA)
    darkest = ndimage.uniform_filter((dark & (relative < RAIL_INTENSITY)).astype(np.float32), RAIL_WINDOW)
    codes[dark] = SEALED
    rail = dark & (darkest > 0.5 * ndimage.uniform_filter(dark.astype(np.float32), RAIL_WINDOW))
    codes[_long(rail, MIN_RAIL_LENGTH)] = RAIL            # a track is long; other very dark patches stay "sealed"

    # water: no returns at all, inside the surveyed area (its outline, with holes filled)
    has = returns > 0
    coarse = np.pad(has[::4, ::4], 40)
    inside = ndimage.binary_fill_holes(ndimage.binary_closing(coarse, structure=np.ones((31, 31), bool)))[40:-40, 40:-40]
    inside = np.kron(inside, np.ones((4, 4), bool))[:height, :width]
    inside = np.pad(inside, ((0, height - inside.shape[0]), (0, width - inside.shape[1])))
    void = _largest(ndimage.binary_opening(~has & inside, structure=np.ones((2, 2), bool)), MIN_VOID_AREA)
    codes[void] = WATER
    return codes, x0, y1


def apply_overlay(cover: np.ndarray, x0: float, y1: float, codes: np.ndarray, ox0: float, oy1: float) -> np.ndarray:
    """Lay the 0.5 m overlay over a 1 m land-cover grid. Water fills empty cells; sealed surfaces and
    ballast replace ground classes only - what stands above the ground (trees, buildings) stays."""
    out = cover.copy()
    rows = ((oy1 - y1) / CELL + 2 * np.arange(cover.shape[0])).astype(np.int64)
    cols = ((x0 - ox0) / CELL + 2 * np.arange(cover.shape[1])).astype(np.int64)
    padded = np.pad(codes, ((0, 2), (0, 2)))
    valid_rows, valid_cols = (rows >= 0) & (rows < codes.shape[0]), (cols >= 0) & (cols < codes.shape[1])
    block = np.zeros((4, *cover.shape), dtype=np.uint8)
    for k, (dr, dc) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        block[k][np.ix_(valid_rows, valid_cols)] = padded[np.ix_(rows[valid_rows] + dr, cols[valid_cols] + dc)]
    for code, allowed in ((WATER, (0,)), (SEALED, (5, 6, 7, 8)), (RAIL, (5, 6, 7, 8))):
        out[((block == code).sum(axis=0) >= 2) & np.isin(cover, allowed)] = code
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
