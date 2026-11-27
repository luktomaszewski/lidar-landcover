"""Ground filter: a simplified SMRF (Pingel, Clarke, McBride 2013, ISPRS J. 77).

Idea: take a grid of lowest points and apply morphological opening with a growing window.
A cell that "drops" after opening by more than the allowed terrain slope permits sits on an
object (building, tree). The remaining cells form the terrain model, and a point is ground
if it lies close to that model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .config import GroundParams


@dataclass
class Grid:
    """Regular grid: row 0 = smallest y."""
    x0: float
    y0: float
    cell: float
    values: np.ndarray

    def index(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = np.clip(((y - self.y0) / self.cell).astype(np.int64), 0, self.values.shape[0] - 1)
        cols = np.clip(((x - self.x0) / self.cell).astype(np.int64), 0, self.values.shape[1] - 1)
        return rows, cols

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear interpolation of grid values at points (a cell's value sits at its centre)."""
        coords = np.vstack([(y - self.y0) / self.cell - 0.5, (x - self.x0) / self.cell - 0.5])
        return ndimage.map_coordinates(self.values, coords, order=1, mode="nearest")


def _disk(radius: int) -> np.ndarray:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (xx * xx + yy * yy) <= radius * radius


def fill_nearest(values: np.ndarray, missing: np.ndarray) -> np.ndarray:
    """Empty cells take the value of the nearest non-empty cell."""
    if not missing.any():
        return values
    idx = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
    return values[tuple(idx)]


def inpaint(values: np.ndarray, missing: np.ndarray, iterations: int = 150) -> np.ndarray:
    """Fill holes (e.g. under buildings) with a smooth surface: start from the nearest neighbour,
    then average repeatedly inside the holes only (diffusion)."""
    out = fill_nearest(values, missing).astype(np.float64)
    if missing.any():
        for _ in range(iterations):
            smooth = ndimage.uniform_filter(out, size=3, mode="nearest")
            out[missing] = smooth[missing]
    return out


def min_grid(x: np.ndarray, y: np.ndarray, z: np.ndarray, cell: float) -> tuple[Grid, np.ndarray]:
    x0, y0 = float(np.floor(x.min())), float(np.floor(y.min()))
    shape = (int((y.max() - y0) / cell) + 1, int((x.max() - x0) / cell) + 1)
    grid = Grid(x0, y0, cell, np.full(shape, np.inf))
    rows, cols = grid.index(x, y)
    np.minimum.at(grid.values, (rows, cols), z)
    return grid, ~np.isfinite(grid.values)


def classify_ground(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, last_return: np.ndarray, p: GroundParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Grid]:
    """Return is_ground, is_low_noise, hag (height above ground) and the terrain model grid."""
    # 1. grid of minima from last returns (first returns in forest are canopy)
    grid, empty = min_grid(x[last_return], y[last_return], z[last_return], p.cell)
    zmin = fill_nearest(np.where(empty, 0.0, grid.values), empty)

    # 2. single cells far below all their neighbours = low noise
    ring = np.ones((3, 3), dtype=bool)
    ring[1, 1] = False
    neighbour_min = ndimage.minimum_filter(zmin, footprint=ring, mode="nearest")
    pits = zmin < neighbour_min - 1.0
    zmin[pits] = neighbour_min[pits]

    # 3. progressive morphological opening
    max_radius = max(1, round(p.max_window / p.cell))
    radii = sorted({r for r in (1, 2, 3, 4, 6, 8, 11, 14, 18, 24, 32) if r < max_radius} | {max_radius})
    surface = zmin.copy()
    is_object = np.zeros(zmin.shape, dtype=bool)
    for r in radii:
        opened = ndimage.grey_opening(surface, footprint=_disk(r), mode="nearest")
        is_object |= (surface - opened) > p.slope * r * p.cell
        surface = opened

    # 4. provisional terrain model from non-object cells
    provisional = inpaint(zmin, is_object | empty)
    gy, gx = np.gradient(provisional, p.cell)
    grid.values = provisional
    slope_grid = Grid(grid.x0, grid.y0, p.cell, np.hypot(gx, gy))

    # 5. a point is ground if it lies close to the model (tolerance grows on slopes)
    dz = z - grid.sample(x, y)
    tolerance = p.threshold + p.scalar * slope_grid.sample(x, y) * p.cell
    is_low_noise = dz < -1.0
    is_ground = (np.abs(dz) <= tolerance) & ~is_low_noise

    # 6. final terrain model: mean of ground points per cell, holes smoothed over
    rows, cols = grid.index(x[is_ground], y[is_ground])
    flat = rows * grid.values.shape[1] + cols
    size = grid.values.size
    count = np.bincount(flat, minlength=size)
    total = np.bincount(flat, weights=z[is_ground], minlength=size)
    has = count > 0
    mean = np.where(has, total / np.maximum(count, 1), 0.0).reshape(grid.values.shape)
    grid.values = inpaint(mean, ~has.reshape(grid.values.shape), iterations=60)
    hag = (z - grid.sample(x, y)).astype(np.float32)
    return is_ground, is_low_noise, hag, grid
