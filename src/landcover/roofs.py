"""Roof modelling: every building becomes a set of flat roof faces with walls down to the ground.

For each building:
1. keep the top surface only (the highest building point per 0.5 m cell), so wall points do not drag
   the roof down at the edges;
2. work in a frame rotated to the building's main axis, so outlines come out straight and square;
3. find planes in the top surface by RANSAC; each plane is one roof face (a horizontal one for flat roofs);
4. give every cell of the footprint to the plane that fits it, tidy the pattern, and turn each group of
   cells into a polygon; neighbouring faces are simplified together so they keep sharing edges.

The result is a simple "level of detail 2" model: correct for plain gabled, hipped and flat roofs,
rough for dormers, towers and roofs partly hidden by trees.
"""
from __future__ import annotations

import numpy as np
import shapely
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage
from shapely.geometry import shape

from .ground import fill_nearest

CELL = 0.5                 # m: grid of the top surface
INLIER = 0.20              # m: a cell belongs to a plane if it is this close to it
MIN_FACE_CELLS = 48        # 12 m2: smaller groups do not get their own face
MAX_PLANES = 8             # upper limit; small buildings get fewer (one per AREA_PER_PLANE)
AREA_PER_PLANE = 30.0      # m2 of footprint per allowed plane
MERGE_ANGLE = 10.0         # degrees: planes closer than this in direction ...
MERGE_OFFSET = 0.35        # ... and this close in height are one face
MAX_SLOPE = 3.0            # rise over run: steeper "planes" are walls or noise
SIMPLIFY = 1.0             # m: steps smaller than this are straightened
LEVEL_BIN = 0.25           # m: histogram step when a structure is cut into flat levels
LEVEL_GAP = 1.5            # m: levels closer than this are one level


def _fit(u: np.ndarray, v: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Least-squares plane z = a*u + b*v + c."""
    return np.linalg.lstsq(np.column_stack([u, v, np.ones(len(u))]), z, rcond=None)[0]


def _ransac_planes(u: np.ndarray, v: np.ndarray, z: np.ndarray, rng: np.random.Generator, limit: int) -> list[np.ndarray]:
    planes: list[np.ndarray] = []
    free = np.ones(len(z), dtype=bool)
    while len(planes) < limit and free.sum() >= MIN_FACE_CELLS:
        idx = np.flatnonzero(free)
        tri = rng.choice(idx, size=(200, 3))
        p0, p1, p2 = (np.column_stack([u[tri[:, k]], v[tri[:, k]], z[tri[:, k]]]) for k in range(3))
        normal = np.cross(p1 - p0, p2 - p0)
        ok = np.abs(normal[:, 2]) > 1e-6
        a, b = -normal[ok, 0] / normal[ok, 2], -normal[ok, 1] / normal[ok, 2]
        c = p0[ok, 2] - a * p0[ok, 0] - b * p0[ok, 1]
        keep = np.hypot(a, b) < MAX_SLOPE
        if not keep.any():
            break
        a, b, c = a[keep], b[keep], c[keep]
        residual = np.abs(a[:, None] * u[idx] + b[:, None] * v[idx] + c[:, None] - z[idx])
        counts = (residual < INLIER).sum(axis=1)
        best = int(counts.argmax())
        if counts[best] < MIN_FACE_CELLS:
            break
        inliers = idx[residual[best] < INLIER]
        plane = _fit(u[inliers], v[inliers], z[inliers])                # refine on its inliers
        inliers = idx[np.abs(plane[0] * u[idx] + plane[1] * v[idx] + plane[2] - z[idx]) < INLIER]
        if len(inliers) < MIN_FACE_CELLS:
            break
        planes.append(_fit(u[inliers], v[inliers], z[inliers]))
        free[inliers] = False
    if not planes:                                                       # nothing planar: one flat roof at the typical height
        planes.append(np.array([0.0, 0.0, float(np.median(z))]))
    return _merge_similar(planes, u, v, z)


def _height_levels(z: np.ndarray) -> list[np.ndarray]:
    """Flat levels of a structure that has no roof planes (a ruin, a plant, a building site):
    the peaks of the histogram of top-surface heights, each returned as a horizontal plane."""
    edges = np.arange(z.min(), z.max() + 2 * LEVEL_BIN, LEVEL_BIN)
    hist = ndimage.gaussian_filter1d(np.histogram(z, edges)[0].astype(float), 1.5, mode="constant")
    window = 2 * int(LEVEL_GAP / LEVEL_BIN) + 1
    peaks = np.flatnonzero((hist == ndimage.maximum_filter1d(hist, window, mode="constant")) & (hist >= 0.01 * hist.sum()))
    peaks = peaks[np.argsort(-hist[peaks])][:MAX_PLANES]
    if not len(peaks):
        return [np.array([0.0, 0.0, float(np.median(z))])]
    return [np.array([0.0, 0.0, float(edges[k] + LEVEL_BIN / 2)]) for k in sorted(peaks)]


def _merge_similar(planes: list[np.ndarray], u: np.ndarray, v: np.ndarray, z: np.ndarray) -> list[np.ndarray]:
    """Planes that point the same way and lie at the same height are one roof face found twice."""
    merged = True
    while merged and len(planes) > 1:
        merged = False
        owner = np.stack([np.abs(p[0] * u + p[1] * v + p[2] - z) for p in planes]).argmin(axis=0)
        normals = [np.array([-p[0], -p[1], 1.0]) / np.sqrt(p[0] ** 2 + p[1] ** 2 + 1) for p in planes]
        for i in range(len(planes)):
            for j in range(i + 1, len(planes)):
                angle = np.degrees(np.arccos(np.clip(normals[i] @ normals[j], -1, 1)))
                both = (owner == i) | (owner == j)
                if angle > MERGE_ANGLE or both.sum() < 3:
                    continue
                gap = np.abs((planes[i][0] - planes[j][0]) * u[both] + (planes[i][1] - planes[j][1]) * v[both] + planes[i][2] - planes[j][2])
                if np.median(gap) < MERGE_OFFSET:
                    planes[i] = _fit(u[both], v[both], z[both])
                    del planes[j]
                    merged = True
                    break
            if merged:
                break
    return planes


def _absorb_small(label: np.ndarray, footprint: np.ndarray, n_planes: int) -> np.ndarray:
    """Patches too small to be a roof face are absorbed by the face next to them."""
    label = label.copy()
    for k in range(1, n_planes + 1):
        patches, n = ndimage.label(label == k)
        if n:
            sizes = np.bincount(patches.ravel())
            label[np.isin(patches, np.flatnonzero(sizes < MIN_FACE_CELLS)[1:])] = 0
    if (label > 0).any():
        label = np.where(footprint, fill_nearest(label, label == 0), 0).astype(np.int32)
    return label


def _straighten_ridges(label: np.ndarray, planes: list[np.ndarray], u0: float, v1: float, reach: int = 6) -> np.ndarray:
    """Where two neighbouring faces are planes that cross (a ridge, hip or valley), move their common
    border onto the line where the planes meet. The border from the cell-by-cell assignment is ragged
    and leaves steps between the faces; the intersection line is straight and leaves none.
    Faces at different levels (a step, not a crossing) keep the border found in the data.
    """
    label = label.copy()
    rows, cols = np.mgrid[0 : label.shape[0], 0 : label.shape[1]]
    cu, cv = u0 + (cols + 0.5) * CELL, v1 - (rows + 0.5) * CELL
    heights = [p[0] * cu + p[1] * cv + p[2] for p in planes]
    near = [ndimage.binary_dilation(label == k + 1, iterations=reach) for k in range(len(planes))]
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            is_i, is_j = label == i + 1, label == j + 1
            zone = (is_i & near[j]) | (is_j & near[i])
            if zone.sum() < 8:
                continue
            diff = (heights[i] - heights[j])[zone]
            own_i = is_i[zone]
            if not ((diff > 0).any() and (diff < 0).any()) or own_i.all() or not own_i.any():
                continue                                             # the planes do not cross here
            side_i, side_j = np.median(np.sign(diff[own_i])), np.median(np.sign(diff[~own_i]))
            if side_i == 0 or side_i == side_j:
                continue                                             # no consistent side: leave as found
            label[zone] = np.where(np.sign(diff) == side_i, i + 1, j + 1)
    return label


def model_roof(x: np.ndarray, y: np.ndarray, hag: np.ndarray, rgb: np.ndarray, polygon: shapely.Polygon,
               rng: np.random.Generator, levels: bool = False) -> tuple[list[dict], dict[str, float]]:
    """Roof faces of one building and how roof-like it is.

    With `levels` the top surface is not searched for planes but cut into flat levels: the model for
    structures that are solid but have no roof to speak of (walls of a ruin, for one).

    Each face: polygon in map coordinates, plane, height at every vertex. The quality numbers say what
    share of the top surface lies on its face (`fit`), what share of the footprint has returns at all
    (`coverage`) and how much footprint there is per face (`area_per_face`). Tree crowns mistaken for
    a building score low on all three.
    """
    poor = {"fit": 0.0, "coverage": 0.0, "area_per_face": 0.0}
    box = np.array(polygon.minimum_rotated_rectangle.exterior.coords)
    edges = np.diff(box[:3], axis=0)
    long_edge = edges[np.argmax(np.hypot(edges[:, 0], edges[:, 1]))]
    angle = float(np.arctan2(long_edge[1], long_edge[0]))
    cos, sin = np.cos(angle), np.sin(angle)
    origin = np.array(polygon.centroid.coords[0])
    du, dv = x - origin[0], y - origin[1]
    u, v = cos * du + sin * dv, -sin * du + cos * dv                     # building frame: u along the main axis

    u0, v1 = np.floor(u.min()) - CELL, np.ceil(v.max()) + CELL
    cols, rows = ((u - u0) / CELL).astype(np.int64), ((v1 - v) / CELL).astype(np.int64)
    shape_ = (int(rows.max()) + 3, int(cols.max()) + 3)
    flat = rows * shape_[1] + cols
    size = shape_[0] * shape_[1]
    top = np.full(size, -np.inf)
    np.maximum.at(top, flat, hag)
    has = np.isfinite(top).reshape(shape_)
    top = np.where(has, top.reshape(shape_), 0.0)
    count = np.maximum(np.bincount(flat, minlength=size), 1)
    colour = np.stack([np.bincount(flat, weights=rgb[:, b], minlength=size) / count for b in range(3)], axis=-1).reshape(*shape_, 3)

    footprint = ndimage.binary_fill_holes(ndimage.binary_opening(ndimage.binary_closing(has, structure=np.ones((3, 3), bool)),
                                                                 structure=np.ones((3, 3), bool)))
    if footprint.sum() < MIN_FACE_CELLS:
        return [], poor
    # eaves and edges catch stray low points: lift cells far below their neighbourhood before fitting
    local = ndimage.median_filter(fill_nearest(top, ~has), size=5)
    top = np.where(has & (top < local - 1.0), local, top)

    rr, cc = np.nonzero(has & footprint)
    cu, cv = u0 + (cc + 0.5) * CELL, v1 - (rr + 0.5) * CELL
    limit = int(np.clip(footprint.sum() * CELL * CELL / AREA_PER_PLANE, 2, MAX_PLANES))
    planes = _height_levels(top[rr, cc]) if levels else _ransac_planes(cu, cv, top[rr, cc], rng, limit)

    # every footprint cell goes to the plane that fits it best; cells without data take their neighbours' plane
    residual = np.stack([np.abs(p[0] * cu + p[1] * cv + p[2] - top[rr, cc]) for p in planes])
    label = np.zeros(shape_, dtype=np.int32)
    label[rr, cc] = residual.argmin(axis=0) + 1
    label = fill_nearest(label, label == 0)
    votes = np.stack([ndimage.uniform_filter((label == k + 1).astype(np.float32), size=7) for k in range(len(planes))])
    label = np.where(footprint, votes.argmax(axis=0) + 1, 0).astype(np.int32)
    label = _absorb_small(label, footprint, len(planes))
    if not levels:
        label = _straighten_ridges(label, planes, u0, v1)
        label = _absorb_small(label, footprint, len(planes))

    # groups of cells -> polygons in the building frame; simplified together so shared edges stay shared
    transform = Affine(CELL, 0, u0, 0, -CELL, v1)
    parts = [(shape(geom), int(value)) for geom, value in features.shapes(label, mask=label > 0, transform=transform, connectivity=4)]
    if not parts:
        return [], poor
    simplified = shapely.coverage_simplify(np.array([g for g, _ in parts]), SIMPLIFY)
    faces = []
    for geom, (_, k) in zip(simplified, parts, strict=True):
        if geom.is_empty or geom.geom_type != "Polygon":
            continue
        a, b, c = planes[k - 1]
        inside = label == k
        face_rgb = colour[inside & has].mean(axis=0) if (inside & has).any() else np.array([150.0, 150.0, 150.0])
        triangles = []
        for tri in shapely.constrained_delaunay_triangles(geom).geoms:
            tu, tv = np.array(tri.exterior.coords)[:3].T
            triangles.append(np.column_stack([origin[0] + cos * tu - sin * tv, origin[1] + sin * tu + cos * tv, a * tu + b * tv + c]))
        ring_u, ring_v = np.array(geom.exterior.coords).T
        ring = np.column_stack([origin[0] + cos * ring_u - sin * ring_v, origin[1] + sin * ring_u + cos * ring_v, a * ring_u + b * ring_v + c])
        slope = float(np.degrees(np.arctan(np.hypot(a, b))))
        # aspect: compass direction the face looks towards (downhill), from the gradient rotated back to map axes
        gx, gy = cos * a - sin * b, sin * a + cos * b
        aspect = float(np.degrees(np.arctan2(-gx, -gy)) % 360) if slope > 3 else -1.0
        faces.append({"ring": ring, "triangles": triangles, "slope": round(slope, 1), "aspect": round(aspect, 0),
                      "area": round(float(geom.area), 1), "rgb": [int(val) for val in face_rgb]})
    measured = has & footprint & (label > 0)
    mr, mc = np.nonzero(measured)
    mu, mv = u0 + (mc + 0.5) * CELL, v1 - (mr + 0.5) * CELL
    own = np.array(planes)[label[mr, mc] - 1]
    fit = float(np.mean(np.abs(own[:, 0] * mu + own[:, 1] * mv + own[:, 2] - top[mr, mc]) < 2 * INLIER)) if len(mr) else 0.0
    quality = {"fit": round(fit, 3), "coverage": round(float((has & footprint).sum() / footprint.sum()), 3),
               "area_per_face": round(float(footprint.sum() * CELL * CELL / max(len(faces), 1)), 1)}
    return faces, quality
