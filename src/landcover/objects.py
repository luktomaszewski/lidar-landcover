"""Objects derived from the classified cloud: building blocks, single trees and a terrain surface.

Buildings are flat-roofed blocks (level of detail 1): the outline of each connected group of building
cells, extruded to the typical roof height. Roof shapes are not modelled.
Trees are local maxima of the canopy height model, with a crown radius from the canopy area closest
to each top. In closed forest crowns merge, so the count there is approximate.
Errors of the classification show up as objects: an embankment classified as building becomes a block.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import shape

from .classes import SCHEMES
from .config import Config
from .evaluate import pred_dir
from .features import ALL
from .ground import fill_nearest
from .landcover import landcover_codes
from .process import load_tile
from .products import final_codes
from .roofs import model_roof

CELL = 1.0
MIN_BUILDING_AREA = 25.0     # m2
MIN_BUILDING_WIDTH = 4.0     # m: narrower groups are fences, embankment edges, vehicles
MIN_BUILDING_HEIGHT = 2.5    # m
MIN_ROOF_FIT = 0.6           # share of the top surface that must lie on its roof face; below this it is not a roof
MIN_TREE_HEIGHT = 4.0        # m: lower woody vegetation stays in the map as shrubs, without a tree model
TREE_WINDOW = 7              # cells: a tree top is the highest canopy cell within this window
MAX_CROWN_RADIUS = 8.0       # m


@dataclass
class AreaPoints:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    hag: np.ndarray
    cover: np.ndarray      # legend codes from landcover.py
    rgb: np.ndarray        # uint8 (N, 3): colour assigned to the points from aerial photos


def load_area(cfg: Config, area: str) -> AreaPoints:
    preds = pred_dir(cfg, SCHEMES[cfg.scheme].name, cfg.feature_set)
    parts: list[list[np.ndarray]] = [[], [], [], [], [], []]
    colour_columns = [ALL.index(name) for name in ("red", "green", "blue")]
    for tile in cfg.tiles(area):
        t = load_tile(cfg, tile)
        code, surface = final_codes(cfg, t, np.load(preds / f"{tile}.npy"))
        cover = landcover_codes(code, surface)
        keep = cover > 0
        # photo colours are dark as delivered; stretch them for display
        rgb = np.clip(t["X"][keep][:, colour_columns].astype(np.float32) * 1.6 * 255, 0, 255).astype(np.uint8)
        for store, values in zip(parts, (t["x"][keep], t["y"][keep], t["z"][keep], t["hag"][keep], cover[keep], rgb), strict=True):
            store.append(values)
    return AreaPoints(*(np.concatenate(p) for p in parts))


@dataclass
class Grids:
    x0: float
    y1: float
    shape: tuple[int, int]
    terrain: np.ndarray        # ground elevation per cell
    canopy: np.ndarray         # highest tree point above ground per cell (0 where none)
    roof: np.ndarray           # highest building point above ground per cell (0 where none)
    building_count: np.ndarray
    ground_cover: np.ndarray   # most frequent legend code among ground-level points
    ground_rgb: np.ndarray     # mean photo colour of ground-level points, (rows, cols, 3)
    roof_rgb: np.ndarray       # mean photo colour of building points
    canopy_rgb: np.ndarray     # mean photo colour of tree points
    covered: np.ndarray        # False outside the data (the grid is the bounding box of an irregular area)
    crown_base: np.ndarray     # lowest tree point above ground per cell (0 where none)

    def xy(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.x0 + (cols + 0.5) * CELL, self.y1 - (rows + 0.5) * CELL


def make_grids(p: AreaPoints) -> Grids:
    x0, y1 = float(np.floor(p.x.min())), float(np.ceil(p.y.max()))
    cols, rows = ((p.x - x0) / CELL).astype(np.int64), ((y1 - p.y) / CELL).astype(np.int64)
    shape = (int(rows.max()) + 1, int(cols.max()) + 1)
    flat = rows * shape[1] + cols
    size = shape[0] * shape[1]

    low = p.hag < 0.3
    count = np.bincount(flat[low], minlength=size)
    terrain = np.bincount(flat[low], weights=(p.z - p.hag)[low], minlength=size) / np.maximum(count, 1)
    terrain = fill_nearest(terrain.reshape(shape), (count == 0).reshape(shape))

    def highest(mask: np.ndarray) -> np.ndarray:
        out = np.zeros(size, dtype=np.float32)
        np.maximum.at(out, flat[mask], p.hag[mask])
        return out.reshape(shape)

    def mean_colour(mask: np.ndarray) -> np.ndarray:
        n = np.maximum(np.bincount(flat[mask], minlength=size), 1)
        bands = [np.bincount(flat[mask], weights=p.rgb[mask, b], minlength=size) / n for b in range(3)]
        colour = np.stack(bands, axis=-1).reshape(*shape, 3)
        empty = np.bincount(flat[mask], minlength=size).reshape(shape) == 0
        return np.stack([fill_nearest(colour[..., b], empty) for b in range(3)], axis=-1).astype(np.uint8)

    is_building, is_tree = p.cover == 2, p.cover == 3
    ground_codes = (1, 5, 6, 7, 8)
    votes = np.stack([np.bincount(flat[low & (p.cover == c)], minlength=size) for c in ground_codes])
    ground_cover = np.where(votes.sum(axis=0) > 0, np.array(ground_codes)[votes.argmax(axis=0)], 0).reshape(shape)
    ground_cover = fill_nearest(ground_cover, ground_cover == 0).astype(np.uint8)
    crown = is_tree & (p.hag >= 1.0)
    base = np.full(size, np.inf, dtype=np.float32)
    np.minimum.at(base, flat[crown], p.hag[crown])
    crown_base = np.where(np.isfinite(base), base, 0.0).reshape(shape)

    return Grids(x0, y1, shape, terrain, highest(is_tree), highest(is_building),
                 np.bincount(flat[is_building], minlength=size).reshape(shape), ground_cover,
                 mean_colour(low), mean_colour(is_building), mean_colour(is_tree),
                 ndimage.binary_closing(np.bincount(flat, minlength=size).reshape(shape) > 0, structure=np.ones((9, 9), bool)),
                 crown_base)


SPLIT_CORE = 2.5             # m: a building's core is everything at least this far inside its outline


def _split_buildings(mask: np.ndarray) -> np.ndarray:
    """Label buildings, cutting apart those that touch only through a narrow link (annexe, fence, eaves).

    Each connected group is split around its cores - the parts well inside the outline. Cells outside
    a core go to the nearest core of the same group. A group too slim to have a core stays whole.
    """
    groups, _ = ndimage.label(mask)
    cores, n_cores = ndimage.label(ndimage.distance_transform_edt(mask) * CELL >= SPLIT_CORE)
    group_has_core = np.zeros(int(groups.max()) + 1, dtype=bool)
    group_has_core[np.unique(groups[cores > 0])] = True
    markers = np.where(cores > 0, cores, 0)
    markers = np.where((markers == 0) & mask & ~group_has_core[groups], n_cores + groups, markers)   # slim groups: one marker each
    nearest = ndimage.distance_transform_edt(markers == 0, return_distances=False, return_indices=True)
    spread = markers[tuple(nearest)]
    same_group = groups[tuple(nearest)] == groups
    labels = np.where(mask & same_group, spread, np.where(mask, n_cores + groups, 0))
    _, compact = np.unique(labels, return_inverse=True)                 # labels 0..n without gaps
    return compact.reshape(labels.shape).astype(np.int32)


def find_buildings(g: Grids) -> tuple[list[dict], np.ndarray]:
    """Building blocks and the label grid they were cut from (labels are stored in each block)."""
    mask = g.building_count >= 3
    mask = ndimage.binary_opening(ndimage.binary_closing(mask, structure=np.ones((3, 3), bool)), structure=np.ones((3, 3), bool))
    labels = _split_buildings(mask)
    transform = from_origin(g.x0, g.y1, CELL, CELL)
    buildings = []
    for geometry, value in features.shapes(labels.astype(np.int32), mask=mask, transform=transform):
        polygon = shape(geometry).simplify(0.8).buffer(0)
        if polygon.geom_type == "MultiPolygon":
            polygon = max(polygon.geoms, key=lambda part: part.area)
        if polygon.is_empty or polygon.area < MIN_BUILDING_AREA:
            continue
        box = polygon.minimum_rotated_rectangle
        edges = np.hypot(*np.diff(np.array(box.exterior.coords)[:3], axis=0).T)
        if edges.min() < MIN_BUILDING_WIDTH:
            continue
        cells = labels == int(value)
        height = float(np.median(g.roof[cells & (g.roof > 0)])) if (cells & (g.roof > 0)).any() else 0.0
        if height < MIN_BUILDING_HEIGHT:
            continue
        buildings.append({"label": int(value), "polygon": polygon, "height": round(height, 2), "ground": round(float(np.median(g.terrain[cells])), 2),
                          "area": round(float(polygon.area), 1), "rgb": [int(v) for v in g.roof_rgb[cells].mean(axis=0)]})
    return buildings, labels


def find_trees(g: Grids) -> list[dict]:
    smooth = ndimage.gaussian_filter(g.canopy, sigma=1.0)
    tops = (smooth == ndimage.maximum_filter(smooth, size=TREE_WINDOW)) & (g.canopy >= MIN_TREE_HEIGHT)
    rows, cols = np.nonzero(tops)
    if not len(rows):
        return []
    # a big crown has several bumps: drop a top if a taller one stands closer than a crown of its size allows
    height = g.canopy[rows, cols]
    order = np.argsort(-height)
    rows, cols, height = rows[order], cols[order], height[order]
    tree = cKDTree(np.column_stack([rows, cols]))
    keep = np.ones(len(rows), dtype=bool)
    for i in range(len(rows)):
        if keep[i]:
            for j in tree.query_ball_point([rows[i], cols[i]], (1.5 + 0.12 * height[i]) / CELL):
                if j > i:
                    keep[j] = False
    rows, cols = rows[keep], cols[keep]
    # crown radius: canopy cells are assigned to the nearest top; radius of a circle of that area
    crows, ccols = np.nonzero(g.canopy >= 2.0)
    _, nearest = cKDTree(np.column_stack([rows, cols])).query(np.column_stack([crows, ccols]))
    area = np.bincount(nearest, minlength=len(rows)) * CELL * CELL
    radius = np.clip(np.sqrt(area / np.pi), 1.0, MAX_CROWN_RADIUS)
    if len(rows) > 1:                                                    # crowns of neighbours may touch, not swallow each other
        spacing, _ = cKDTree(np.column_stack([rows, cols])).query(np.column_stack([rows, cols]), k=2)
        radius = np.minimum(radius, np.maximum(0.65 * spacing[:, 1] * CELL, 1.0))
    # crown base: typical lowest tree return among the cells of this crown
    has_base = g.crown_base[crows, ccols] > 0
    order = np.argsort(nearest[has_base], kind="stable")
    owner, values = nearest[has_base][order], g.crown_base[crows, ccols][has_base][order]
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    base = np.zeros(len(rows), dtype=np.float32)
    base[owner[starts]] = [np.percentile(chunk, 25) for chunk in np.split(values, starts[1:])]
    x, y = g.xy(rows, cols)
    return [{"x": round(float(x[i]), 2), "y": round(float(y[i]), 2), "ground": round(float(g.terrain[rows[i], cols[i]]), 2),
             "height": round(float(g.canopy[rows[i], cols[i]]), 2), "crown_radius": round(float(radius[i]), 2),
             "crown_base": round(float(min(base[i], 0.8 * g.canopy[rows[i], cols[i]])), 2),
             "rgb": [int(v) for v in g.canopy_rgb[rows[i], cols[i]]]} for i in range(len(rows))]


def add_roofs(p: AreaPoints, g: Grids, buildings: list[dict], labels: np.ndarray, seed: int) -> None:
    """Model the roof of every building from its own points; adds `faces` to each building dict."""
    is_building = p.cover == 2
    rows = np.clip(((g.y1 - p.y[is_building]) / CELL).astype(np.int64), 0, g.shape[0] - 1)
    cols = np.clip(((p.x[is_building] - g.x0) / CELL).astype(np.int64), 0, g.shape[1] - 1)
    owner = labels[rows, cols]
    order = np.argsort(owner, kind="stable")
    owner_sorted = owner[order]
    index = np.flatnonzero(is_building)[order]
    rng = np.random.default_rng(seed)
    for b in buildings:
        lo, hi = np.searchsorted(owner_sorted, [b["label"], b["label"] + 1])
        sel = index[lo:hi]
        # heights relative to the building's own ground level, so the roof is not tilted by sloping terrain
        height = p.z[sel] - b["ground"]
        b["faces"], b["quality"] = (model_roof(p.x[sel], p.y[sel], height, p.rgb[sel], b["polygon"], rng) if len(sel) >= 50
                                    else ([], {"fit": 0.0, "coverage": 0.0, "area_per_face": 0.0}))


def _geojson(path: Path, name: str, feats: list[dict]) -> None:
    path.write_text(json.dumps({"type": "FeatureCollection", "name": name,
                                "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::2180"}}, "features": feats}))


def build_objects(cfg: Config, area: str = "validation") -> tuple[AreaPoints, Grids, list[dict], list[dict], np.ndarray]:
    points = load_area(cfg, area)
    grids = make_grids(points)
    (buildings, labels), trees = find_buildings(grids), find_trees(grids)
    add_roofs(points, grids, buildings, labels, cfg.seed)
    # things classified as building whose top is not made of planes (tree clumps, mostly) are not modelled
    candidates = len(buildings)
    rejected = [b for b in buildings if b["quality"]["fit"] < MIN_ROOF_FIT or not b["faces"]]
    buildings = [b for b in buildings if b["quality"]["fit"] >= MIN_ROOF_FIT and b["faces"]]
    _geojson(cfg.out_dir / f"{area}_buildings.geojson", "buildings", [
        {"type": "Feature", "geometry": shapely.geometry.mapping(b["polygon"]),
         "properties": {"height": b["height"], "ground": b["ground"], "area": b["area"], "roof_like": roof_like, **b["quality"]}}
        for roof_like, group in ((True, buildings), (False, rejected)) for b in group])
    _geojson(cfg.out_dir / f"{area}_roofs.geojson", "roofs", [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[round(float(x), 2), round(float(y), 2), round(float(z + b["ground"]), 2)] for x, y, z in f["ring"]]]},
         "properties": {"building": i, "slope_deg": f["slope"], "aspect_deg": f["aspect"], "area": f["area"]}}
        for i, b in enumerate(buildings) for f in b["faces"]])
    _geojson(cfg.out_dir / f"{area}_trees.geojson", "trees", [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [t["x"], t["y"]]},
         "properties": {"height": t["height"], "ground": t["ground"], "crown_radius": t["crown_radius"], "crown_base": t["crown_base"]}} for t in trees])
    heights = np.array([b["height"] for b in buildings]) if buildings else np.zeros(1)
    faces = [f for b in buildings for f in b["faces"]]
    pitched = sum(1 for f in faces if f["slope"] > 10)
    print(f"{area}: {candidates} building candidates, {len(rejected)} rejected as not roof-like", flush=True)
    print(f"{area}: {len(buildings)} buildings (median height {np.median(heights):.1f} m, footprint {sum(b['area'] for b in buildings) / 1e4:.2f} ha, "
          f"{len(faces)} roof faces, {pitched} of them pitched), "
          f"{len(trees)} trees -> {cfg.out_dir}", flush=True)
    return points, grids, buildings, trees, labels
