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
from .forms import building_form, roof_form, storeys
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
MAX_SEE_THROUGH = 0.20       # share of returns from the ground under the object; above this it is a tree clump, not a building
SOLID = 0.06                 # see-through share below which an object without roof planes is still a structure (a ruin)
MIN_TREE_HEIGHT = 4.0        # m: lower woody vegetation stays in the map as shrubs, without a tree model
TREE_WINDOW = 7              # cells: a tree top is the highest canopy cell within this window
MAX_CROWN_RADIUS = 8.0       # m
MIN_BELOW = 0.10             # share of a tree's returns from below 70% of its height; less is a wire or a pole top
MAST_SLENDER = 0.06          # crown radius over height: below this, and at least MAST_HEIGHT tall, it is a mast, not a tree
MAST_HEIGHT = 15.0           # m
MAST_STEP = 2.0              # m: height steps in which a mast must show returns ...
MAST_CONTINUITY = 0.6        # ... in at least this share of them, within 2 m of its axis
MAST_FROM_BUILDING = 3.0     # m: closer to a building at least half as tall, a slender "tree" is wall points
MAST_RING = (4.0, 6.0)       # m from the axis: in this ring ...
MAST_RING_CELLS = 3          # ... at most this many 1 m cells reach half the mast's height (a mast stands alone, a tree in a group does not)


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
    low_count: np.ndarray      # returns from within 0.5 m of the ground per cell
    point_count: np.ndarray    # all returns per cell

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
                 crown_base, np.bincount(flat[p.hag < 0.5], minlength=size).reshape(shape), np.bincount(flat, minlength=size).reshape(shape))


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


CROWN_LEVELS = np.array([0.0, 0.15, 0.35, 0.55, 0.75, 0.9])   # rings of the crown model, as a share of the crown depth
CROWN_SECTORS = 8
DEFAULT_PROFILE = np.array([0.30, 0.78, 1.00, 0.80, 0.50, 0.25])  # used where a ring has too few returns to measure


def _group_percentile(key: np.ndarray, value: np.ndarray, groups: int, q: float, min_count: int) -> np.ndarray:
    """q-th percentile of `value` for every group id in `key`; NaN where a group has under `min_count` members."""
    order = np.lexsort((value, key))
    key, value = key[order], value[order]
    count = np.bincount(key, minlength=groups)
    start = np.r_[0, np.cumsum(count)[:-1]]
    out = np.full(groups, np.nan, dtype=np.float32)
    ok = count >= min_count
    out[ok] = value[(start[ok] + q * (count[ok] - 1)).astype(np.int64)]
    return out


def find_trees(p: AreaPoints, g: Grids, buildings: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Single trees and masts: tops from the canopy height model, crowns by climbing to the top,
    crown shape from the returns. A tall object far too slender for a tree (a lattice tower) is
    returned as a mast. `buildings` marks the cells of the modelled buildings.

    Each tree gets the radius of its crown measured at six heights in eight directions, so a crown
    comes out lopsided, narrow or wide as scanned. In closed forest neighbouring crowns share
    returns and the count of trees is approximate.
    """
    # a wire or a pole is one cell wide: the canopy has to be at least 2 x 2 m to count
    solid = ndimage.binary_opening(g.canopy >= 2.0, structure=np.ones((2, 2), bool))
    canopy = np.where(solid, g.canopy, 0.0)
    smooth = ndimage.gaussian_filter(canopy, sigma=1.0)
    tops = (smooth == ndimage.maximum_filter(smooth, size=TREE_WINDOW)) & (canopy >= MIN_TREE_HEIGHT)
    rows, cols = np.nonzero(tops)
    if not len(rows):
        return [], []
    # a big crown has several bumps: drop a top if a taller one stands closer than a crown of its size allows
    height = canopy[rows, cols]
    order = np.argsort(-height)
    rows, cols, height = rows[order], cols[order], height[order]
    tree = cKDTree(np.column_stack([rows, cols]))
    keep = np.ones(len(rows), dtype=bool)
    for i in range(len(rows)):
        if keep[i]:
            for j in tree.query_ball_point([rows[i], cols[i]], (1.5 + 0.12 * height[i]) / CELL):
                if j > i:
                    keep[j] = False
    rows, cols, height = rows[keep], cols[keep], height[keep]
    n = len(rows)

    # crowns: every canopy cell climbs the smoothed canopy surface to the summit above it; a summit
    # that is not a tree top of its own (a bump on a big crown) belongs to the nearest top
    inside = canopy >= 2.0
    padded = np.pad(np.where(inside, smooth, -1.0), 1, constant_values=-1.0)
    shifts = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
    around = np.stack([padded[1 + dr : 1 + dr + g.shape[0], 1 + dc : 1 + dc + g.shape[1]] for dr, dc in shifts])
    best = around.argmax(axis=0)
    best[around.max(axis=0) <= smooth] = 4                                # nothing higher around: stay
    grid_rows, grid_cols = np.indices(g.shape)
    uphill = ((grid_rows + np.array([d[0] for d in shifts])[best]) * g.shape[1] + grid_cols + np.array([d[1] for d in shifts])[best]).ravel()
    for _ in range(12):                                                   # pointer jumping: paths of up to 4096 cells
        uphill = uphill[uphill]
    summit_rows, summit_cols = np.divmod(uphill.reshape(g.shape), g.shape[1])
    _, nearest_top = cKDTree(np.column_stack([rows, cols])).query(np.column_stack([summit_rows[inside], summit_cols[inside]]))
    crowns = np.zeros(g.shape, dtype=np.int32)
    crowns[inside] = nearest_top + 1
    far = np.hypot(*(np.indices(g.shape) - np.stack([rows, cols])[:, np.maximum(crowns, 1) - 1])) * CELL > MAX_CROWN_RADIUS
    crowns[far] = 0
    area = np.bincount(crowns.ravel(), minlength=n + 1)[1:] * CELL * CELL
    radius = np.clip(np.sqrt(area / np.pi), 1.0, MAX_CROWN_RADIUS)

    # returns of each tree: tree points in the cells of its crown
    woody = np.flatnonzero((p.cover == 3) & (p.hag >= 1.0))
    prow = np.clip(((g.y1 - p.y[woody]) / CELL).astype(np.int64), 0, g.shape[0] - 1)
    pcol = np.clip(((p.x[woody] - g.x0) / CELL).astype(np.int64), 0, g.shape[1] - 1)
    owner = crowns[prow, pcol] - 1
    woody, owner = woody[owner >= 0], owner[owner >= 0]
    hag = p.hag[woody]
    returns = np.bincount(owner, minlength=n)
    base = np.nan_to_num(_group_percentile(owner, hag, n, 0.25, 5), nan=0.0)   # below it: trunk and undergrowth
    base = np.clip(base, 1.0, 0.7 * height)
    top_x, top_y = g.xy(rows, cols)
    dx, dy = p.x[woody] - top_x[owner], p.y[woody] - top_y[owner]
    share = np.clip((hag - base[owner]) / np.maximum(height[owner] - base[owner], 0.5), 0.0, 1.0)
    # share of the returns that come from below 70% of the height: branches and trunk; under a wire there is air
    below = np.bincount(owner[hag < 0.7 * height[owner]], minlength=n) / np.maximum(returns, 1)
    edges = np.r_[(CROWN_LEVELS[1:] + CROWN_LEVELS[:-1]) / 2, 1.01]
    level = np.searchsorted(edges, share, side="right").clip(0, len(CROWN_LEVELS) - 1)
    sector = (np.floor(np.arctan2(dy, dx) / (2 * np.pi) * CROWN_SECTORS).astype(np.int64)) % CROWN_SECTORS
    dist = np.hypot(dx, dy).astype(np.float32)
    n_levels = len(CROWN_LEVELS)
    by_sector = _group_percentile((owner * n_levels + level) * CROWN_SECTORS + sector, dist, n * n_levels * CROWN_SECTORS, 0.75, 4)
    by_sector = by_sector.reshape(n, n_levels, CROWN_SECTORS)
    by_level = _group_percentile(owner * n_levels + level, dist, n * n_levels, 0.75, 6).reshape(n, n_levels)
    by_level = np.where(np.isnan(by_level), DEFAULT_PROFILE[None, :] * radius[:, None], by_level)
    profile = np.where(np.isnan(by_sector), by_level[:, :, None], by_sector)
    profile = (np.roll(profile, 1, axis=2) + 2 * profile + np.roll(profile, -1, axis=2)) / 4      # no spikes between directions
    # the lowest ring closes the crown and the highest leads to the tip: neither may be the widest
    widest = profile[:, 1:-1].max(axis=1)
    profile[:, 0] = np.minimum(profile[:, 0], 0.45 * widest)
    profile[:, -1] = np.minimum(profile[:, -1], 0.6 * widest)
    profile = np.clip(profile, 0.3, np.minimum(MAX_CROWN_RADIUS, 0.7 * height)[:, None, None])

    # A mast is tall, far too slender for a tree, has returns all the way up (wires hanging between
    # pylons do not), stands alone at its upper half (a tree in a group does not) and away from
    # buildings (wall and balcony points of a tower block, classified as vegetation, are slender too).
    slender = profile[:, 1:5].mean(axis=(1, 2)) / height
    candidate = (slender < MAST_SLENDER) & (height >= MAST_HEIGHT)
    near_axis = dist <= 2.0
    steps = np.unique(owner[near_axis] * 64 + np.minimum((hag[near_axis] / MAST_STEP).astype(np.int64), 63))
    continuity = np.bincount(steps // 64, minlength=n) / np.maximum(np.ceil((height - 1.0) / MAST_STEP), 1)
    # Beside a wall means beside a modelled building that is itself tall: a pole's own points are often
    # classified as building, and a mast may have a low equipment hut at its foot.
    from_building = np.full(n, np.inf)
    span = int(np.ceil(MAST_FROM_BUILDING / CELL))
    for k in np.flatnonzero(candidate):
        window = (slice(max(rows[k] - span, 0), rows[k] + span + 1), slice(max(cols[k] - span, 0), cols[k] + span + 1))
        if (buildings[window] & (g.roof[window] >= 0.5 * height[k])).any():
            from_building[k] = 0.0
    reach = int(MAST_RING[1] / CELL)
    offset = np.hypot(*np.mgrid[-reach : reach + 1, -reach : reach + 1]) * CELL
    ring = (offset >= MAST_RING[0]) & (offset <= MAST_RING[1])
    padded = np.pad(canopy, reach)
    is_mast = np.zeros(n, dtype=bool)
    for k in np.flatnonzero(candidate & (continuity >= MAST_CONTINUITY) & (from_building >= MAST_FROM_BUILDING)):
        around = padded[rows[k] : rows[k] + 2 * reach + 1, cols[k] : cols[k] + 2 * reach + 1]
        is_mast[k] = ((around >= 0.5 * height[k]) & ring).sum() <= MAST_RING_CELLS
    wall = candidate & (from_building < MAST_FROM_BUILDING)               # neither a tree nor a mast
    is_tree = (below >= MIN_BELOW) & ~is_mast & ~wall
    found = [{"x": round(float(top_x[i]), 2), "y": round(float(top_y[i]), 2), "ground": round(float(g.terrain[rows[i], cols[i]]), 2),
              "height": round(float(height[i]), 2), "crown_radius": round(float(radius[i]), 2), "crown_base": round(float(base[i]), 2),
              "crown_area": float(area[i]), "returns": int(returns[i]), "profile": profile[i], "width": round(float(2 * profile[i, 1:5].mean()), 2),
              "rgb": [int(v) for v in g.canopy_rgb[rows[i], cols[i]]]} for i in range(n)]
    return [found[i] for i in np.flatnonzero(is_tree)], [found[i] for i in np.flatnonzero(is_mast)]


def see_through(g: Grids, cells: np.ndarray) -> float:
    """Share of returns that reached the ground under the raised part of an object.

    A roof or a wall stops the beam; bare tree crowns let a large part of it through. Edge cells are
    left out, because there the beam passes beside the wall."""
    inner = ndimage.binary_erosion(cells) & (np.maximum(g.roof, g.canopy) >= MIN_BUILDING_HEIGHT)
    if not inner.any():
        return 1.0
    return float(g.low_count[inner].sum() / max(int(g.point_count[inner].sum()), 1))


def add_roofs(p: AreaPoints, g: Grids, buildings: list[dict], labels: np.ndarray, seed: int, levels: bool = False) -> None:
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
        b["faces"], b["quality"] = (model_roof(p.x[sel], p.y[sel], height, p.rgb[sel], b["polygon"], rng, levels) if len(sel) >= 50
                                    else ([], {"fit": 0.0, "coverage": 0.0, "area_per_face": 0.0}))


def _geojson(path: Path, name: str, feats: list[dict]) -> None:
    path.write_text(json.dumps({"type": "FeatureCollection", "name": name,
                                "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::2180"}}, "features": feats}))


def build_objects(cfg: Config, area: str = "validation") -> tuple[AreaPoints, Grids, list[dict], list[dict], list[dict], np.ndarray]:
    points = load_area(cfg, area)
    grids = make_grids(points)
    buildings, labels = find_buildings(grids)
    add_roofs(points, grids, buildings, labels, cfg.seed)
    # Two tests decide what is modelled. A building stops the laser beam: where much of it reaches the
    # ground underneath, the object is a clump of trees. And a roof is made of planes: an object that
    # is solid but has none is modelled as flat levels (a ruin, an industrial structure).
    candidates = len(buildings)
    for b in buildings:
        b["see_through"] = round(see_through(grids, labels == b["label"]), 3)
        planar = b["quality"]["fit"] >= MIN_ROOF_FIT and bool(b["faces"])
        b["kind"] = ("roof" if planar and b["see_through"] <= MAX_SEE_THROUGH else
                     "levels" if not planar and b["see_through"] <= SOLID else "rejected")
    irregular = [b for b in buildings if b["kind"] == "levels"]
    add_roofs(points, grids, irregular, labels, cfg.seed, levels=True)
    for b in irregular:
        if not b["faces"]:
            b["kind"] = "rejected"
    for b in buildings:
        b["storeys"], b["form"], b["roof_form"] = storeys(b["height"]), building_form(b["area"], b["height"], b["kind"]), roof_form(b["faces"])
    rejected = [b for b in buildings if b["kind"] == "rejected"]
    buildings = [b for b in buildings if b["kind"] != "rejected"]
    # Points classified as building that ended up in no building (vehicles, yard clutter, the rejected
    # clumps) are moved to "other", so that the cloud and the objects tell the same story.
    kept = ndimage.binary_dilation(np.isin(labels, [b["label"] for b in buildings]))
    rows = np.clip(((grids.y1 - points.y) / CELL).astype(np.int64), 0, grids.shape[0] - 1)
    cols = np.clip(((points.x - grids.x0) / CELL).astype(np.int64), 0, grids.shape[1] - 1)
    stray = (points.cover == 2) & ~kept[rows, cols]
    points.cover[stray] = 8
    trees, masts = find_trees(points, grids, np.isin(labels, [b["label"] for b in buildings]))
    for m in masts:                                                       # its returns are not vegetation
        points.cover[(points.cover == 3) & (np.hypot(points.x - m["x"], points.y - m["y"]) < 4.0)] = 8
    _geojson(cfg.out_dir / f"{area}_buildings.geojson", "buildings", [
        {"type": "Feature", "geometry": shapely.geometry.mapping(b["polygon"]),
         "properties": {"height": b["height"], "ground": b["ground"], "area": b["area"], "roof_like": roof_like, "kind": b["kind"],
                        "form": b["form"], "storeys": b["storeys"], "roof_form": b["roof_form"],
                        "see_through": b["see_through"], **b["quality"]}}
        for roof_like, group in ((True, buildings), (False, rejected)) for b in group])
    _geojson(cfg.out_dir / f"{area}_roofs.geojson", "roofs", [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[round(float(x), 2), round(float(y), 2), round(float(z + b["ground"]), 2)] for x, y, z in f["ring"]]]},
         "properties": {"building": i, "slope_deg": f["slope"], "aspect_deg": f["aspect"], "area": f["area"]}}
        for i, b in enumerate(buildings) for f in b["faces"]])
    _geojson(cfg.out_dir / f"{area}_trees.geojson", "trees", [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [t["x"], t["y"]]},
         "properties": {"height": t["height"], "ground": t["ground"], "crown_radius": t["crown_radius"], "crown_base": t["crown_base"],
                        "crown_area": t["crown_area"], "returns": t["returns"]}} for t in trees])
    _geojson(cfg.out_dir / f"{area}_masts.geojson", "masts", [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [m["x"], m["y"]]},
         "properties": {"height": m["height"], "ground": m["ground"], "width": m["width"]}} for m in masts])
    heights = np.array([b["height"] for b in buildings]) if buildings else np.zeros(1)
    faces = [f for b in buildings for f in b["faces"]]
    pitched = sum(1 for f in faces if f["slope"] > 10)
    print(f"{area}: {candidates} building candidates, {len(rejected)} rejected, {len(irregular) - sum(b['kind'] == 'rejected' for b in irregular)} modelled as flat levels; "
          f"{int(stray.sum()):,} stray building points moved to 'other'", flush=True)
    print(f"{area}: {len(buildings)} buildings (median height {np.median(heights):.1f} m, footprint {sum(b['area'] for b in buildings) / 1e4:.2f} ha, "
          f"{len(faces)} roof faces, {pitched} of them pitched), "
          f"{len(trees)} trees, {len(masts)} masts -> {cfg.out_dir}", flush=True)
    return points, grids, buildings, trees, masts, labels
