"""Step 5: final products - classified LAZ files and rasters (GeoTIFF, EPSG:2180)."""
from __future__ import annotations

from pathlib import Path

import laspy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy import ndimage

from .classes import SCHEMES, to_las_codes
from .config import Config
from .evaluate import pred_dir
from .landcover import LEGEND, landcover_codes
from .overlay import apply_overlay, drop_stray_buildings, overlay_codes
from .process import load_tile
from .sentinel import composite_path
from .surface import NAMES as SURFACE_NAMES
from .surface import PALETTE as SURFACE_PALETTE
from .surface import plausible_water, surface_type
from .water import KINDS, water_kinds

PALETTE = {0: (255, 255, 255, 0), 2: (235, 220, 150, 255), 3: (190, 220, 110, 255), 4: (120, 175, 40, 255),
           5: (30, 110, 30, 255), 6: (220, 30, 30, 255), 9: (90, 170, 230, 255)}
LAYERS = ((0.4, 2.0), (2.0, 5.0), (5.0, 1e9))    # vegetation layers [m above ground]


def _write(path: Path, array: np.ndarray, x0: float, y1: float, cell: float, nodata: float, colormap: dict | None = None) -> None:
    bands = array if array.ndim == 3 else array[None]
    with rasterio.open(path, "w", driver="GTiff", height=bands.shape[1], width=bands.shape[2], count=bands.shape[0],
                       dtype=bands.dtype, crs="EPSG:2180", transform=from_origin(x0, y1, cell, cell),
                       nodata=nodata, compress="deflate", tiled=True) as dst:
        dst.write(bands)
        if colormap:
            dst.write_colormap(1, colormap)


def final_codes(cfg: Config, tile: dict[str, np.ndarray], pred: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """ASPRS code and ground surface type per point, after the water check; noise gets code 7."""
    scheme = SCHEMES[cfg.scheme]
    code = to_las_codes(pred, tile["hag"], tile["is_ground"], scheme)
    surface = None
    composite = composite_path(cfg)
    if composite is not None and composite.exists():
        # the classifier over-predicts water: keep it only where water is physically plausible,
        # the rest goes back to ground
        rejected = (code == 9) & ~plausible_water(tile)
        code[rejected] = np.where(tile["is_ground"][rejected], 2, 3)
        surface = surface_type(tile, water=code == 9)
    code[tile["noise"]] = 7
    return code, surface


def _preview(path: Path, codes: np.ndarray, title: str) -> None:
    """PNG of the land-cover map with a legend, for a quick look without GIS software."""
    rgb = np.full((*codes.shape, 3), 255, dtype=np.uint8)
    for value, (_, colour) in LEGEND.items():
        rgb[codes == value] = colour
    height = 9.0
    fig, ax = plt.subplots(figsize=(height * codes.shape[1] / codes.shape[0] + 3.2, height), dpi=120)
    ax.imshow(rgb, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(title)
    total = max(int((codes > 0).sum()), 1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(colour) / 255) for _, colour in LEGEND.values()]
    labels = [f"{name}  {100 * (codes == value).sum() / total:.1f}%" for value, (name, _) in LEGEND.items()]
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_products(cfg: Config, write_laz: bool = True) -> None:
    preds = pred_dir(cfg, SCHEMES[cfg.scheme].name, cfg.feature_set)
    (cfg.out_dir / "laz").mkdir(parents=True, exist_ok=True)
    for area in cfg.areas:
        xs, ys, hags, codes, surfaces = [], [], [], [], []
        composite = composite_path(cfg)
        with_surface = composite is not None and composite.exists()
        for tile in cfg.tiles(area):
            t = load_tile(cfg, tile)
            code, surface = final_codes(cfg, t, np.load(preds / f"{tile}.npy"))
            if write_laz:
                las = laspy.read(cfg.raw_dir / f"{tile}.laz")
                if cfg.thin > 1:
                    las.points = las.points[:: cfg.thin]
                    las.points.array = np.ascontiguousarray(las.points.array)   # a strided view cannot be compressed
                las.classification = code
                las.write(cfg.out_dir / "laz" / f"{tile}.laz")
            ok = code != 7
            xs.append(t["x"][ok])
            ys.append(t["y"][ok])
            hags.append(t["hag"][ok])
            codes.append(code[ok])
            if surface is not None:
                surfaces.append(surface[ok])
        x, y, hag, code = (np.concatenate(a) for a in (xs, ys, hags, codes))
        x0, y1 = float(np.floor(x.min())), float(np.ceil(y.max()))

        # --- 1 m: class of the highest point in the cell ("view from above") and cover height
        cols, rows = ((x - x0) / 1.0).astype(np.int64), ((y1 - y) / 1.0).astype(np.int64)
        shape = (int(rows.max()) + 1, int(cols.max()) + 1)
        flat = rows * shape[1] + cols
        order = np.lexsort((hag, flat))
        last = np.r_[flat[order][1:] != flat[order][:-1], True]      # last in group = highest
        top_class = np.zeros(shape, dtype=np.uint8)
        top_class.flat[flat[order][last]] = code[order][last]
        height = np.full(shape, -1.0, dtype=np.float32)
        height.flat[flat[order][last]] = np.maximum(hag[order][last], 0.0)
        _write(cfg.out_dir / f"{area}_classes_1m.tif", top_class, x0, y1, 1.0, 0, PALETTE)
        _write(cfg.out_dir / f"{area}_cover_height_1m.tif", height, x0, y1, 1.0, -1.0)

        # --- 1 m: the land-cover map (legend in landcover.py), also as a PNG preview
        top_surface = None
        if with_surface:
            top_surface = np.zeros(shape, dtype=np.uint8)
            top_surface.flat[flat[order][last]] = np.concatenate(surfaces)[order][last]
        cover = landcover_codes(top_class, top_surface)
        cover = drop_stray_buildings(cover, height)
        cover = apply_overlay(cover, x0, y1, *overlay_codes(cfg, area))       # open water, sealed surfaces, railway
        _write(cfg.out_dir / f"{area}_landcover_1m.tif", cover, x0, y1, 1.0, 0,
               {0: (255, 255, 255, 0)} | {value: (*colour, 255) for value, (_, colour) in LEGEND.items()})
        _preview(cfg.out_dir / f"{area}_landcover.png", cover, f"Land cover, {area} area, {cfg.series} {cfg.year}")
        kinds = water_kinds(cover == 1, ndimage.binary_fill_holes(cover > 0))
        _write(cfg.out_dir / f"{area}_water_kinds_1m.tif", kinds, x0, y1, 1.0, 0,
               {0: (255, 255, 255, 0)} | {code: (*kind.colour, 255) for code, kind in KINDS.items()})
        print(f"{area}: water kinds: " + ", ".join(f"{kind.name} {(kinds == code).sum() / 1e4:.2f} ha" for code, kind in KINDS.items()), flush=True)

        # --- 2 m: vegetation structure for hydraulics: return density per layer, computed as
        # (returns in layer) / (returns in layer and below), i.e. corrected for occlusion from above
        cols, rows = ((x - x0) / 2.0).astype(np.int64), ((y1 - y) / 2.0).astype(np.int64)
        shape = (int(rows.max()) + 1, int(cols.max()) + 1)
        flat = rows * shape[1] + cols
        size = shape[0] * shape[1]
        not_building = code != 6
        bands = []
        for lo, hi in LAYERS:
            inside = np.bincount(flat[not_building & (hag >= lo) & (hag < hi)], minlength=size)
            below = np.bincount(flat[not_building & (hag < hi)], minlength=size)
            bands.append(np.where(below > 0, inside / np.maximum(below, 1), -1.0).reshape(shape).astype(np.float32))
        _write(cfg.out_dir / f"{area}_vegetation_density_2m.tif", np.stack(bands), x0, y1, 2.0, -1.0)
        # --- 2 m: surface type of ground points (most frequent type per cell), from the Sentinel-2 composite
        if with_surface:
            surface = np.concatenate(surfaces)
            ground = np.isin(code, (2, 3, 9)) & (surface > 0)
            votes = np.stack([np.bincount(flat[ground & (surface == s)], minlength=size) for s in SURFACE_NAMES])
            winner = np.where(votes.sum(axis=0) > 0, np.array(list(SURFACE_NAMES))[votes.argmax(axis=0)], 0).astype(np.uint8)
            _write(cfg.out_dir / f"{area}_ground_surface_2m.tif", winner.reshape(shape), x0, y1, 2.0, 0, SURFACE_PALETTE)
            share = np.bincount(surface[ground], minlength=len(SURFACE_NAMES) + 1)[1:] / max(int(ground.sum()), 1)
            print(f"{area}: ground surface types: " + ", ".join(f"{n} {100 * v:.1f}%" for n, v in zip(SURFACE_NAMES.values(), share, strict=True)), flush=True)
        print(f"{area}: rasters written to {cfg.out_dir}", flush=True)
