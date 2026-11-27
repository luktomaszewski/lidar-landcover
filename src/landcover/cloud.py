"""Read LAZ tiles, optionally with a margin taken from neighbouring tiles.

Everything downstream works in PL-1992 (EPSG:2180). Newer GUGiK flights are delivered in PL-2000
(EPSG:2176-2179); their coordinates are converted on read.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import laspy
import numpy as np
from pyproj import Transformer
from pyproj.exceptions import CRSError

TARGET_EPSG = 2180


@dataclass
class Cloud:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    intensity: np.ndarray      # float32, raw values
    return_number: np.ndarray  # uint8
    num_returns: np.ndarray    # uint8
    vendor_class: np.ndarray   # uint8, vendor classification
    rgb: np.ndarray            # float32 (N, 3), 0..1
    core: np.ndarray           # bool: True = point of the main tile, False = margin

    def __len__(self) -> int:
        return len(self.x)

    def subset(self, mask: np.ndarray) -> Cloud:
        return Cloud(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))


def _to_cloud(las: laspy.LasData, core: bool, thin: int = 1) -> Cloud:
    if thin > 1:
        las.points = las.points[::thin]
    n = len(las.points)
    if all(c in las.point_format.dimension_names for c in ("red", "green", "blue")):
        rgb = np.stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)], axis=1).astype(np.float32)
        rgb /= max(float(rgb.max()), 1.0)
    else:
        rgb = np.zeros((n, 3), dtype=np.float32)
    return Cloud(
        x=np.asarray(las.x, dtype=np.float64),
        y=np.asarray(las.y, dtype=np.float64),
        z=np.asarray(las.z, dtype=np.float64),
        intensity=np.asarray(las.intensity, dtype=np.float32),
        return_number=np.asarray(las.return_number, dtype=np.uint8),
        num_returns=np.asarray(las.number_of_returns, dtype=np.uint8),
        vendor_class=np.asarray(las.classification, dtype=np.uint8),
        rgb=rgb,
        core=np.full(n, core, dtype=bool),
    )


def concat(parts: list[Cloud]) -> Cloud:
    return Cloud(*(np.concatenate([getattr(p, f) for p in parts]) for f in Cloud.__dataclass_fields__))


def source_epsg(header: laspy.LasHeader) -> int:
    """EPSG code stored in the file; older GUGiK files carry none and are PL-1992."""
    try:
        crs = header.parse_crs()
    except (CRSError, ValueError, TypeError):
        return TARGET_EPSG
    return (crs.to_epsg() if crs is not None else None) or TARGET_EPSG


def to_target(cloud: Cloud, epsg: int) -> Cloud:
    if epsg != TARGET_EPSG:
        cloud.x, cloud.y = Transformer.from_crs(epsg, TARGET_EPSG, always_xy=True).transform(cloud.x, cloud.y)
    return cloud


def read_tile(path: Path, thin: int = 1) -> Cloud:
    las = laspy.read(path)
    return to_target(_to_cloud(las, core=True, thin=thin), source_epsg(las.header))


def read_with_buffer(path: Path, buffer: float, thin: int = 1) -> Cloud:
    """The tile plus a strip of width `buffer` from neighbouring tiles found in the same directory.

    The margin keeps the ground filter and neighbourhood features from degrading at tile seams.
    """
    las = laspy.read(path)
    epsg = source_epsg(las.header)
    main = _to_cloud(las, core=True, thin=thin)   # neighbours are selected in the files' own coordinates
    x0, x1, y0, y1 = main.x.min() - buffer, main.x.max() + buffer, main.y.min() - buffer, main.y.max() + buffer
    parts = [main]
    for other in sorted(path.parent.glob("*.laz")):
        if other == path:
            continue
        with laspy.open(other) as reader:
            h = reader.header
            if h.maxs[0] < x0 or h.mins[0] > x1 or h.maxs[1] < y0 or h.mins[1] > y1:
                continue
        nb = _to_cloud(laspy.read(other), core=False, thin=thin)
        keep = (nb.x >= x0) & (nb.x <= x1) & (nb.y >= y0) & (nb.y <= y1)
        if keep.any():
            parts.append(nb.subset(keep))
    return to_target(concat(parts) if len(parts) > 1 else main, epsg)
