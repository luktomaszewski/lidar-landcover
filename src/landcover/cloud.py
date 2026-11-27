"""Read LAZ tiles, optionally with a margin taken from neighbouring tiles."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import laspy
import numpy as np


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


def _to_cloud(las: laspy.LasData, core: bool) -> Cloud:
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


def read_tile(path: Path) -> Cloud:
    return _to_cloud(laspy.read(path), core=True)


def read_with_buffer(path: Path, buffer: float) -> Cloud:
    """The tile plus a strip of width `buffer` from neighbouring tiles found in the same directory.

    The margin keeps the ground filter and neighbourhood features from degrading at tile seams.
    """
    main = read_tile(path)
    x0, x1, y0, y1 = main.x.min() - buffer, main.x.max() + buffer, main.y.min() - buffer, main.y.max() + buffer
    parts = [main]
    for other in sorted(path.parent.glob("*.laz")):
        if other == path:
            continue
        with laspy.open(other) as reader:
            h = reader.header
            if h.maxs[0] < x0 or h.mins[0] > x1 or h.maxs[1] < y0 or h.mins[1] > y1:
                continue
        nb = _to_cloud(laspy.read(other), core=False)
        keep = (nb.x >= x0) & (nb.x <= x1) & (nb.y >= y0) & (nb.y <= y1)
        if keep.any():
            parts.append(nb.subset(keep))
    return concat(parts) if len(parts) > 1 else main
