"""Class schemes. Training labels come from the vendor classification stored in the files (ASPRS codes).

Vendor codes in GUGiK data: 2 ground, 3 low vegetation (0-0.40 m), 4 medium (0.40-2 m),
5 high (>2 m), 6 buildings and structures, 7 noise, 9 water, 0/1 unclassified, 12 overlap.

The "base" scheme merges what the scan alone cannot honestly separate:
- ground and low cover: the vendor's "low vegetation" is anything up to 40 cm above ground,
  whether or not something grows there;
- vegetation: the medium/high split is a height threshold, so it is computed from height above
  ground after classification instead of teaching a classifier to learn a threshold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IGNORE = 255


@dataclass(frozen=True)
class Scheme:
    name: str
    classes: tuple[str, ...]
    from_vendor: dict[int, int]

    def labels(self, vendor: np.ndarray) -> np.ndarray:
        """Vendor codes -> class indices of this scheme; IGNORE for points without a label."""
        lut = np.full(256, IGNORE, dtype=np.uint8)
        for code, idx in self.from_vendor.items():
            lut[code] = idx
        return lut[vendor]


SCHEMES: dict[str, Scheme] = {
    "base": Scheme(
        "base",
        ("ground_low_cover", "vegetation", "building", "water"),
        {2: 0, 3: 0, 4: 1, 5: 1, 6: 2, 9: 3},
    ),
    # As "base", plus what the vendor left unclassified (code 1): wires, poles, vehicles, fences.
    # An experiment, not the default: the class is learned poorly (F1 0.36 on the validation area)
    # and costs buildings 5 points of F1; see RESULTS.md. Its points are not shown in the map.
    "base+other": Scheme(
        "base+other",
        ("ground_low_cover", "vegetation", "building", "water", "other"),
        {2: 0, 3: 0, 4: 1, 5: 1, 6: 2, 9: 3, 1: 4},
    ),
    "vendor": Scheme(
        "vendor",
        ("ground", "low_veg", "medium_veg", "high_veg", "building", "water"),
        {2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 9: 5},
    ),
}


def to_las_codes(pred: np.ndarray, hag: np.ndarray, is_ground: np.ndarray, scheme: Scheme) -> np.ndarray:
    """Predicted classes -> ASPRS codes for writing LAZ.

    In the base scheme vegetation gets code 3/4/5 straight from height above ground
    (vendor thresholds: 0.40 m and 2.00 m); the ground class gets 2 (terrain point) or 3.
    """
    out = np.ones(pred.shape, dtype=np.uint8)  # 1 = unclassified
    if scheme.name.startswith("base"):                # "other" keeps code 1
        low = pred == 0
        out[low & is_ground] = 2
        out[low & ~is_ground] = 3
        veg = pred == 1
        out[veg & (hag < 0.4)] = 3
        out[veg & (hag >= 0.4) & (hag < 2.0)] = 4
        out[veg & (hag >= 2.0)] = 5
        out[pred == 2] = 6
        out[pred == 3] = 9
    else:
        for code, idx in scheme.from_vendor.items():
            out[pred == idx] = code
    return out
