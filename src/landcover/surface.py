"""Surface type of ground points, derived from how green the place is over a year (Sentinel-2 composite).

This is a rule, not a trained classifier: there are no labels for it. The thresholds are conventions
chosen from the distributions on this area, which show no natural gaps, so neighbouring types grade
into each other. What the rule cannot do: tell a paved road from bare soil (both are never green and
return the laser equally), or see anything narrower than a 10 m Sentinel pixel.
"""
from __future__ import annotations

import numpy as np

from .features import ALL

NEVER_GREEN, SEASONAL_GREEN, PERMANENT_GREEN, UNDER_CANOPY = 1, 2, 3, 4
NAMES = {NEVER_GREEN: "never_green", SEASONAL_GREEN: "seasonal_green", PERMANENT_GREEN: "permanent_green", UNDER_CANOPY: "under_canopy"}
PALETTE = {0: (255, 255, 255, 0), NEVER_GREEN: (150, 150, 150, 255), SEASONAL_GREEN: (230, 190, 90, 255),
           PERMANENT_GREEN: (120, 200, 90, 255), UNDER_CANOPY: (30, 110, 30, 255)}

CANOPY_HEIGHT = 2.0      # m: something this tall in the same 1 m cell means the satellite sees it, not the ground
P90_GREEN = 0.65         # yearly high NDVI below this: never properly green (sealed surfaces, bare ground, built-up yards)
P10_GREEN = 0.30         # yearly low NDVI above this: green even at its lowest (grassland, lawns)


def surface_type(X: np.ndarray) -> np.ndarray:
    """Surface code per point from the stored feature matrix; 0 where Sentinel-2 data are missing."""
    low = X[:, ALL.index("s2_ndvi_p10")].astype(np.float32)
    high = X[:, ALL.index("s2_ndvi_p90")].astype(np.float32)
    cover = X[:, ALL.index("hag_max1")].astype(np.float32)
    out = np.zeros(len(X), dtype=np.uint8)
    known = np.isfinite(low) & np.isfinite(high)
    out[known & (high < P90_GREEN)] = NEVER_GREEN
    out[known & (high >= P90_GREEN) & (low < P10_GREEN)] = SEASONAL_GREEN
    out[known & (high >= P90_GREEN) & (low >= P10_GREEN)] = PERMANENT_GREEN
    out[cover >= CANOPY_HEIGHT] = UNDER_CANOPY
    return out
