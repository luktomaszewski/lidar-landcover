"""Water check and ground surface type, derived by rules from lidar and the Sentinel-2 yearly composite.
Rules, not a trained classifier: there are no labels for these types.

Water. The classifier finds water but also calls flat, low ground water. A point it calls water is
kept only if that is physically plausible: it lies next to cells with no returns at all (water absorbs
the beam), or its 10 m Sentinel-2 pixel is never properly green during the year.

Surface type. How green the place is over a year separates never-green, seasonally green (arable)
and permanently green (grassland) ground; lidar says where the ground is hidden under a canopy or roof.

What was tried and did not work on this area (see RESULTS.md): finding sealed surfaces as "dark in
near infrared" (it caught one paved point in ten), and finding open water from imagery alone.
Thresholds are conventions read from the distributions; neighbouring types grade into each other.
"""
from __future__ import annotations

import numpy as np

from .features import ALL

NEVER_GREEN, SEASONAL_GREEN, PERMANENT_GREEN, UNDER_CANOPY, WATER = 1, 2, 3, 4, 5
NAMES = {NEVER_GREEN: "never_green", SEASONAL_GREEN: "seasonal_green", PERMANENT_GREEN: "permanent_green",
         UNDER_CANOPY: "under_canopy", WATER: "water"}
PALETTE = {0: (255, 255, 255, 0), NEVER_GREEN: (150, 150, 150, 255), SEASONAL_GREEN: (230, 190, 90, 255),
           PERMANENT_GREEN: (120, 200, 90, 255), UNDER_CANOPY: (30, 110, 30, 255), WATER: (60, 140, 230, 255)}

GROUND_LEVEL = 0.3       # m: water lies at ground level
CANOPY_HEIGHT = 2.0      # m: something this tall in the same 1 m cell hides the ground from above
P90_GREEN = 0.65         # yearly high NDVI below this: never properly green
P10_GREEN = 0.30         # yearly low NDVI above this: green even at its lowest (grassland, lawns)
VOID_DISTANCE = 5.0      # m: closer than this to a patch without returns


def _col(tile: dict[str, np.ndarray], name: str) -> np.ndarray:
    return tile["X"][:, ALL.index(name)].astype(np.float32)


def plausible_water(tile: dict[str, np.ndarray]) -> np.ndarray:
    """Where water is physically plausible: at ground level and either beside a data void or never green."""
    with np.errstate(invalid="ignore"):
        beside_void = _col(tile, "void_dist") <= VOID_DISTANCE
        never_green = _col(tile, "s2_ndvi_p90") < P90_GREEN
    return ~tile["noise"] & (tile["hag"] < GROUND_LEVEL) & (beside_void | never_green)


def surface_type(tile: dict[str, np.ndarray], water: np.ndarray | None = None) -> np.ndarray:
    """Surface code per point; 0 where Sentinel-2 data are missing. Meaningful for ground-level points.
    `water` marks the points already accepted as water."""
    low, high = _col(tile, "s2_ndvi_p10"), _col(tile, "s2_ndvi_p90")
    out = np.zeros(len(low), dtype=np.uint8)
    known = np.isfinite(low) & np.isfinite(high)
    out[known & (high < P90_GREEN)] = NEVER_GREEN
    out[known & (high >= P90_GREEN) & (low < P10_GREEN)] = SEASONAL_GREEN
    out[known & (high >= P90_GREEN) & (low >= P10_GREEN)] = PERMANENT_GREEN
    out[_col(tile, "hag_max1") >= CANOPY_HEIGHT] = UNDER_CANOPY
    if water is not None:
        out[water] = WATER
    return out
