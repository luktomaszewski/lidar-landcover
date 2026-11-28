"""The final land-cover legend: one code per point or map cell, combining the classifier output,
the height split of vegetation, the water check and the ground surface type."""
from __future__ import annotations

import numpy as np

from .surface import NEVER_GREEN, PERMANENT_GREEN, SEASONAL_GREEN, WATER

# code: (name, colour)
LEGEND: dict[int, tuple[str, tuple[int, int, int]]] = {
    1: ("water", (60, 140, 230)),
    2: ("building", (210, 40, 40)),
    3: ("trees (above 2 m)", (30, 110, 30)),
    4: ("shrubs and tall crops (0.4-2 m)", (150, 190, 60)),
    5: ("arable land (seasonally green)", (235, 200, 110)),
    6: ("grassland (permanently green)", (150, 215, 120)),
    7: ("never-green ground", (140, 140, 140)),
    8: ("ground under cover and other", (205, 195, 170)),
    9: ("sealed surface (dark asphalt)", (70, 70, 80)),
    10: ("railway ballast", (150, 70, 160)),
    11: ("sand and bright bare ground", (240, 225, 160)),
}


def landcover_codes(las_code: np.ndarray, surface: np.ndarray | None) -> np.ndarray:
    """ASPRS codes (2 ground, 3/4/5 vegetation by height, 6 building, 9 water) plus the ground
    surface type -> legend codes. Without surface data all ground becomes "other ground"."""
    out = np.zeros(las_code.shape, dtype=np.uint8)
    ground = np.isin(las_code, (2, 3))
    out[ground] = 8
    if surface is not None:
        out[ground & (surface == SEASONAL_GREEN)] = 5
        out[ground & (surface == PERMANENT_GREEN)] = 6
        out[ground & (surface == NEVER_GREEN)] = 7
        out[surface == WATER] = 1
    out[las_code == 4] = 4
    out[las_code == 5] = 3
    out[las_code == 6] = 2
    out[las_code == 9] = 1
    return out
