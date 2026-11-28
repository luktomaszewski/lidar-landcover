"""Kinds of water: every patch of water in the land-cover map is given a kind from its size and shape.

Water itself is found by three detectors, each suited to one situation (overlay.py, surface.py):
- cells without any return inside the surveyed area: calm water of any size that is open to the sky;
- what Sentinel-2 sees as water through the year: large water, also when waves return echoes;
- points the classifier calls water, where that is physically plausible: small remainders.

Here the patches are sorted. The kinds follow BDOT10k (sea, flowing, standing), so that the result
can be compared with it; a kind is a statement about shape, not about salinity or current:
neither is measurable in these data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

OPEN, FLOWING, STANDING = 1, 2, 3


@dataclass(frozen=True)
class Kind:
    name: str
    rule: str
    colour: tuple[int, int, int]
    bdot: str                      # RODZAJ in the BDOT10k layer PTWP_A it is compared with


MIN_AREA = 20.0            # m2: smaller patches are not given a kind
OPEN_AREA = 50_000.0       # m2 (5 ha)
STRIP = 8.0                # length over mean width: at or above this a patch is a strip
STRIP_LENGTH = 40.0        # m
NEIGHBOUR = 60.0           # m: a strip is part of a watercourse if another strip or the edge of the survey is this close

KINDS: dict[int, Kind] = {
    OPEN: Kind("sea or large lake", f"a patch of at least {OPEN_AREA / 1e4:.0f} ha", (30, 90, 200), "woda morska"),
    FLOWING: Kind("river or canal", f"a strip (at least {STRIP_LENGTH:.0f} m long and {STRIP:.0f} times longer than wide) that continues: "
                  f"another strip or the edge of the survey lies within {NEIGHBOUR:.0f} m", (60, 160, 240), "woda płynąca"),
    STANDING: Kind("pond or small lake", "any other patch, including a strip that stands alone (a basin)", (120, 200, 230), "woda stojąca"),
}


def water_kinds(water: np.ndarray, surveyed: np.ndarray, cell: float = 1.0) -> np.ndarray:
    """Kind code for every water cell (0 where there is no water or the patch is too small).
    `surveyed` marks the area with data; its edge is where a river leaves the picture."""
    labels, count = ndimage.label(water, structure=np.ones((3, 3), bool))
    kinds = np.zeros(count + 1, dtype=np.uint8)
    if not count:
        return kinds[labels]
    area = ndimage.sum(water, labels, np.arange(1, count + 1)) * cell * cell
    boxes = ndimage.find_objects(labels)
    length = np.array([np.hypot(box[0].stop - box[0].start, box[1].stop - box[1].start) * cell for box in boxes])
    strip = (length >= STRIP_LENGTH) & (length * length / np.maximum(area, 1.0) >= STRIP) & (area < OPEN_AREA)
    reach = int(NEIGHBOUR / cell)
    outside = ~surveyed
    for i, box in enumerate(boxes):
        if area[i] < MIN_AREA:
            continue
        if area[i] >= OPEN_AREA:
            kinds[i + 1] = OPEN
        elif strip[i]:
            window = (slice(max(box[0].start - reach, 0), box[0].stop + reach), slice(max(box[1].start - reach, 0), box[1].stop + reach))
            near = ndimage.binary_dilation(labels[window] == i + 1, iterations=reach)
            others = np.unique(labels[window][near])
            continues = any(strip[k - 1] for k in others if k not in (0, i + 1)) or bool(outside[window][near].any()) \
                or box[0].start < reach or box[1].start < reach or box[0].stop > water.shape[0] - reach or box[1].stop > water.shape[1] - reach
            kinds[i + 1] = FLOWING if continues else STANDING
        else:
            kinds[i + 1] = STANDING
    return kinds[labels]
