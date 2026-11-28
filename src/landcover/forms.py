"""Forms of buildings: every modelled building is sorted by what the scan measures - height, footprint
and roof - into a form. A form is a statement about shape, not about use: a school and an office of
the same size are the same form. BDOT10k records use and the number of storeys, which is what the
forms and the storey estimate are compared with (reference.py, `check-forms`).
"""
from __future__ import annotations

STOREY = 3.0               # m per storey ...
STOREY_OFFSET = 1.0        # ... after taking this off the roof height (parapet, roof structure, plinth)
LARGE = 400.0              # m2: footprint from which a building is "large"
PITCHED = 10.0             # degrees: a roof face steeper than this is pitched

# form: (rule, the predominant uses in BDOT10k it is compared with)
FORMS: dict[str, tuple[str, tuple[str, ...]]] = {
    "irregular structure": ("solid but without roof planes, modelled as flat levels (a ruin, a plant)", ()),
    "tower block": ("9 storeys or more", ("budynek wielorodzinny",)),
    "block": ("4 to 8 storeys", ("budynek wielorodzinny",)),
    "large building": (f"2 or 3 storeys, footprint of {LARGE:.0f} m2 or more", ()),
    "house": (f"2 or 3 storeys, footprint under {LARGE:.0f} m2", ("budynek jednorodzinny",)),
    "hall": (f"1 storey, footprint of {LARGE:.0f} m2 or more", ("obiekt handlowo-usługowy", "magazyn", "dom towarowy lub handlowy", "hala sportowa")),
    "low small building": (f"1 storey, footprint under {LARGE:.0f} m2 (outbuilding, garage, bungalow)", ("budynek gospodarczy", "garaż")),
}


def storeys(height: float) -> int:
    """Storeys estimated from the typical roof height above ground."""
    return max(round((height - STOREY_OFFSET) / STOREY), 1)


def building_form(area: float, height: float, kind: str) -> str:
    if kind == "levels":
        return "irregular structure"
    floors = storeys(height)
    if floors >= 9:
        return "tower block"
    if floors >= 4:
        return "block"
    if floors >= 2:
        return "large building" if area >= LARGE else "house"
    return "hall" if area >= LARGE else "low small building"


def roof_form(faces: list[dict]) -> str:
    """flat, pitched or mixed, by the share of roof area on faces steeper than PITCHED degrees."""
    total = sum(f["area"] for f in faces)
    if not total:
        return "unknown"
    share = sum(f["area"] for f in faces if f["slope"] > PITCHED) / total
    return "pitched" if share >= 0.6 else "flat" if share < 0.3 else "mixed"
