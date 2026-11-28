"""Compare results with reference maps: OpenStreetMap footprints and the BDOT10k topographic database.

The maps are used as a reference ONLY: nothing from them enters the features, the training labels or
the output. They are not ground truth either - OpenStreetMap is mapped by volunteers, BDOT10k is a
generalised 1:10 000 product on its own update cycle - so the figures are agreement, not accuracy.
"""
from __future__ import annotations

import json
import shutil
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pyogrio
import rasterio
import shapely
from pyproj import Transformer
from rasterio import features
from scipy import ndimage
from shapely.geometry import Polygon, shape

from .config import Config
from .forms import FORMS, STOREY, STOREY_OFFSET
from .landcover import LEGEND
from .water import KINDS

OVERPASS = (              # public Overpass servers are often busy; try them in turn
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
MIN_AREA = 20.0        # m2: smaller footprints (sheds, kiosks) are below what the scan resolves reliably
MATCH = 0.5            # a footprint counts as found when at least this share of it is covered


def osm_path(cfg: Config, area: str) -> Path:
    return cfg.data_dir / "raw" / "osm" / f"buildings_{cfg.series}_{cfg.year}_{area}.geojson"


def fetch_osm_buildings(cfg: Config, area: str, bounds: tuple[float, float, float, float]) -> list[Polygon]:
    """Building footprints inside `bounds` (west, south, east, north in EPSG:2180), cached on disk."""
    path = osm_path(cfg, area)
    if not path.exists():
        to_geo = Transformer.from_crs(2180, 4326, always_xy=True)
        lon, lat = to_geo.transform([bounds[0], bounds[2]], [bounds[1], bounds[3]])
        query = f'[out:json][timeout:60];way["building"]({min(lat)},{min(lon)},{max(lat)},{max(lon)});out geom;'
        elements = None
        for server in OVERPASS:
            request = urllib.request.Request(server, data=urllib.parse.urlencode({"data": query}).encode(),
                                             headers={"User-Agent": "lidar-landcover (research script)"})
            try:
                with urllib.request.urlopen(request, timeout=120) as resp:
                    elements = json.load(resp)["elements"]
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                print(f"  {server}: {error}", flush=True)
        if elements is None:
            raise SystemExit("No Overpass server answered; try again later")
        to_map = Transformer.from_crs(4326, 2180, always_xy=True)
        feats = []
        for el in elements:
            if len(el.get("geometry", [])) < 4:
                continue
            x, y = to_map.transform([p["lon"] for p in el["geometry"]], [p["lat"] for p in el["geometry"]])
            feats.append({"type": "Feature", "properties": {"osm_id": el["id"], "building": el["tags"].get("building", ""), "name": el["tags"].get("name", "")},
                          "geometry": {"type": "Polygon", "coordinates": [[[round(a, 2), round(b, 2)] for a, b in zip(x, y, strict=True)]]}})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"type": "FeatureCollection", "name": "osm_buildings",
                                    "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::2180"}}, "features": feats}))
    return [shape(f["geometry"]).buffer(0) for f in json.loads(path.read_text())["features"]]


OSM_GROUPS = {            # group: (colour, ribbon width in m) - how the viewer draws the reference layer
    "building": ((255, 0, 200), 0.6), "road": ((255, 255, 255), 1.2), "railway": ((20, 20, 20), 1.2),
    "water": ((0, 220, 255), 0.8), "power": ((255, 215, 0), 0.6),
}


def _overpass(query: str) -> list[dict]:
    for server in OVERPASS:
        request = urllib.request.Request(server, data=urllib.parse.urlencode({"data": query}).encode(),
                                         headers={"User-Agent": "lidar-landcover (research script)"})
        try:
            with urllib.request.urlopen(request, timeout=180) as resp:
                return json.load(resp)["elements"]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            print(f"  {server}: {error}", flush=True)
    raise SystemExit("No Overpass server answered; try again later")


def fetch_osm_lines(cfg: Config, area: str, bounds: tuple[float, float, float, float]) -> list[dict]:
    """OpenStreetMap ways inside `bounds` (EPSG:2180) as lines for display: {"group", "closed", "xy"}.
    Buildings and water areas come as closed outlines; poles and pylons as short crosses. Cached on disk."""
    path = cfg.data_dir / "raw" / "osm" / f"lines_{cfg.series}_{cfg.year}_{area}.json"
    if not path.exists():
        to_geo = Transformer.from_crs(2180, 4326, always_xy=True)
        lon, lat = to_geo.transform([bounds[0], bounds[2]], [bounds[1], bounds[3]])
        box = f"({min(lat)},{min(lon)},{max(lat)},{max(lon)})"
        query = (f'[out:json][timeout:120];(way["building"]{box};way["highway"]{box};way["railway"]{box};way["waterway"]{box};'
                 f'way["natural"="water"]{box};way["power"~"^(line|minor_line)$"]{box};node["power"~"^(pole|tower)$"]{box};);out geom;')
        to_map = Transformer.from_crs(4326, 2180, always_xy=True)
        lines = []
        for el in _overpass(query):
            tags = el.get("tags", {})
            if el["type"] == "node":
                x, y = to_map.transform(el["lon"], el["lat"])
                lines += [{"group": "power", "closed": False, "xy": [[x - 1.5, y], [x + 1.5, y]]}, {"group": "power", "closed": False, "xy": [[x, y - 1.5], [x, y + 1.5]]}]
                continue
            if len(el.get("geometry", [])) < 2:
                continue
            group = ("building" if "building" in tags else "railway" if "railway" in tags else "power" if "power" in tags
                     else "water" if "waterway" in tags or tags.get("natural") == "water" else "road")
            x, y = to_map.transform([p["lon"] for p in el["geometry"]], [p["lat"] for p in el["geometry"]])
            lines.append({"group": group, "closed": group == "building" or tags.get("natural") == "water",
                          "xy": [[round(a, 2), round(b, 2)] for a, b in zip(x, y, strict=True)]})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(lines))
    return json.loads(path.read_text())


BDOT_URL = "https://opendata.geoportal.gov.pl/bdot10k/schemat2021/GPKG/{woj}/{teryt}_GPKG.zip"
HARD_SURFACES = ("masa bitumiczna", "beton", "kostka kamienna", "kostka prefabrykowana", "płyty betonowe", "bruk", "klinkier")


def bdot_layer(cfg: Config, layer: str, bounds: tuple[float, float, float, float]) -> tuple[list, dict[str, np.ndarray]]:
    """Geometries and attributes of one BDOT10k layer (e.g. "BUBD_A") inside `bounds` (EPSG:2180).
    The county package is downloaded once and unpacked next to the other raw data."""
    if not cfg.bdot_teryt:
        raise SystemExit("Set [reference] bdot_teryt in the config to use BDOT10k")
    folder = cfg.data_dir / "raw" / "bdot10k" / cfg.bdot_teryt
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        archive = folder.parent / f"{cfg.bdot_teryt}_GPKG.zip"
        url = BDOT_URL.format(woj=cfg.bdot_teryt[:2], teryt=cfg.bdot_teryt)
        print(f"downloading BDOT10k {cfg.bdot_teryt} ...", flush=True)
        with urllib.request.urlopen(url, timeout=600) as resp, archive.open("wb") as out:
            shutil.copyfileobj(resp, out)
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
    path = next(folder.glob(f"*__OT_{layer}.gpkg"))
    meta, _, wkb, fields = pyogrio.raw.read(path, bbox=bounds)
    return list(shapely.from_wkb(wkb)), dict(zip(meta["fields"], fields, strict=True))


def reference_buildings(cfg: Config, area: str, source: str, bounds: tuple[float, float, float, float]) -> list[Polygon]:
    if source == "osm":
        return fetch_osm_buildings(cfg, area, bounds)
    geoms, _ = bdot_layer(cfg, "BUBD_A", bounds)
    return [g.buffer(0) for g in geoms]


def check_buildings(cfg: Config, area: str = "validation", sources: tuple[str, ...] = ("bdot", "osm")) -> str:
    ours = json.loads((cfg.out_dir / f"{area}_buildings.geojson").read_text())["features"]
    polygons = [shape(f["geometry"]).buffer(0) for f in ours]
    accepted = np.array([f["properties"].get("roof_like", True) for f in ours])
    everything = shapely.union_all(polygons)
    extent = everything.convex_hull                 # compare only where we have data: flights do not fill the bounding box
    lines = [f"# Buildings against reference maps, {area} area, {cfg.series} {cfg.year}", "",
             "The maps are a reference here: not an input to the model and not ground truth.", ""]
    for source in sources:
        reference = [p for p in reference_buildings(cfg, area, source, everything.bounds) if p.area >= MIN_AREA and p.centroid.within(extent)]
        ref_union = shapely.union_all(reference)
        lines += [f"## Reference: {'BDOT10k' if source == 'bdot' else 'OpenStreetMap'}", "",
                  f"{len(reference)} footprints of at least {MIN_AREA:.0f} m2 ({ref_union.area / 1e4:.2f} ha).", "",
                  "| our objects | count | area | reference found | our objects confirmed | reference area covered | our area on a footprint |", "|---|---|---|---|---|---|---|"]
        variants = [("all candidates", np.ones(len(polygons), dtype=bool))]
        if not accepted.all():
            variants.append(("accepted", accepted))
        for title, mask in variants:
            chosen = [p for p, keep in zip(polygons, mask, strict=True) if keep]
            union = shapely.union_all(chosen) if chosen else Polygon()
            found = sum(1 for p in reference if shapely.intersection(p, union).area >= MATCH * p.area)
            confirmed = sum(1 for p in chosen if shapely.intersection(p, ref_union).area >= MATCH * p.area)
            overlap = shapely.intersection(union, ref_union).area
            lines.append(f"| {title} | {len(chosen)} | {union.area / 1e4:.2f} ha | {found} of {len(reference)} ({100 * found / max(len(reference), 1):.0f}%) | "
                         f"{confirmed} of {len(chosen)} ({100 * confirmed / max(len(chosen), 1):.0f}%) | {100 * overlap / max(ref_union.area, 1):.0f}% | {100 * overlap / max(union.area, 1):.0f}% |")
        if not accepted.all():
            rejected = [p for p, keep in zip(polygons, accepted, strict=True) if not keep]
            real = sum(1 for p in rejected if shapely.intersection(p, ref_union).area >= MATCH * p.area)
            lines += ["", f"The see-through and roof tests rejected {len(rejected)} objects: {real} lie on a reference footprint (real buildings lost), {len(rejected) - real} do not."]
        lines.append("")
    lines += [f"\"Found\" and \"confirmed\" mean at least {MATCH:.0%} of the footprint is covered."]
    text = "\n".join(lines) + "\n"
    (cfg.out_dir / f"{area}_buildings_vs_reference.md").write_text(text)
    print(text)
    return text


def check_cover(cfg: Config, area: str = "validation") -> str:
    """What our land-cover map shows where BDOT10k says water, forest, arable land, grassland, building or paved road."""
    with rasterio.open(cfg.out_dir / f"{area}_landcover_1m.tif") as src:
        cover, transform, bounds = src.read(1), src.transform, tuple(src.bounds)

    def burn(geoms: list) -> np.ndarray:
        geoms = [g for g in geoms if g is not None and not g.is_empty]
        if not geoms:
            return np.zeros(cover.shape, dtype=bool)
        return features.rasterize(geoms, out_shape=cover.shape, transform=transform, fill=0, default_value=1, dtype="uint8").astype(bool)

    water, _ = bdot_layer(cfg, "PTWP_A", bounds)
    forest, _ = bdot_layer(cfg, "PTLZ_A", bounds)
    buildings, _ = bdot_layer(cfg, "BUBD_A", bounds)
    fields_geom, fields_attr = bdot_layer(cfg, "PTTR_A", bounds)
    kind = fields_attr["RODZAJ"]
    roads, road_attr = bdot_layer(cfg, "SKJZ_L", bounds)
    width = np.nan_to_num(np.asarray(road_attr["SZEROKOSCNAWIERZCHNI"], dtype=float), nan=0.0)
    hard = np.isin(road_attr["MATERIALNAWIERZCHNI"], HARD_SURFACES) & (width >= 3.0)
    # the middle of a paved carriageway: half the surveyed width minus a metre for position error
    paved = [g.buffer(max(w / 2 - 1.0, 0.5), cap_style="flat") for g, w, keep in zip(roads, width, hard, strict=True) if keep]
    main_road = np.isin(road_attr["KLASADROGI"], ("droga zbiorcza", "droga główna", "droga główna ruchu przyśpieszonego", "droga ekspresowa", "autostrada"))
    rails, _ = bdot_layer(cfg, "SKTR_L", bounds)
    streams = [g for layer in ("SWRS_L", "SWKN_L", "SWRM_L") for g in bdot_layer(cfg, layer, bounds)[0]]
    reference = {
        "water": burn(water), "watercourse (line, 1 m each side)": burn([g.buffer(1.0, cap_style="flat") for g in streams]),
        "forest": burn(forest), "building": burn(buildings),
        "arable land": burn([g for g, k in zip(fields_geom, kind, strict=True) if k == "uprawa na gruntach ornych"]),
        "grassland": burn([g for g, k in zip(fields_geom, kind, strict=True) if k == "roślinność trawiasta"]),
        "paved road (centre strip)": burn(paved),
        "- of which collector roads and above": burn([p for p, m in zip(paved, main_road[hard], strict=True) if m]),
        "- of which local and internal roads": burn([p for p, m in zip(paved, main_road[hard], strict=True) if not m]),
        "railway track (1.5 m each side)": burn([g.buffer(1.5, cap_style="flat") for g in rails]),
    }
    codes = list(LEGEND)
    covered = ndimage.binary_fill_holes(cover > 0)        # the surveyed area; cells without returns inside it count as "empty"
    lines = [f"# Land-cover map against BDOT10k, {area} area, {cfg.series} {cfg.year}", "",
             "BDOT10k is a reference here: not an input to the model and not ground truth. It is a 1:10 000 topographic",
             "database: generalised, updated on its own schedule, and its classes are land use as much as land cover.", "",
             "Each row: where BDOT10k has this class, what our map shows there (share of the row's area).", "",
             "| BDOT10k class | area | " + " | ".join(LEGEND[c][0] for c in codes) + " | empty |", "|---|---|" + "---|" * (len(codes) + 1)]
    for name, mask in reference.items():
        inside = mask & covered
        total = int(inside.sum())
        if not total:
            continue
        share = [100 * int((cover[inside] == c).sum()) / total for c in (*codes, 0)]
        lines.append(f"| {name} | {total / 1e4:.2f} ha | " + " | ".join(f"{v:.0f}%" for v in share) + " |")
    text = "\n".join(lines) + "\n"
    (cfg.out_dir / f"{area}_landcover_vs_bdot.md").write_text(text)
    print(text)
    return text


def check_water(cfg: Config, area: str = "validation") -> str:
    """Kinds of water in our map against the kinds in BDOT10k (layer PTWP_A, attribute RODZAJ)."""
    with rasterio.open(cfg.out_dir / f"{area}_water_kinds_1m.tif") as src:
        kinds, transform, bounds = src.read(1), src.transform, tuple(src.bounds)
    with rasterio.open(cfg.out_dir / f"{area}_landcover_1m.tif") as src:
        cover = src.read(1)
    covered = ndimage.binary_fill_holes(cover > 0)
    geoms, attrs = bdot_layer(cfg, "PTWP_A", bounds)
    lines = [f"# Kinds of water against BDOT10k, {area} area, {cfg.series} {cfg.year}", "",
             "BDOT10k is a reference here: not an input and not ground truth. Mapped ponds are often overgrown or dry.", "",
             "Each row: where BDOT10k has this kind of water, what our map shows (share of the row's area inside the survey).", "",
             "| BDOT10k | area | " + " | ".join(kind.name for kind in KINDS.values()) + " | water, no kind | not water |", "|---|---|" + "---|" * (len(KINDS) + 2)]
    mapped = np.zeros(cover.shape, dtype=bool)
    for name in sorted(set(attrs["RODZAJ"])):
        chosen = [g for g, k in zip(geoms, attrs["RODZAJ"], strict=True) if k == name and g is not None and not g.is_empty]
        mask = features.rasterize(chosen, out_shape=cover.shape, transform=transform, fill=0, default_value=1, dtype="uint8").astype(bool) & covered
        mapped |= mask
        total = int(mask.sum())
        if not total:
            continue
        share = [100 * int((kinds[mask] == code).sum()) / total for code in KINDS]
        untyped = 100 * int(((cover == 1) & (kinds == 0) & mask).sum()) / total
        lines.append(f"| {name} | {total / 1e4:.2f} ha | " + " | ".join(f"{v:.0f}%" for v in share) + f" | {untyped:.0f}% | {100 - sum(share) - untyped:.0f}% |")
    near = ndimage.binary_dilation(mapped, iterations=3)
    lines += ["", "| our kind | area | within 3 m of mapped water |", "|---|---|---|"]
    for code, kind in KINDS.items():
        ours = kinds == code
        lines.append(f"| {kind.name} | {ours.sum() / 1e4:.2f} ha | {100 * int((ours & near).sum()) / max(int(ours.sum()), 1):.0f}% |")
    text = "\n".join(lines) + "\n"
    (cfg.out_dir / f"{area}_water_vs_bdot.md").write_text(text)
    print(text)
    return text


def check_forms(cfg: Config, area: str = "validation") -> str:
    """Storeys and forms of our buildings against storeys and predominant use in BDOT10k.

    Only pairs that are one building on both sides are compared: the footprint is at least half
    covered by our object and makes up at least 60% of it. Where we merged neighbours or split a
    building, height and footprint describe something else than the map does."""
    ours = [f for f in json.loads((cfg.out_dir / f"{area}_buildings.geojson").read_text())["features"] if f["properties"].get("roof_like", True)]
    polygons = [shape(f["geometry"]).buffer(0) for f in ours]
    tree = shapely.STRtree(polygons)
    geoms, attrs = bdot_layer(cfg, "BUBD_A", shapely.union_all(polygons).bounds)
    pairs = []
    candidates = 0
    for g, use, floors in zip(geoms, attrs["PRZEWAZAJACAFUNKCJABUDYNKU"], attrs["LICZBAKONDYGNACJI"], strict=True):
        g = g.buffer(0)
        if g.area < MIN_AREA:
            continue
        candidates += 1
        overlaps = [(float(polygons[i].intersection(g).area), int(i)) for i in tree.query(g)]
        if not overlaps:
            continue
        common, best = max(overlaps)
        if common >= MATCH * g.area and common >= 0.6 * polygons[best].area:
            pairs.append((ours[best]["properties"], str(use), float(floors) if floors is not None and np.isfinite(float(floors)) else float("nan")))
    lines = [f"# Building forms and storeys against BDOT10k, {area} area, {cfg.series} {cfg.year}", "",
             "BDOT10k is a reference here: not an input and not ground truth.", "",
             f"{len(pairs)} of {candidates} mapped buildings pair one-to-one with an object of ours; the rest were merged with neighbours, split or not found.", ""]
    est = np.array([p["storeys"] for p, _, _ in pairs], dtype=float)
    ref_floors = np.array([f for _, _, f in pairs])
    known = np.isfinite(ref_floors) & (ref_floors > 0)
    if known.any():
        exact, close = 100 * np.mean(est[known] == ref_floors[known]), 100 * np.mean(np.abs(est[known] - ref_floors[known]) <= 1)
        lines += [f"**Storeys** (roof height minus {STOREY_OFFSET:.0f} m, over {STOREY:.0f} m): equal to the mapped number for {exact:.0f}% of {int(known.sum())} buildings, within one for {close:.0f}%.", ""]
    names = list(FORMS)
    lines += ["**Forms.** Each row: buildings of this predominant use in BDOT10k, by the form we gave them.", "",
              "| BDOT10k use | count | " + " | ".join(names) + " | expected form |", "|---|---|" + "---|" * (len(names) + 1)]
    for use in sorted({u for _, u, _ in pairs}, key=lambda u: -sum(1 for _, v, _ in pairs if v == u)):
        forms = [p["form"] for p, v, _ in pairs if v == use]
        if len(forms) < 5:
            continue
        hits = [f for f, (_, uses) in FORMS.items() if use in uses]
        share = f"{100 * sum(1 for f in forms if f in hits) / len(forms):.0f}% ({' or '.join(hits)})" if hits else "-"
        lines.append(f"| {use} | {len(forms)} | " + " | ".join(str(forms.count(n)) for n in names) + f" | {share} |")
    text = "\n".join(lines) + "\n"
    (cfg.out_dir / f"{area}_forms_vs_bdot.md").write_text(text)
    print(text)
    return text
