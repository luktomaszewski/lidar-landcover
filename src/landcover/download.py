"""Download LAZ tiles from the Polish Geoportal (open GUGiK data).

The tile index is a WFS service; every tile carries a `url_do_pobrania` (download URL) attribute.
Note: the axis order in the query is (northing, easting), as EPSG:2180 defines it.
Attribute names (godlo = sheet id, akt_rok = year, ...) are the service's own and stay in Polish.
"""
from __future__ import annotations

import csv
import re
import shutil
import urllib.request
from pathlib import Path

from .config import Config

WFS = (
    "https://mapy.geoportal.gov.pl/wss/service/PZGIK/DanePomiaroweLidar{series}/WFS/Skorowidze"
    "?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature"
    "&TYPENAMES=gugik:SkorowidzDanychPomiarowychLIDAR{year}&SRSNAME=EPSG:2180&BBOX={bbox},EPSG:2180"
)
FIELDS = ("godlo", "akt_rok", "char_przestrz", "uklad_h", "format", "nr_zglosz", "blad_sr_wys", "url_do_pobrania")


def fetch_index(cfg: Config) -> list[dict[str, str]]:
    """Return the tiles (attribute dicts) for the configured series, year and bounding box."""
    url = WFS.format(series=cfg.series, year=cfg.year, bbox=",".join(f"{v:.0f}" for v in cfg.bbox))
    with urllib.request.urlopen(url, timeout=120) as resp:
        xml = resp.read().decode("utf-8")
    tiles = []
    for member in xml.split("<wfs:member>")[1:]:
        row = {}
        for field in FIELDS:
            m = re.search(rf"<gugik:{field}>([^<]*)<", member)
            row[field] = m.group(1) if m else ""
        tiles.append(row)
    return tiles


def download(cfg: Config) -> list[Path]:
    """Download the tiles listed in config.toml. Files already present are left alone."""
    index = {row["godlo"]: row for row in fetch_index(cfg)}
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    with (cfg.raw_dir / "index.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(index.values())
    paths = []
    for tile in cfg.all_tiles():
        if tile not in index:
            raise SystemExit(f"Tile {tile} is not in the {cfg.series} {cfg.year} index")
        target = cfg.raw_dir / f"{tile}.laz"
        if not target.exists():
            print(f"downloading {tile} ...", flush=True)
            tmp = target.with_suffix(".part")
            with urllib.request.urlopen(index[tile]["url_do_pobrania"], timeout=600) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out)
            tmp.rename(target)
        paths.append(target)
    print(f"{len(paths)} tiles in {cfg.raw_dir}")
    return paths
