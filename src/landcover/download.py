"""Download LAZ tiles from the Polish Geoportal (open GUGiK data).

The tile index is a WFS service; every tile carries a `url_do_pobrania` (download URL) attribute.
Note: the axis order in the query is (northing, easting), as EPSG:2180 defines it.
Attribute names (godlo = sheet id, akt_rok = year, ...) are the service's own and stay in Polish.
"""
from __future__ import annotations

import csv
import re
import subprocess
import urllib.request
from pathlib import Path

from .config import Config

WFS = (
    "https://mapy.geoportal.gov.pl/wss/service/PZGIK/DanePomiaroweLidar{series}/WFS/Skorowidze"
    "?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature"
    "&TYPENAMES=gugik:SkorowidzDanychPomiarowychLIDAR{year}&SRSNAME=EPSG:2180&BBOX={bbox},EPSG:2180"
)
ORTHO_WFS = (
    "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WFS/Skorowidze"
    "?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature"
    "&TYPENAMES=gugik:SkorowidzOrtofomapy{year}&SRSNAME=EPSG:2180&BBOX={bbox},EPSG:2180"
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
        outline = re.search(r"<gml:posList[^>]*>([^<]*)<", member)
        row["outline"] = outline.group(1).strip() if outline else ""     # northing easting pairs, EPSG:2180
        # one index year can hold several flights; they differ by the folder in the download URL
        if cfg.product and f"/{cfg.product}/" not in row["url_do_pobrania"]:
            continue
        tiles.append(row)
    return tiles


def _fetch(url: str, target: Path) -> None:
    """Download with curl to a temporary name, then rename. curl resumes a broken transfer and gives
    up on a stalled one (under 10 kB/s for 30 s), which a plain socket timeout did not catch reliably."""
    tmp = target.with_suffix(target.suffix + ".part")
    command = ["curl", "--fail", "--silent", "--show-error", "--location", "--continue-at", "-", "--retry", "8", "--retry-all-errors",
               "--retry-delay", "5", "--speed-limit", "10000", "--speed-time", "30", "--output", str(tmp), url]
    for _ in range(5):
        if subprocess.run(command, check=False).returncode == 0:
            tmp.rename(target)
            return
    raise SystemExit(f"Could not download {url}")


def download_ortho(cfg: Config) -> list[Path]:
    """Download orthophoto sheets of the configured year and colour that cover the bounding box."""
    if cfg.ortho_dir is None:
        return []
    url = ORTHO_WFS.format(year=cfg.ortho_year, bbox=",".join(f"{v:.0f}" for v in cfg.bbox))
    with urllib.request.urlopen(url, timeout=120) as resp:
        xml = resp.read().decode("utf-8")
    cfg.ortho_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for member in xml.split("<wfs:member>")[1:]:
        colour = re.search(r"<gugik:kolor>([^<]*)<", member)
        link = re.search(r"<gugik:url_do_pobrania>([^<]*)<", member)
        pixel = re.search(r"<gugik:piksel>([^<]*)<", member)
        if not colour or not link or colour.group(1) != cfg.ortho_color:
            continue
        if cfg.ortho_pixel and (not pixel or abs(float(pixel.group(1)) - cfg.ortho_pixel) > 1e-6):
            continue
        target = cfg.ortho_dir / link.group(1).rsplit("/", 1)[-1]
        if not target.exists():
            print(f"downloading orthophoto {target.name} ...", flush=True)
            _fetch(link.group(1), target)
        paths.append(target)
    print(f"{len(paths)} orthophoto sheets in {cfg.ortho_dir}")
    return paths


def download(cfg: Config) -> list[Path]:
    """Download the tiles listed in config.toml. Files already present are left alone."""
    index = {row["godlo"]: row for row in fetch_index(cfg)}
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    with (cfg.raw_dir / "index.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=(*FIELDS, "outline"))
        writer.writeheader()
        writer.writerows(index.values())
    paths = []
    for tile in cfg.all_tiles():
        if tile not in index:
            raise SystemExit(f"Tile {tile} is not in the {cfg.series} {cfg.year} index")
        target = cfg.raw_dir / f"{tile}.laz"
        if not target.exists():
            print(f"downloading {tile} ...", flush=True)
            _fetch(index[tile]["url_do_pobrania"], target)
        paths.append(target)
    print(f"{len(paths)} tiles in {cfg.raw_dir}")
    download_ortho(cfg)
    return paths
