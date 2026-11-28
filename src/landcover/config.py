"""Load config.toml into immutable structures."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GroundParams:
    cell: float
    max_window: float
    slope: float
    threshold: float
    scalar: float


@dataclass(frozen=True)
class Config:
    root: Path
    data_dir: Path
    series: str
    year: int
    product: str
    thin: int
    bbox: tuple[float, float, float, float]
    areas: dict[str, tuple[str, ...]]
    ortho_year: int
    ortho_color: str
    ortho_pixel: float
    sentinel_year: int
    sentinel_max_cloud: float
    bdot_teryt: str
    railway_ballast: bool
    training: tuple[Path, ...]   # configs whose training tiles the model learns from; empty = this one only
    ground: GroundParams
    k_neighbors: int
    buffer: float
    geometry_min_height: float
    scheme: str
    feature_set: str
    points_per_class: int
    trees: int
    learning_rate: float
    seed: int

    @property
    def _run(self) -> str:
        return f"{self.series}_{self.year}" + (f"_{self.product}" if self.product else "")

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw" / self._run

    @property
    def work_dir(self) -> Path:
        return self.data_dir / "work" / self._run

    @property
    def out_dir(self) -> Path:
        return self.data_dir / "out" / self._run

    @property
    def ortho_dir(self) -> Path | None:
        return self.data_dir / "raw" / f"ortho_{self.ortho_color}_{self.ortho_year}" if self.ortho_year else None

    def tiles(self, area: str) -> tuple[str, ...]:
        return self.areas[area]

    def all_tiles(self) -> tuple[str, ...]:
        return tuple(t for tiles in self.areas.values() for t in tiles)


def load_config(path: str | Path = "config.toml") -> Config:
    path = Path(path).resolve()
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    d, g, f, m = raw["data"], raw["ground"], raw["features"], raw["model"]
    o = raw.get("ortho", {})
    s = raw.get("sentinel", {})
    root = path.parent
    return Config(
        root=root,
        data_dir=(root / d["dir"]).resolve(),
        series=d["series"],
        year=int(d["year"]),
        product=str(d.get("product", "")),
        thin=max(int(d.get("thin", 1)), 1),
        bbox=tuple(d["bbox"]),
        areas={name: tuple(a["tiles"]) for name, a in raw["areas"].items()},
        ortho_year=int(o.get("year", 0)),
        ortho_color=str(o.get("color", "CIR")),
        ortho_pixel=float(o.get("pixel", 0.0)),
        sentinel_year=int(s.get("year", 0)),
        sentinel_max_cloud=float(s.get("max_cloud", 60)),
        bdot_teryt=str(raw.get("reference", {}).get("bdot_teryt", "")),
        railway_ballast=bool(raw.get("overlay", {}).get("railway_ballast", False)),
        training=tuple((root / p).resolve() for p in raw["model"].get("training", [])),
        ground=GroundParams(g["cell"], g["max_window"], g["slope"], g["threshold"], g["slope_scalar"]),
        k_neighbors=int(f["k_neighbors"]),
        buffer=float(f["buffer"]),
        geometry_min_height=float(f["geometry_min_height"]),
        scheme=m["scheme"],
        feature_set=m["feature_set"],
        points_per_class=int(m["points_per_class"]),
        trees=int(m["trees"]),
        learning_rate=float(m["learning_rate"]),
        seed=int(m["seed"]),
    )
