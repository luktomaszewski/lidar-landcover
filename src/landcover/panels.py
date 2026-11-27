"""Render one image per check-sample point to make manual labelling fast.

Every panel is drawn from the raw cloud only (colour, height above ground, returns). It shows
neither the model output nor the vendor class, so labelling stays blind.
"""
from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import Config
from .features import ALL
from .process import load_tile

HALF = 30.0        # half-width of the top views [m]
SLAB = 1.5         # half-thickness of the cross-section slab [m]
COLUMNS = ("hag", "num_returns", "return_number", "red", "green", "blue", "intensity")


def _collect(cfg: Config, points: list[dict[str, float]], area: str) -> list[dict[str, np.ndarray]]:
    """For every sample point gather the cloud within HALF metres, across tile borders."""
    parts: list[list[dict[str, np.ndarray]]] = [[] for _ in points]
    cols = [ALL.index(name) for name in COLUMNS]
    for tile in cfg.tiles(area):
        t = load_tile(cfg, tile)
        x, y = t["x"], t["y"]
        x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
        for i, p in enumerate(points):
            if p["x"] + HALF < x0 or p["x"] - HALF > x1 or p["y"] + HALF < y0 or p["y"] - HALF > y1:
                continue
            m = (np.abs(x - p["x"]) <= HALF) & (np.abs(y - p["y"]) <= HALF) & ~t["noise"]
            if m.any():
                feats = t["X"][m][:, cols].astype(np.float32)
                parts[i].append({"x": x[m] - p["x"], "y": y[m] - p["y"], "z": t["z"][m].astype(np.float32),
                                 **{name: feats[:, j] for j, name in enumerate(COLUMNS)}})
    return [{key: np.concatenate([part[key] for part in ps]) for key in ps[0]} for ps in parts]


def _draw(pid: int, p: dict[str, float], c: dict[str, np.ndarray], path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8, 8), dpi=100)
    order = np.argsort(c["z"])                                   # highest points drawn last = view from above
    rgb = np.clip(np.column_stack([c["red"], c["green"], c["blue"]])[order] * 1.6, 0, 1)

    ax = axes[0, 0]
    ax.scatter(c["x"][order], c["y"][order], c=rgb, s=1.5, marker="s", linewidths=0)
    ax.set_title("colour, top view (60 m)")
    ax = axes[0, 1]
    sc = ax.scatter(c["x"][order], c["y"][order], c=np.clip(c["hag"][order], 0, 25), s=1.5, marker="s", linewidths=0, cmap="viridis", vmin=0, vmax=25)
    fig.colorbar(sc, ax=ax, fraction=0.046, label="height above ground [m]")
    ax.set_title("height above ground, top view")
    for ax in axes[0]:
        ax.plot(0, 0, marker="+", color="red", markersize=18, markeredgewidth=1.5)
        ax.plot(0, 0, marker="o", color="red", markersize=14, fillstyle="none", markeredgewidth=1.2)
        ax.set_xlim(-HALF, HALF)
        ax.set_ylim(-HALF, HALF)
        ax.set_aspect("equal")
        ax.set_xticks([-20, 0, 20])
        ax.set_yticks([-20, 0, 20])

    single = c["num_returns"] <= 1
    first = ~single & (c["return_number"] <= 1)
    for ax, along, across, name in ((axes[1, 0], c["x"], c["y"], "west-east"), (axes[1, 1], c["y"], c["x"], "south-north")):
        slab = np.abs(across) <= SLAB
        for mask, colour, label in ((single, "black", "single return"), (first, "tab:green", "first of many"),
                                    (~single & ~first, "tab:brown", "later return")):
            m = slab & mask
            ax.scatter(along[m], c["z"][m], s=3, color=colour, linewidths=0, label=label)
        ax.plot(0, p["z"], marker="o", color="red", markersize=12, fillstyle="none", markeredgewidth=1.5)
        zc = c["z"][slab]
        lo = float(np.percentile(zc, 1)) - 1 if len(zc) else p["z"] - 5
        ax.set_ylim(lo, max(lo + 12, float(zc.max()) + 1 if len(zc) else lo + 12))
        ax.set_xlim(-HALF, HALF)
        ax.set_title(f"section {name} (3 m slab)")
        ax.set_xlabel("m")
    axes[1, 0].legend(loc="upper left", fontsize=7, markerscale=3)
    fig.suptitle(f"point {pid}   height above ground {p['hag']:.2f} m   z {p['z']:.1f} m", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render_panels(cfg: Config, area: str = "validation", only: list[int] | None = None) -> None:
    out = cfg.out_dir / "sample"
    with (out / "to_label.csv").open() as fh:
        rows = [(int(r["id"]), {"x": float(r["x"]), "y": float(r["y"]), "z": float(r["z"]), "hag": float(r["height_above_ground"])})
                for r in csv.DictReader(fh)]
    if only:
        rows = [r for r in rows if r[0] in set(only)]
    clouds = _collect(cfg, [p for _, p in rows], area)
    (out / "panels").mkdir(exist_ok=True)
    for (pid, p), cloud in zip(rows, clouds, strict=True):
        _draw(pid, p, cloud, str(out / "panels" / f"{pid:03d}.png"))
    print(f"{len(rows)} panels in {out / 'panels'}")
