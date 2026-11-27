"""Step 1: LAZ tile -> ground, height above ground, features. Output: one .npz per tile."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .cloud import read_with_buffer
from .config import Config
from .features import ALL, compute_features
from .ground import classify_ground
from .sentinel import composite_path


def process_tile(cfg: Config, tile: str) -> dict[str, Any]:
    t0 = time.time()
    cloud = read_with_buffer(cfg.raw_dir / f"{tile}.laz", cfg.buffer, cfg.thin)
    last = cloud.return_number == cloud.num_returns
    is_ground, low_noise, hag, dem = classify_ground(cloud.x, cloud.y, cloud.z, last, cfg.ground)
    high_noise = hag > 80.0                       # birds, clouds; nothing in this valley grows that tall
    valid = ~(low_noise | high_noise)
    X = compute_features(cloud, hag, is_ground, valid, dem, cfg.k_neighbors, cfg.geometry_min_height, cfg.ortho_dir, composite_path(cfg))

    core = cloud.core
    vendor = cloud.vendor_class[core]
    own = is_ground[core]
    ref = vendor == 2
    labelled = np.isin(vendor, (2, 3, 4, 5, 6, 9))
    extent = (cloud.x[core].max() - cloud.x[core].min()) * (cloud.y[core].max() - cloud.y[core].min())
    stats: dict[str, Any] = {
        "tile": tile,
        "points": int(core.sum()),
        "density_pts_m2": float(core.sum() / extent),
        "noise_own": int((~valid)[core].sum()),
        "noise_vendor": int((vendor == 7).sum()),
        # agreement of our ground with vendor class 2 (only points the vendor classified)
        "ground_recall": float((own & ref & labelled).sum() / max(int((ref & labelled).sum()), 1)),
        "ground_precision": float((own & ref & labelled).sum() / max(int((own & labelled).sum()), 1)),
        "ground_or_low_precision": float((own & np.isin(vendor, (2, 3))).sum() / max(int((own & labelled).sum()), 1)),
        "seconds": 0.0,
    }
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cfg.work_dir / f"{tile}.npz",
        X=X.astype(np.float16), names=np.array(ALL),
        x=cloud.x[core], y=cloud.y[core], z=cloud.z[core].astype(np.float32),
        vendor=vendor, is_ground=own, noise=(~valid)[core], hag=hag[core],
    )
    stats["seconds"] = round(time.time() - t0, 1)
    (cfg.work_dir / f"{tile}.json").write_text(json.dumps(stats, indent=2))
    return stats


def process_all(cfg: Config, force: bool = False) -> None:
    for tile in cfg.all_tiles():
        if not force and (cfg.work_dir / f"{tile}.npz").exists():
            print(f"{tile}: already processed")
            continue
        s = process_tile(cfg, tile)
        print(
            f"{tile}: {s['points'] / 1e6:.1f} M pts, {s['density_pts_m2']:.1f} pts/m2, "
            f"own ground vs vendor: recall {s['ground_recall']:.3f}, precision {s['ground_precision']:.3f} "
            f"(incl. vendor low veg {s['ground_or_low_precision']:.3f}), {s['seconds']:.0f} s",
            flush=True,
        )


def load_tile(cfg: Config, tile: str) -> dict[str, np.ndarray]:
    path: Path = cfg.work_dir / f"{tile}.npz"
    with np.load(path) as data:
        return {key: data[key] for key in data.files}
