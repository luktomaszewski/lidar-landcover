"""Check sample for the ground surface types: draw, and score against manual labels.

Same design as sample.py: strata are the surface types assigned by the rule, the same number of points
is drawn from each, and the file to label carries no hint of the rule's answer.
"""
from __future__ import annotations

import csv
import json

import numpy as np

from .accuracy import stratified_ratio_estimate
from .classes import SCHEMES
from .config import Config
from .evaluate import pred_dir
from .process import load_tile
from .surface import NAMES, plausible_water, surface_type

DIR = "sample_surface"
KEY_FILE = "key_DO_NOT_OPEN.json"
# what a person can tell from an image -> the surface type it should fall into
LABELS = {
    "paved": 1, "bare_ground": 1,          # never green
    "arable_field": 2,                     # seasonally green
    "grass": 3,                            # permanently green
    "under_trees_or_roof": 4,
    "water": 5,
}


def draw_surface_sample(cfg: Config, per_class: int = 75, area: str = "validation") -> None:
    rng = np.random.default_rng(cfg.seed + 1)
    pdir = pred_dir(cfg, SCHEMES[cfg.scheme].name, cfg.feature_set)
    codes = list(NAMES)
    pools: dict[int, list[tuple[float, float, float, float]]] = {c: [] for c in codes}
    totals = dict.fromkeys(codes, 0)
    per_tile = []
    for tile in cfg.tiles(area):
        t = load_tile(cfg, tile)
        pred = np.load(pdir / f"{tile}.npy")
        water = (pred == 3) & plausible_water(t)
        surface = np.where(((pred == 0) | water) & ~t["noise"], surface_type(t, water), 0)
        per_tile.append((t, surface))
        for c in codes:
            totals[c] += int((surface == c).sum())
    for t, surface in per_tile:
        for c in codes:
            idx = np.flatnonzero(surface == c)
            want = min(len(idx), int(np.ceil(5 * per_class * len(idx) / max(totals[c], 1))))
            for i in rng.choice(idx, want, replace=False):
                pools[c].append((float(t["x"][i]), float(t["y"][i]), float(t["z"][i]), float(t["hag"][i])))
    rows = [(pools[c][j], c) for c in codes for j in rng.choice(len(pools[c]), min(per_class, len(pools[c])), replace=False)]
    order = rng.permutation(len(rows))
    out = cfg.out_dir / DIR
    out.mkdir(parents=True, exist_ok=True)
    key = []
    with (out / "to_label.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "x", "y", "z", "height_above_ground", "label"])
        for new_id, o in enumerate(order, start=1):
            (x, y, z, hag), stratum = rows[o]
            writer.writerow([new_id, f"{x:.2f}", f"{y:.2f}", f"{z:.2f}", f"{hag:.2f}", ""])
            key.append({"id": new_id, "stratum": stratum})
    total = sum(totals.values())
    (out / KEY_FILE).write_text(json.dumps({"stratum_weights": {str(c): totals[c] / total for c in codes}, "points": key}, indent=1))
    print(f"{len(rows)} ground points to label: {out / 'to_label.csv'}")
    print("allowed labels:", ", ".join(LABELS), "(or empty = cannot tell)")


def _surface_at(cfg: Config, points: dict[int, tuple[float, float, float]], area: str) -> dict[int, int]:
    """Surface type the CURRENT rules give at the sample points, found by matching coordinates."""
    found: dict[int, int] = {}
    pdir = pred_dir(cfg, SCHEMES[cfg.scheme].name, cfg.feature_set)
    for tile in cfg.tiles(area):
        t = load_tile(cfg, tile)
        x, y, z = t["x"], t["y"], t["z"]
        x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
        surface = None
        for pid, (px, py, pz) in points.items():
            if pid in found or not (x0 <= px <= x1 and y0 <= py <= y1):
                continue
            hit = np.flatnonzero((np.abs(x - px) < 0.006) & (np.abs(y - py) < 0.006) & (np.abs(z - pz) < 0.006))
            if len(hit):
                if surface is None:
                    surface = surface_type(t, (np.load(pdir / f"{tile}.npy") == 3) & plausible_water(t))
                found[pid] = int(surface[hit[0]])
    return found


def evaluate_surface_sample(cfg: Config, area: str = "validation") -> str:
    """Score the current surface rules. The sample keeps the strata it was drawn with, so the rules
    can change afterwards; ratio estimators handle the difference."""
    out = cfg.out_dir / DIR
    key = json.loads((out / KEY_FILE).read_text())
    stratum = {p["id"]: p["stratum"] for p in key["points"]}
    strata_codes = sorted(int(c) for c in key["stratum_weights"])
    weights = np.array([key["stratum_weights"][str(c)] for c in strata_codes])
    labels: dict[int, int] = {}
    names: dict[int, str] = {}
    coords: dict[int, tuple[float, float, float]] = {}
    skipped = 0
    with (out / "to_label.csv").open() as fh:
        for row in csv.DictReader(fh):
            label = row["label"].strip()
            if label not in LABELS:
                skipped += 1
                continue
            pid = int(row["id"])
            labels[pid], names[pid] = LABELS[label], label
            coords[pid] = (float(row["x"]), float(row["y"]), float(row["z"]))
    if not labels:
        raise SystemExit("No labelled points - fill in the 'label' column of to_label.csv")
    current = _surface_at(cfg, coords, area)
    ids = [pid for pid in labels if pid in current]
    codes = list(NAMES)
    index = {c: i for i, c in enumerate(codes)}
    est = stratified_ratio_estimate(
        np.array([strata_codes.index(stratum[i]) for i in ids]), weights,
        np.array([index.get(current[i], 0) for i in ids]), np.array([index[labels[i]] for i in ids]), len(codes))
    lines = ["# Ground surface types against the manual check sample", "",
             f"Labelled points: {len(labels)}, matched: {len(ids)}, skipped: {skipped}", "",
             f"Overall accuracy: **{100 * est.oa:.1f}% +/- {196 * est.oa_se:.1f}** (95%)", "",
             "| surface type | precision | recall | share of ground |", "|---|---|---|---|"]
    share = est.proportions.sum(axis=0)
    for i, c in enumerate(codes):
        lines.append(f"| {NAMES[c]} | {100 * est.precision[i]:.1f} +/- {196 * est.precision_se[i]:.1f} | "
                     f"{100 * est.recall[i]:.1f} +/- {196 * est.recall_se[i]:.1f} | {100 * share[i]:.1f}% |")
    lines += ["", "Labels by assigned type (sample counts, unweighted):", "", "| label | " + " | ".join(NAMES[c] for c in codes) + " | none |", "|---|" + "---|" * (len(codes) + 1)]
    for name in LABELS:
        counts = [sum(1 for i in ids if names[i] == name and current[i] == c) for c in codes]
        none = sum(1 for i in ids if names[i] == name and current[i] not in index)
        lines.append(f"| {name} | " + " | ".join(str(v) for v in counts) + f" | {none} |")
    text = "\n".join(lines) + "\n"
    (out / "sample_report.md").write_text(text)
    print(text)
    return text
