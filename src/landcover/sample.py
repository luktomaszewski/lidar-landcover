"""Step 4: an independent check sample for manual labelling (stratified random sample).

Stratum = class assigned by the model. The same number of points is drawn from every stratum so
that rare classes (water, buildings) get a meaningful sample too; stratum weights restore the
true proportions. The file to label contains NEITHER the model output NOR the vendor class -
you label blind.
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

KEY_FILE = "key_DO_NOT_OPEN.json"


def draw_sample(cfg: Config, per_class: int = 75, area: str = "validation") -> None:
    scheme = SCHEMES[cfg.scheme]
    rng = np.random.default_rng(cfg.seed)
    k = len(scheme.classes)
    pdir = pred_dir(cfg, scheme.name, cfg.feature_set)
    # pass 1: stratum sizes over the whole area
    totals = np.zeros(k, dtype=np.int64)
    for tile in cfg.tiles(area):
        t = load_tile(cfg, tile)
        totals += np.bincount(np.load(pdir / f"{tile}.npy")[~t["noise"]], minlength=k)[:k]
    # pass 2: candidates from each tile in proportion to its share of the stratum (5x oversampled),
    # so that the final draw is uniform over the stratum
    pools: list[list[tuple[float, float, float, float, int]]] = [[] for _ in range(k)]
    for tile in cfg.tiles(area):
        t = load_tile(cfg, tile)
        pred = np.load(pdir / f"{tile}.npy")
        ok = ~t["noise"]
        for c in range(k):
            idx = np.flatnonzero(ok & (pred == c))
            want = min(len(idx), int(np.ceil(5 * per_class * len(idx) / max(int(totals[c]), 1))))
            for i in rng.choice(idx, want, replace=False):
                pools[c].append((float(t["x"][i]), float(t["y"][i]), float(t["z"][i]), float(t["hag"][i]), int(t["vendor"][i])))
    rows = []
    for c in range(k):
        for j in rng.choice(len(pools[c]), min(per_class, len(pools[c])), replace=False):
            rows.append((pools[c][j], c))
    order = rng.permutation(len(rows))          # shuffled so the order does not reveal the stratum
    out = cfg.out_dir / "sample"
    out.mkdir(parents=True, exist_ok=True)
    features, key = [], []
    with (out / "to_label.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "x", "y", "z", "height_above_ground", "label"])
        for new_id, o in enumerate(order, start=1):
            (x, y, z, hag, vendor), stratum = rows[o]
            writer.writerow([new_id, f"{x:.2f}", f"{y:.2f}", f"{z:.2f}", f"{hag:.2f}", ""])
            key.append({"id": new_id, "stratum": stratum, "vendor_class": vendor})
            features.append({"type": "Feature", "properties": {"id": new_id, "z": round(z, 2), "hag": round(hag, 2), "label": ""},
                             "geometry": {"type": "Point", "coordinates": [round(x, 2), round(y, 2)]}})
    (out / "to_label.geojson").write_text(json.dumps({
        "type": "FeatureCollection", "name": "to_label",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::2180"}}, "features": features}))
    (out / KEY_FILE).write_text(json.dumps({
        "scheme": scheme.name, "classes": list(scheme.classes), "stratum_weights": (totals / totals.sum()).tolist(), "points": key}, indent=1))
    print(f"{len(rows)} points to label: {out / 'to_label.csv'}")
    print("allowed values in the 'label' column:", ", ".join(scheme.classes), "(or empty = cannot tell)")


def _predictions_at(
    cfg: Config, scheme_name: str, feature_set: str, points: dict[int, tuple[float, float, float]], area: str
) -> dict[int, int]:
    """Current model output at the sample points, found by matching coordinates in the processed tiles."""
    found: dict[int, int] = {}
    pdir = pred_dir(cfg, scheme_name, feature_set)
    for tile in cfg.tiles(area):
        t = load_tile(cfg, tile)
        pred = np.load(pdir / f"{tile}.npy")
        x, y, z = t["x"], t["y"], t["z"]
        x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
        for pid, (px, py, pz) in points.items():
            if pid in found or not (x0 <= px <= x1 and y0 <= py <= y1):
                continue
            hit = np.flatnonzero((np.abs(x - px) < 0.006) & (np.abs(y - py) < 0.006) & (np.abs(z - pz) < 0.006))
            if len(hit):
                found[pid] = int(pred[hit[0]])
    return found


def evaluate_sample(cfg: Config, area: str = "validation", feature_set: str | None = None) -> str:
    """Accuracy of the CURRENT model against the labelled sample. The sample may have been drawn with
    an earlier model: its strata and weights are kept, and ratio estimators handle the difference."""
    out = cfg.out_dir / "sample"
    key = json.loads((out / KEY_FILE).read_text())
    classes: list[str] = key["classes"]
    stratum = {p["id"]: p["stratum"] for p in key["points"]}
    scheme = SCHEMES[key["scheme"]]
    vendor = {p["id"]: int(scheme.labels(np.array([p["vendor_class"]], dtype=np.uint8))[0]) for p in key["points"]}
    k = len(classes)
    labels: dict[int, int] = {}
    coords: dict[int, tuple[float, float, float]] = {}
    skipped = 0
    with (out / "to_label.csv").open() as fh:
        for row in csv.DictReader(fh):
            label = row["label"].strip()
            if not label:
                skipped += 1
                continue
            if label not in classes:
                raise SystemExit(f"point {row['id']}: unknown class '{label}'")
            labels[int(row["id"])] = classes.index(label)
            coords[int(row["id"])] = (float(row["x"]), float(row["y"]), float(row["z"]))
    if not labels:
        raise SystemExit("No labelled points - fill in the 'label' column of to_label.csv")
    feature_set = feature_set or cfg.feature_set
    current = _predictions_at(cfg, scheme.name, feature_set, coords, area)
    ids = [pid for pid in labels if pid in current]
    est = stratified_ratio_estimate(
        np.array([stratum[i] for i in ids]), np.array(key["stratum_weights"]),
        np.array([current[i] for i in ids]), np.array([labels[i] for i in ids]), k)
    with_vendor = [i for i in ids if vendor[i] < k]
    agree_vendor = sum(vendor[i] == labels[i] for i in with_vendor)
    lines = [f"# Accuracy against the manual check sample (features: {feature_set})", "",
             "Stratified estimators (Olofsson et al. 2014; ratio form after Stehman 2014).", "",
             f"Labelled points: {len(labels)}, matched to the current prediction: {len(ids)}, skipped (no label): {skipped}", "",
             f"Overall accuracy: **{100 * est.oa:.1f}% +/- {196 * est.oa_se:.1f}** (95%)", "",
             "| class | precision (user's) | recall (producer's) | share of area |", "|---|---|---|---|"]
    share = est.proportions.sum(axis=0)
    for i, name in enumerate(classes):
        lines.append(f"| {name} | {100 * est.precision[i]:.1f} +/- {196 * est.precision_se[i]:.1f} | "
                     f"{100 * est.recall[i]:.1f} +/- {196 * est.recall_se[i]:.1f} | {100 * share[i]:.1f}% |")
    if with_vendor:
        lines += ["", (f"For comparison: the vendor classification agrees with the labels on {100 * agree_vendor / len(with_vendor):.1f}% "
                       f"of {len(with_vendor)} points (plain share of the sample, no stratum weights - indicative only).")]
    text = "\n".join(lines) + "\n"
    (out / f"sample_report_{feature_set.replace('+', '_')}.md").write_text(text)
    print(text)
    return text
