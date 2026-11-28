"""Step 2: training and prediction.

Classifier: histogram gradient boosting (scikit-learn). It is an ensemble of decision trees,
i.e. automatically chosen thresholds.
Training labels: the vendor classification on the training area ("weak" labels: cheap, imperfect).
A rule-based classifier with hand-set thresholds is included as a baseline.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .classes import IGNORE, SCHEMES, Scheme
from .config import Config, load_config
from .features import ALL, FEATURE_SETS
from .process import load_tile


def feature_columns(feature_set: str) -> list[int]:
    return [ALL.index(name) for name in FEATURE_SETS[feature_set]]


def _sample(cfg: Config, scheme: Scheme, feature_set: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    cols = feature_columns(feature_set)
    tiles = cfg.tiles("train")
    per_tile = cfg.points_per_class // len(tiles)
    Xs, ys = [], []
    for tile in tiles:
        t = load_tile(cfg, tile)
        labels = scheme.labels(t["vendor"])
        labels[t["noise"]] = IGNORE
        for c in range(len(scheme.classes)):
            idx = np.flatnonzero(labels == c)
            if len(idx) > per_tile:
                idx = rng.choice(idx, per_tile, replace=False)
            Xs.append(t["X"][np.sort(idx)][:, cols].astype(np.float32))
            ys.append(np.full(len(idx), c, dtype=np.uint8))
    return np.concatenate(Xs), np.concatenate(ys)


def training_sample(cfg: Config, scheme: Scheme, feature_set: str) -> tuple[np.ndarray, np.ndarray]:
    """Training points: from this run's training tiles, or from those of every run listed under
    [model] training (always in the listed order, so each run that lists them trains the same model)."""
    sources = [load_config(path) for path in cfg.training] or [cfg]
    parts = [_sample(source, scheme, feature_set) for source in sources]
    return np.concatenate([X for X, _ in parts]), np.concatenate([y for _, y in parts])


def model_path(cfg: Config, scheme: str, feature_set: str) -> Path:
    return cfg.out_dir / f"model_{scheme}_{feature_set.replace('+', '_')}.joblib"


def train(cfg: Config, scheme_name: str | None = None, feature_set: str | None = None) -> None:
    scheme = SCHEMES[scheme_name or cfg.scheme]
    feature_set = feature_set or cfg.feature_set
    X, y = training_sample(cfg, scheme, feature_set)
    counts = np.bincount(y, minlength=len(scheme.classes))
    print("training sample:", dict(zip(scheme.classes, counts.tolist(), strict=True)), flush=True)
    clf = HistGradientBoostingClassifier(
        max_iter=cfg.trees, learning_rate=cfg.learning_rate, max_leaf_nodes=63, min_samples_leaf=50, l2_regularization=1.0,
        class_weight="balanced", early_stopping=False,
        random_state=cfg.seed,
    )
    clf.fit(X, y)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    path = model_path(cfg, scheme.name, feature_set)
    joblib.dump({"model": clf, "scheme": scheme.name, "feature_set": feature_set, "features": FEATURE_SETS[feature_set]}, path)
    path.with_suffix(".json").write_text(json.dumps({
        "scheme": scheme.name, "feature_set": feature_set, "features": FEATURE_SETS[feature_set],
        "train_tiles": [t for source in ([load_config(path) for path in cfg.training] or [cfg]) for t in source.tiles("train")], "sample": dict(zip(scheme.classes, counts.tolist(), strict=True)),
        "iterations": int(clf.n_iter_), "series": cfg.series, "year": cfg.year,
    }, indent=2))
    print(f"model saved: {path} ({clf.n_iter_} iterations)")


def predict_tile(bundle: dict, tile: dict[str, np.ndarray], chunk: int = 1_000_000) -> np.ndarray:
    cols = feature_columns(bundle["feature_set"])
    X = tile["X"]
    pred = np.empty(len(X), dtype=np.uint8)
    for start in range(0, len(X), chunk):
        part = X[start : start + chunk][:, cols].astype(np.float32)
        pred[start : start + chunk] = bundle["model"].predict(part)
    return pred


# ---------------------------------------------------------------- rule-based classifier (baseline)

def rules_predict(tile: dict[str, np.ndarray], scheme: Scheme) -> np.ndarray:
    """Hand-set thresholds on height, returns and intensity. Base scheme only. Thresholds were eyeballed on the training area
    and are deliberately simple.
    """
    if scheme.name != "base":
        raise ValueError("rules are defined for the base scheme only")
    f = {name: tile["X"][:, ALL.index(name)].astype(np.float32) for name in
         ("hag", "multi4", "ground4", "planarity", "int_mean4", "n4", "dem_rel")}
    pred = np.zeros(len(f["hag"]), dtype=np.uint8)                       # default: ground and low cover
    pred[f["hag"] >= 0.4] = 1                                            # anything above 40 cm = vegetation
    roof = (f["hag"] >= 2.0) & (f["multi4"] < 0.25) & (f["ground4"] < 0.10) & (f["planarity"] > 0.4)
    pred[roof] = 2                                                       # high, opaque, flat = roof
    water = (f["hag"] < 0.3) & (f["int_mean4"] < 110) & (f["n4"] < 8.0) & (f["dem_rel"] < 0.5)
    pred[water] = 3                                                      # low, dark, sparse = water
    return pred
