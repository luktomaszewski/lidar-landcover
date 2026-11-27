"""Step 3: predict both areas and report agreement with the vendor classification."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.inspection import permutation_importance

from .accuracy import block_bootstrap, blocks_confusion, format_report
from .classes import IGNORE, SCHEMES
from .config import Config
from .model import feature_columns, model_path, predict_tile, rules_predict
from .process import load_tile


def pred_dir(cfg: Config, scheme: str, feature_set: str) -> Path:
    return cfg.work_dir / f"pred_{scheme}_{feature_set.replace('+', '_')}"


def evaluate(cfg: Config, scheme_name: str | None = None, feature_set: str | None = None, every: int = 1) -> str:
    """With `every` > 1 only every n-th point is classified: a quick comparison of variants.
    Predictions are stored (for `sample` and `products`) only for a full run."""
    scheme = SCHEMES[scheme_name or cfg.scheme]
    feature_set = feature_set or cfg.feature_set
    bundle = joblib.load(model_path(cfg, scheme.name, feature_set))
    k = len(scheme.classes)
    out = pred_dir(cfg, scheme.name, feature_set)
    out.mkdir(parents=True, exist_ok=True)
    report = [f"# Report: scheme `{scheme.name}`, features `{feature_set}`, data {cfg.series} {cfg.year}", "",
              "Reference = vendor classification stored in the LAZ files. This measures AGREEMENT with the vendor, not ground truth.",
              "95% intervals from a block bootstrap (100 m blocks).",
              *([f"Quick run: every {every}th point."] if every > 1 else []), ""]
    importance_sample: tuple[np.ndarray, np.ndarray] | None = None
    for area, note in (("validation", "never seen by the model"), ("train", "the model was trained here - for comparison only")):
        cms: dict[str, list[np.ndarray]] = {"model": [], "rules": []}
        for tile in cfg.tiles(area):
            t = load_tile(cfg, tile)
            if every > 1:
                t = {key: (value if key == "names" else value[::every]) for key, value in t.items()}
            ref = scheme.labels(t["vendor"])
            ref[t["noise"]] = IGNORE
            ok = ref != IGNORE
            pred = predict_tile(bundle, t)
            if every == 1:
                np.save(out / f"{tile}.npy", pred)
            cms["model"].append(blocks_confusion(t["x"][ok], t["y"][ok], ref[ok], pred[ok], k))
            if scheme.name == "base":
                cms["rules"].append(blocks_confusion(t["x"][ok], t["y"][ok], ref[ok], rules_predict(t, scheme)[ok], k))
            if area == "validation" and importance_sample is None:
                rng = np.random.default_rng(cfg.seed)
                idx = np.sort(rng.choice(np.flatnonzero(ok), 60_000, replace=False))
                importance_sample = (t["X"][idx][:, feature_columns(feature_set)].astype(np.float32), ref[idx])
            print(f"  {area} {tile}: done", flush=True)
        report.append(f"## Area: {area} ({note})\n")
        for name, blocks in cms.items():
            if not blocks:
                continue
            allb = np.concatenate(blocks)
            title = "Trained classifier (gradient boosting)" if name == "model" else "Hand-set rules (baseline)"
            report.append(format_report(title, allb.sum(axis=0), scheme.classes, block_bootstrap(allb, seed=cfg.seed)))
        if area == "validation":
            majority = np.concatenate(cms["model"]).sum(axis=0).sum(axis=1)
            report.append(f"Baseline \"everything = most frequent class\": {100 * majority.max() / majority.sum():.1f}%\n")
    if importance_sample is not None:
        Xs, ys = importance_sample
        imp = permutation_importance(bundle["model"], Xs, ys, n_repeats=3, random_state=cfg.seed, scoring="f1_macro")
        order = np.argsort(-imp.importances_mean)
        report += ["## Feature importance (drop in macro F1 when the feature is shuffled; 60k validation points from one tile)", "",
                   "| feature | F1 drop |", "|---|---|"]
        report += [f"| {bundle['features'][i]} | {imp.importances_mean[i]:.4f} |" for i in order[:15]]
        report.append("")
    text = "\n".join(report)
    suffix = f"_every{every}" if every > 1 else ""
    path = cfg.out_dir / f"report_{scheme.name}_{feature_set.replace('+', '_')}{suffix}.md"
    path.write_text(text)
    print(f"report: {path}")
    return text
