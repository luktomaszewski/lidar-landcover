"""Accuracy assessment.

Two modes:
1. Against the vendor classification (all points of the validation area). Cheap, but it is not
   ground truth - it measures agreement with the vendor. Confidence intervals come from a block
   bootstrap (whole 100 m squares are resampled) because neighbouring points are not independent.
2. Against a manually labelled stratified random sample (Olofsson et al. 2014). This is the
   proper accuracy measure.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def confusion(ref: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    """k x k matrix: ROWS = reference, COLUMNS = prediction."""
    return np.bincount(ref.astype(np.int64) * k + pred.astype(np.int64), minlength=k * k).reshape(k, k)


@dataclass
class Metrics:
    oa: float
    recall: np.ndarray     # producer's accuracy: share of a class's points that were found
    precision: np.ndarray  # user's accuracy: share of points labelled as a class that really are it
    f1: np.ndarray

    @property
    def macro_f1(self) -> float:
        return float(np.nanmean(self.f1))


def metrics(cm: np.ndarray) -> Metrics:
    cm = cm.astype(np.float64)
    diag = np.diag(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = diag / cm.sum(axis=1)
        precision = diag / cm.sum(axis=0)
        f1 = 2 * precision * recall / (precision + recall)
    return Metrics(float(diag.sum() / cm.sum()), recall, precision, np.nan_to_num(f1))


def block_bootstrap(block_cms: np.ndarray, n_boot: int = 500, seed: int = 0) -> dict[str, np.ndarray]:
    """block_cms: (n_blocks, k, k). Returns 95% intervals for OA and per-class F1."""
    rng = np.random.default_rng(seed)
    n = len(block_cms)
    oa, f1 = [], []
    for _ in range(n_boot):
        m = metrics(block_cms[rng.integers(0, n, n)].sum(axis=0))
        oa.append(m.oa)
        f1.append(m.f1)
    return {
        "oa": np.percentile(oa, [2.5, 97.5]),
        "f1": np.percentile(np.array(f1), [2.5, 97.5], axis=0),
    }


def blocks_confusion(x: np.ndarray, y: np.ndarray, ref: np.ndarray, pred: np.ndarray, k: int, size: float = 100.0) -> np.ndarray:
    bx = ((x - x.min()) / size).astype(np.int64)
    by = ((y - y.min()) / size).astype(np.int64)
    block = by * (int(bx.max()) + 1) + bx
    _, block = np.unique(block, return_inverse=True)
    n_blocks = int(block.max()) + 1
    flat = block * (k * k) + ref.astype(np.int64) * k + pred.astype(np.int64)
    return np.bincount(flat, minlength=n_blocks * k * k).reshape(n_blocks, k, k)


def format_report(title: str, cm: np.ndarray, classes: tuple[str, ...], ci: dict[str, np.ndarray] | None = None) -> str:
    m = metrics(cm)
    lines = [f"### {title}", ""]
    oa_ci = f" (95%: {100 * ci['oa'][0]:.1f}-{100 * ci['oa'][1]:.1f})" if ci else ""
    lines.append(f"Overall accuracy: **{100 * m.oa:.1f}%**{oa_ci}, macro F1: **{m.macro_f1:.3f}**, n = {int(cm.sum()):,}")
    lines += ["", "| class | share of reference | recall | precision | F1 | 95% F1 |", "|---|---|---|---|---|---|"]
    share = cm.sum(axis=1) / cm.sum()
    for i, name in enumerate(classes):
        f1_ci = f"{ci['f1'][0][i]:.2f}-{ci['f1'][1][i]:.2f}" if ci else ""
        lines.append(f"| {name} | {100 * share[i]:.1f}% | {100 * m.recall[i]:.1f}% | {100 * m.precision[i]:.1f}% | {m.f1[i]:.3f} | {f1_ci} |")
    lines += ["", "Confusion matrix (rows = reference, columns = prediction), % of all points:", "",
              "| | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
    pct = 100 * cm / cm.sum()
    for i, name in enumerate(classes):
        lines.append(f"| **{name}** | " + " | ".join(f"{v:.2f}" for v in pct[i]) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- stratified sample (Olofsson et al. 2014)

@dataclass
class StratifiedEstimate:
    oa: float
    oa_se: float
    precision: np.ndarray     # user's accuracy
    precision_se: np.ndarray
    recall: np.ndarray        # producer's accuracy
    recall_se: np.ndarray
    proportions: np.ndarray   # estimated proportion matrix p_ij (rows = prediction, columns = reference)


def stratified_estimate(sample_cm: np.ndarray, weights: np.ndarray) -> StratifiedEstimate:
    """sample_cm[i, j] = sample points from stratum i (PREDICTED class) whose reference class is j.
    weights[i] = share of stratum i in the whole point population (sums to 1).
    Formulas: Olofsson et al. 2014, Remote Sensing of Environment 148, eq. 1-7.
    """
    n = sample_cm.astype(np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ni = n.sum(axis=1)
    frac = np.divide(n, ni[:, None], out=np.zeros_like(n), where=ni[:, None] > 0)   # n_ij / n_i.
    p = w[:, None] * frac
    ua = np.diag(frac)
    denom = np.maximum(ni - 1, 1)
    oa = float(np.diag(p).sum())
    oa_se = float(np.sqrt(np.sum(w**2 * ua * (1 - ua) / denom)))
    ua_se = np.sqrt(ua * (1 - ua) / denom)
    col = p.sum(axis=0)                                                               # share of class j in the reference
    pa = np.divide(np.diag(p), col, out=np.zeros_like(col), where=col > 0)
    pa_se = np.zeros_like(pa)
    for j in range(len(w)):
        if col[j] <= 0:
            continue
        own = w[j] ** 2 * (1 - pa[j]) ** 2 * ua[j] * (1 - ua[j]) / denom[j]
        others = sum(
            w[i] ** 2 * frac[i, j] * (1 - frac[i, j]) / denom[i] for i in range(len(w)) if i != j
        )
        pa_se[j] = np.sqrt((own + pa[j] ** 2 * others) / col[j] ** 2)
    return StratifiedEstimate(oa, oa_se, ua, ua_se, pa, pa_se, p)


def stratified_ratio_estimate(strata: np.ndarray, weights: np.ndarray, pred: np.ndarray, ref: np.ndarray, k: int) -> StratifiedEstimate:
    """Accuracy of ANY classification from a stratified sample, even when the strata are not its classes
    (e.g. the sample was drawn with an earlier model). Ratio estimators after Stehman (2014).

    strata[u] = stratum of sample point u, weights[h] = population share of stratum h,
    pred[u], ref[u] = predicted and reference class of point u.
    """
    w = np.asarray(weights, dtype=np.float64)
    present = [h for h in range(len(w)) if np.any(strata == h)]

    def total_and_cov(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float, float, float]:
        """Estimated population means of y and x and the stratified (co)variances of those estimates."""
        ty = tx = vy = vx = cxy = 0.0
        for h in present:
            m = strata == h
            n = int(m.sum())
            yh, xh = y[m].astype(np.float64), x[m].astype(np.float64)
            ty += w[h] * yh.mean()
            tx += w[h] * xh.mean()
            if n > 1:
                vy += w[h] ** 2 * yh.var(ddof=1) / n
                vx += w[h] ** 2 * xh.var(ddof=1) / n
                cxy += w[h] ** 2 * np.cov(yh, xh, ddof=1)[0, 1] / n
        return ty, tx, vy, vx, cxy

    def ratio(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
        ty, tx, vy, vx, cxy = total_and_cov(y, x)
        if tx <= 0:
            return 0.0, 0.0
        r = ty / tx
        return r, float(np.sqrt(max(vy + r * r * vx - 2 * r * cxy, 0.0)) / tx)

    correct = pred == ref
    oa, _, oa_var, _, _ = total_and_cov(correct, np.ones(len(pred)))
    precision, precision_se, recall, recall_se = (np.zeros(k) for _ in range(4))
    for c in range(k):
        precision[c], precision_se[c] = ratio(correct & (pred == c), pred == c)
        recall[c], recall_se[c] = ratio(correct & (ref == c), ref == c)
    proportions = np.array([[total_and_cov((pred == i) & (ref == j), np.ones(len(pred)))[0] for j in range(k)] for i in range(k)])
    return StratifiedEstimate(float(oa), float(np.sqrt(oa_var)), precision, precision_se, recall, recall_se, proportions)
