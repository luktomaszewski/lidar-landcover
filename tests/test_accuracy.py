import numpy as np

from landcover.accuracy import block_bootstrap, blocks_confusion, confusion, metrics, stratified_estimate
from landcover.classes import IGNORE, SCHEMES, to_las_codes


def test_confusion_orientation_rows_are_reference():
    ref = np.array([0, 0, 0, 1])
    pred = np.array([0, 1, 1, 1])
    cm = confusion(ref, pred, 2)
    assert cm.tolist() == [[1, 2], [0, 1]]
    m = metrics(cm)
    assert np.isclose(m.recall[0], 1 / 3) and np.isclose(m.precision[0], 1.0)
    assert np.isclose(m.recall[1], 1.0) and np.isclose(m.precision[1], 1 / 3)
    assert np.isclose(m.oa, 0.5)


def test_overall_accuracy_of_a_known_matrix():
    """A real 7-class matrix (rows = reference) with a hand-checked overall accuracy of 78.63%."""
    cm = np.array([
        [245410, 10138, 11049, 2525, 3888, 2263, 12323],
        [276231, 930657, 75436, 6841, 2901, 9694, 24112],
        [351, 84403, 420839, 4182, 167, 10, 4184],
        [170, 153, 40668, 563771, 3166, 4, 7602],
        [125, 72, 11472, 2206, 38623, 0, 2100],
        [33, 6781, 2607, 1052, 42, 9441, 949],
        [4109, 6642, 16038, 3916, 462, 171, 150909],
    ])
    assert abs(metrics(cm).oa - 0.7863) < 1e-4


def test_block_bootstrap_brackets_point_estimate():
    rng = np.random.default_rng(0)
    n = 20_000
    x, y = rng.uniform(0, 1000, n), rng.uniform(0, 1000, n)
    ref = rng.integers(0, 3, n)
    pred = np.where(rng.random(n) < 0.8, ref, rng.integers(0, 3, n))
    blocks = blocks_confusion(x, y, ref, pred, 3)
    assert blocks.sum() == n
    ci = block_bootstrap(blocks, n_boot=200)
    oa = metrics(blocks.sum(axis=0)).oa
    assert ci["oa"][0] < oa < ci["oa"][1]


def test_stratified_estimator_matches_simulation():
    """Standard-error formulas checked against the spread of 2000 repeated draws."""
    rng = np.random.default_rng(1)
    weights = np.array([0.6, 0.3, 0.1])
    truth = np.array([[0.90, 0.08, 0.02],      # P(reference = j | stratum = i)
                      [0.15, 0.80, 0.05],
                      [0.05, 0.10, 0.85]])
    p = weights[:, None] * truth
    true_oa = np.trace(p)
    true_recall = np.diag(p) / p.sum(axis=0)
    oas, recalls, ses, rses = [], [], [], []
    for _ in range(2000):
        cm = np.array([rng.multinomial(80, truth[i]) for i in range(3)])
        est = stratified_estimate(cm, weights)
        oas.append(est.oa); recalls.append(est.recall); ses.append(est.oa_se); rses.append(est.recall_se)
    assert abs(np.mean(oas) - true_oa) < 0.003                       # unbiased
    assert np.allclose(np.mean(recalls, axis=0), true_recall, atol=0.01)
    assert abs(np.mean(ses) / np.std(oas) - 1) < 0.08                # standard error matches the spread
    assert np.allclose(np.mean(rses, axis=0) / np.std(recalls, axis=0), 1.0, atol=0.12)


def test_scheme_mapping_and_las_codes():
    scheme = SCHEMES["base"]
    vendor = np.array([2, 3, 4, 5, 6, 9, 7, 0], dtype=np.uint8)
    assert scheme.labels(vendor).tolist() == [0, 0, 1, 1, 2, 3, IGNORE, IGNORE]
    pred = np.array([0, 0, 1, 1, 1, 2, 3], dtype=np.uint8)
    hag = np.array([0.0, 0.2, 0.3, 1.0, 9.0, 5.0, 0.0], dtype=np.float32)
    ground = np.array([True, False, False, False, False, False, False])
    assert to_las_codes(pred, hag, ground, scheme).tolist() == [2, 3, 3, 4, 5, 6, 9]
