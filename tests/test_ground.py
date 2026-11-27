import numpy as np

from landcover.config import GroundParams
from landcover.ground import classify_ground

PARAMS = GroundParams(cell=1.0, max_window=18.0, slope=0.15, threshold=0.25, scalar=1.25)


def scene(seed: int = 0):
    """Sloping 100x100 m terrain, a 12x12 m building 6 m tall, a tree, one noise point below ground."""
    rng = np.random.default_rng(seed)
    n = 60_000
    x, y = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    terrain = 100 + 0.03 * x + 0.01 * y
    z = terrain + rng.normal(0, 0.03, n)
    kind = np.zeros(n, dtype=int)                              # 0 ground
    roof = (x > 40) & (x < 52) & (y > 40) & (y < 52)
    z[roof] += 6.0
    kind[roof] = 1
    tree = ((x - 75) ** 2 + (y - 25) ** 2 < 16) & (rng.random(n) < 0.7)   # 30% of pulses reach the ground
    z[tree] += rng.uniform(2, 12, tree.sum())
    kind[tree] = 2
    z[0] -= 5.0
    kind[0] = 3
    return x, y, z, kind, terrain


def test_ground_filter_separates_ground_from_objects():
    x, y, z, kind, _terrain = scene()
    is_ground, low_noise, _hag, _ = classify_ground(x, y, z, np.ones(len(x), dtype=bool), PARAMS)
    assert is_ground[kind == 0].mean() > 0.98          # ground recognised
    assert is_ground[kind == 1].mean() < 0.01          # roof is not ground
    assert is_ground[kind == 2].mean() < 0.02          # canopy is not ground
    assert low_noise[0] and not is_ground[0]           # the below-ground point is noise


def test_height_above_ground_is_accurate():
    x, y, z, kind, _terrain = scene(1)
    _, _, hag, _ = classify_ground(x, y, z, np.ones(len(x), dtype=bool), PARAMS)
    interior = (x > 42) & (x < 50) & (y > 42) & (y < 50)       # roof interior: terrain underneath is interpolated
    assert abs(float(np.median(hag[interior])) - 6.0) < 0.15
    assert abs(float(np.median(hag[kind == 0]))) < 0.05
