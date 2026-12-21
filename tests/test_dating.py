# tests of the range table and of the dating step (no model weights needed)
from importlib import resources

import numpy as np
import pytest

from fusuid import dating
from fusuid.stages import CODES, N_STAGES


def table(name):
    with resources.as_file(resources.files("fusuid").joinpath("data", name)) as p:
        return dating.read_ranges(p)


@pytest.mark.parametrize("name,n", [("ranges_main.csv", 35), ("ranges_extended.csv", 72)])
def test_range_tables(name, n):
    # right number of genera; first and last stage in order; 16 non-negative occurrence counts
    R = table(name)
    assert len(R) == n
    for g, (a, b, occ) in R.items():
        assert 0 <= a <= b < N_STAGES and occ.shape == (N_STAGES,) and (occ >= 0).all(), g


def test_main_genera_in_extended_table():
    # the 35 genera of the main mode are in the extended table with identical ranges and occurrences
    main, ext = table("ranges_main.csv"), table("ranges_extended.csv")
    assert set(main) <= set(ext)
    for g in main:
        assert main[g][:2] == ext[g][:2] and np.array_equal(main[g][2], ext[g][2])


def test_weights_zero_outside_range_and_normalised():
    # stage weights: every row sums to 1, zero outside the range, positive inside
    R = table("ranges_main.csv")
    G = sorted(R)
    W = dating.stage_weights(G, R, 16)
    assert np.allclose(W.sum(1), 1)
    for i, g in enumerate(G):
        a, b, _ = R[g]
        assert (W[i, :a] == 0).all() and (W[i, b + 1:] == 0).all() and (W[i, a:b + 1] > 0).all()


def test_sharpen_keeps_order_and_zeros():
    # temperature scaling keeps the order, keeps zeros and changes nothing at T = 1
    p = np.array([0.5, 0.3, 0.2, 0.0])
    for T in (0.5, 0.7, 1.0, 2.0):
        q = dating.sharpen(p, T)
        assert np.isclose(q.sum(), 1) and q[3] == 0 and (np.argsort(-q) == np.argsort(-p)).all()
    assert np.allclose(dating.sharpen(p, 1.0), p)


def test_interval_and_median():
    # the 80% interval is the shortest run of stages; the median stage is where the cumulative probability passes one half
    s = np.zeros(16)
    s[5], s[6], s[7] = 0.1, 0.6, 0.3
    assert dating.interval(s) == (6, 7)                  # 0.9 in two stages; no single stage reaches 0.8
    assert dating.median_stage(s) == 6
    s = np.full(16, 1 / 16)
    a, b = dating.interval(s)
    assert b - a + 1 == 13                               # 13 / 16 = 0.8125 >= 0.8


def test_pool_single_image_and_agreement():
    # bed dating: one image gives its mixture with the uniform distribution; three agreeing images concentrate on one stage
    rng = np.random.default_rng(0)
    s = rng.dirichlet(np.ones(16))
    eta = 0.05
    assert np.allclose(dating.pool(s[None], 0.5, eta), (1 - eta) * s + eta / 16)
    t = np.zeros(16)
    t[6] = 1
    joint = dating.pool(np.stack([t, t, t]), 0.5, eta)
    assert joint.argmax() == 6 and joint[6] > 0.99


def test_stage_codes():
    # 16 stages, Tournaisian to Changhsingian
    assert CODES[0] == "Tou" and CODES[-1] == "Cha" and len(CODES) == 16
