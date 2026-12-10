from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import binom

from research.S2_finite_sampling.T003.bands import (
    Band, UNIVERSAL, dkw_band, dkw_width, empirical, rank_band, rank_limits,
)
from research.S2_finite_sampling.T003.crosscheck import brute_cell_mixes, primal_transport
from research.S2_finite_sampling.T003.dual import lower_certificate, solve, upper_certificate
from research.S2_finite_sampling.T003.policy import choose, optimize
from research.S2_finite_sampling.T002.methods import sharp_support_bound


def example():
    return Band(tuple(map(Fraction, [".4", ".6"])), tuple(map(Fraction, ["0", ".3"])),
                tuple(map(Fraction, [".5", "1"])))


@pytest.mark.parametrize("t", [0., .12, .9, 1.6, 6., 8.])
def test_primal_dual_and_direct_minimize(t):
    b = example()
    answer = solve(t, .1, b.arrays())
    lower = lower_certificate(t, Fraction(1, 10), answer.k, b)
    upper = upper_certificate(t, Fraction(1, 10), answer.cut, answer.mix, b)
    assert lower <= upper
    assert float(upper - lower) < 2e-11
    primal, _, residual, _ = primal_transport(b, t, .1)
    assert residual < 1e-12
    assert primal == pytest.approx(answer.lower, abs=2e-8)
    brute, n = brute_cell_mixes(b, t, .1)
    assert n > 6000 and brute >= answer.lower - 1e-12


def test_universal_band_matches_sharp_support_root_and_directed_t_bracket():
    band = UNIVERSAL
    grid, cert, hi, domain_only = optimize(band, band, Fraction("0.1"), 8, 80, 20, 0.)
    assert not domain_only
    assert grid.t <= cert.t < hi
    assert float(cert.J_lower) >= 0.
    assert float(cert.J_upper) >= float(cert.J_lower)
    assert sharp_support_bound(cert.t) <= .1 < sharp_support_bound(hi)
    assert hi - cert.t < 9e-6


def test_dkw_repeated_costs_boundary_and_endpoints():
    x, sums = empirical([0, 20, 20, 100], [1, 2, 3, 1], [0, 100])
    assert sum(dkw_band(x, sums, Fraction(1, 5)).weight) == 1
    assert dkw_band(x, sums, Fraction(1)) == UNIVERSAL
    elo, ehi = dkw_width(16, Fraction(1, 20))
    assert 0 < elo <= ehi < 1
    b = dkw_band(x, sums, ehi)
    assert b.low[0] == 0 and b.high[-1] == 1
    x, sums = empirical([30], [8], [0, 100])
    b = dkw_band(x, sums, Fraction(1, 4))
    assert b.low == (0, Fraction(3, 10), Fraction(3, 10))
    assert b.high == (Fraction(3, 10), Fraction(3, 10), 1)


def test_rank_union_budgets_and_zero_fallback():
    knots = tuple(map(Fraction, [".025", ".1", ".5", ".9", ".975"]))
    alpha = Fraction(".05")
    for m in (1, 8, 32, 128):
        ranks = rank_limits(m, knots, alpha)
        for p, (l, h) in zip(knots, ranks, strict=True):
            assert binom.cdf(l - 1, m, float(p)) <= float(alpha / 10) + 1e-14
            assert binom.sf(h - 1, m, float(p)) <= float(alpha / 10) + 1e-14
    assert rank_band((), (), knots, alpha) == UNIVERSAL
    settings = dict(t_cap=8, grid_intervals=80, refinements=20, alpha=".05", delta=".1",
                    rank_knots=list(map(str, knots)))
    assert choose([19, 74], [0, 0], [0, 96], settings, 0., 0.)["dkw"]["t"] == 0.


def test_switch_thresholds_are_nonincreasing_with_quantile_cell():
    w, low, high = example().arrays()
    t = 2.
    q = t * (high - low)
    threshold = q / np.expm1(q) - t * low
    assert np.all(np.diff(threshold) <= 0.)
    for k in (-2., threshold[1], 0., threshold[0], 2.):
        a = np.exp(-t * low) * (t * low + k)
        b = np.exp(-t * high) * (t * high + k)
        picked = np.where(b < a - 1e-14, high, low)
        assert np.all(np.diff(picked) >= 0.)
