"""Build exact quantile cells from a DKW band or exact binomial rank brackets."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb
from itertools import accumulate

import numpy as np

from .rounding import Interval


ZERO, ONE = Fraction(0), Fraction(1)


@dataclass(frozen=True)
class Band:
    weight: tuple
    low: tuple
    high: tuple

    def __post_init__(self):
        if (not (len(self.weight) == len(self.low) == len(self.high))
                or sum(self.weight) != ONE or min(self.weight) <= 0
                or any(not ZERO <= l <= h <= ONE for l, h in zip(self.low, self.high, strict=True))
                or tuple(sorted(self.low)) != self.low or tuple(sorted(self.high)) != self.high):
            raise ValueError("Invalid monotone quantile band.")

    def arrays(self):
        return tuple(np.asarray(values, dtype=float) for values in (self.weight, self.low, self.high))


UNIVERSAL = Band((ONE,), (ZERO,), (ONE,))


def empirical(cost, counts, bounds):
    a, b = map(int, bounds)
    if b < a:
        raise ValueError("Inverted known support.")
    occupied = [(int(x), int(n)) for x, n in zip(cost, counts, strict=True) if n > 0]
    if any(not a <= x <= b for x, n in occupied):
        raise ValueError("Empirical cost is outside known support.")
    if b == a or not occupied:
        return (), ()
    x, n = zip(*occupied, strict=True)
    return tuple(Fraction(i - a, b - a) for i in x), tuple(accumulate(n))


@lru_cache(maxsize=None)
def dkw_width(count, alpha):
    if count <= 0 or not ZERO < alpha < ONE:
        raise ValueError("Expected positive count and alpha in (0, 1).")
    eps = ((Interval.point(2) / Interval.point(alpha)).ln() / Interval.point(2 * count)).sqrt()
    return min(ONE, Fraction(eps.lo)), min(ONE, Fraction(eps.hi))


def _quantile(v, x, cumulative):
    if v <= 0:
        return ZERO
    if v > 1:
        return ONE
    return x[bisect_left(cumulative, v)]


def dkw_band(x, counts, epsilon):
    if not counts or epsilon >= ONE:
        return UNIVERSAL
    cumulative = tuple(Fraction(s, counts[-1]) for s in counts)
    knots = sorted({ZERO, ONE, epsilon, ONE - epsilon}
                   | {q + epsilon for q in cumulative if q + epsilon < ONE}
                   | {q - epsilon for q in cumulative if q - epsilon > ZERO})
    mass, lo, hi = [], [], []
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        v = (a + b) / 2
        mass.append(b - a)
        lo.append(_quantile(v - epsilon, x, cumulative))
        hi.append(_quantile(v + epsilon, x, cumulative))
    return Band(tuple(mass), tuple(lo), tuple(hi))


@lru_cache(maxsize=None)
def rank_limits(m, knots, alpha):
    limit = alpha / (2 * len(knots))
    bounds = []
    for v in knots:
        a, b = v.numerator, v.denominator
        denominator = b ** m
        cdf = tuple(accumulate(comb(m, k) * a ** k * (b - a) ** (m - k) for k in range(m + 1)))
        lower_tail_floor = (limit * denominator).numerator // (limit * denominator).denominator
        lower_rank = bisect_right(cdf, lower_tail_floor)
        upper_rank = bisect_left(cdf, denominator - lower_tail_floor) + 1
        bounds.append((lower_rank, upper_rank))
    return tuple(bounds)


def rank_band(x, counts, knots, alpha):
    if not counts:
        return UNIVERSAL
    ranks = rank_limits(counts[-1], knots, alpha)
    n = counts[-1]

    def order(rank):
        if rank == 0:
            return ZERO
        if rank == n + 1:
            return ONE
        return x[bisect_left(counts, rank)]

    floor = tuple([ZERO] + [order(lo) for lo, _ in ranks])
    ceiling = tuple([order(hi) for _, hi in ranks] + [ONE])
    boundaries = (ZERO, *knots, ONE)
    weights = tuple(b - a for a, b in zip(boundaries[:-1], boundaries[1:], strict=True))
    return Band(weights, floor, ceiling)
