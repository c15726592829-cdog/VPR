"""Select grid and continuous tilts with always-valid lower witnesses."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from math import floor

from .bands import UNIVERSAL, dkw_band, dkw_width, empirical, rank_band
from .dual import lower_certificate, solve, upper_certificate


@dataclass(frozen=True)
class Decision:
    t: float
    k: float
    J_lower: str
    J_upper: str
    gap: float

    def record(self):
        return asdict(self)


def certificate(t, delta, outer, inner, outside, inside):
    fo = solve(t, float(delta), outside)
    fi = solve(t, float(delta), inside)
    lo = lower_certificate(t, delta, fo.k, outer)
    hi = upper_certificate(t, delta, fi.cut, fi.mix, inner)
    if lo > hi:
        raise ArithmeticError("Reversed certified primal-dual interval.")
    return Decision(t, fo.k, str(lo), str(hi), float(hi - lo)), lo


def sharp_numeric(t, delta):
    return certificate(t, delta, UNIVERSAL, UNIVERSAL, UNIVERSAL.arrays(), UNIVERSAL.arrays())


def optimize(outer, inner, delta, cap, steps, refinements, inherited):
    outside, inside = outer.arrays(), inner.arrays()
    d = float(delta)
    lo, hi = 0., cap
    cap_is_feasible = solve(cap, d, outside).lower >= 0.
    if cap_is_feasible:
        lo = cap
    else:
        for _ in range(refinements):
            mid = (lo + hi) / 2.
            if solve(mid, d, outside).lower >= 0.:
                lo = mid
            else:
                hi = mid
    test = min(steps, floor((hi + 1e-12) * steps / cap))

    def accept(candidates):
        for t in sorted(set(candidates), reverse=True):
            result, lower = certificate(t, delta, outer, inner, outside, inside)
            if lower >= 0:
                return result
        raise ArithmeticError("The exact zero witness must be feasible.")

    grid = accept([test * cap / steps, max(0., (test - 1) * cap / steps), inherited, 0.])
    if grid.t == cap:
        return grid, grid, cap, True
    adjusted = max(0., lo - cap * 2. ** (-refinements - 4))
    continuous = accept([lo, adjusted, grid.t, 0.])
    upper = min(cap, max(hi, continuous.t))
    # A feasible law violating the budget certifies an upper endpoint on the optimum.
    # The legal domain cap is an unconditional upper endpoint.
    if upper < cap:
        f = solve(upper, d, inside)
        if upper_certificate(upper, delta, f.cut, f.mix, inner) >= 0:
            upper = min(cap, upper + cap * 2. ** (-refinements - 3))
            if upper < cap:
                f = solve(upper, d, inside)
                if upper_certificate(upper, delta, f.cut, f.mix, inner) >= 0:
                    upper = cap
    return grid, continuous, upper, upper == cap


def choose(cost, counts, bounds, settings, inherited, sharp):
    delta = Fraction(settings["delta"])
    alpha = Fraction(settings["alpha"])
    x, sums = empirical(cost, counts, bounds)
    if not sums or delta == 0:
        zero, _ = sharp_numeric(0., delta)
        return {"M": int(sum(counts)), "dkw_grid": zero.record(), "dkw": zero.record(), "rank": zero.record(),
                "dkw_t_bracket_upper": None, "rank_t_bracket_upper": None, "dkw_upper_domain_only": True,
                "rank_upper_domain_only": True, "zero_fallback": True}
    m = sums[-1]
    width_low, width_high = dkw_width(m, alpha)
    outer, inner = dkw_band(x, sums, width_high), dkw_band(x, sums, width_low)
    rank = rank_band(x, sums, tuple(map(Fraction, settings["rank_knots"])), alpha)
    search = settings["t_cap"], settings["grid_intervals"], settings["refinements"]
    grid, continuous, upper, domain_only = optimize(outer, inner, delta, *search, max(inherited, sharp))
    _, alternative, alt_upper, alt_domain_only = optimize(rank, rank, delta, *search, sharp)
    return {
        "M": m, "dkw_grid": grid.record(), "dkw": continuous.record(), "rank": alternative.record(),
        "dkw_t_bracket_upper": upper, "rank_t_bracket_upper": alt_upper,
        "dkw_upper_domain_only": domain_only, "rank_upper_domain_only": alt_domain_only,
        "zero_fallback": False,
    }
