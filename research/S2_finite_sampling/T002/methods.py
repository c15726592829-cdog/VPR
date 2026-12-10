"""Normalized exponential tilts, analytic KL certificates and exploratory rules."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from ..finite_tilt import tilt


GUARANTEES = {
    "empirical_root": "NOT_ESTABLISHED", "half_budget": "EMPIRICAL_ONLY",
    "popoviciu": "DETERMINISTIC", "sharp_support": "DETERMINISTIC",
    "influence_wald": "ASYMPTOTIC", "bootstrap": "EMPIRICAL_ONLY",
    "dkw_moments": "FINITE_SAMPLE_PROVEN", "dkw_clipped_joint": "FINITE_SAMPLE_PROVEN",
    "oracle": "DETERMINISTIC_GIVEN_KNOWN_LAW",
}


def normalize(cost, mass, bounds):
    """Include known endpoints, with zero empirical mass when unobserved."""
    a, b = bounds
    cost = np.asarray(cost)
    mass = np.atleast_2d(mass)
    if not a <= b or not np.all((cost >= a) & (cost <= b)):
        raise ValueError("Cost lies outside the known support.")
    grid = np.unique(np.r_[a, cost, b])
    values = np.zeros((len(mass), len(grid)), dtype=mass.dtype)
    values[:, np.searchsorted(grid, cost)] = mass
    return (grid - a) / (b - a) if b > a else np.zeros(1), values


def sharp_coefficient(t):
    t = np.asarray(t, dtype=float)
    return np.divide(t, np.expm1(t), out=np.ones_like(t), where=t != 0.)


def sharp_support_bound(t):
    """Exact supremum over laws on [0, 1]; t >= 0."""
    a = sharp_coefficient(t)
    return a - 1. - np.log(a)


def sharp_safe(delta, cap):
    if delta == 0.:
        return 0.
    if sharp_support_bound(cap) <= delta:
        return cap
    # The tiny inward shift controls numerical root rounding at the boundary.
    return max(0., brentq(lambda t: sharp_support_bound(t) - delta, 0., cap, xtol=1e-14) - 1e-12)


def capped_root(x, counts, delta, cap, *, min_count=2):
    counts = np.atleast_2d(counts)
    out = np.zeros(len(counts))
    active = (counts.sum(axis=1) >= min_count) & ((counts > 0).sum(axis=1) > 1)
    if delta == 0. or not np.any(active):
        return out
    rows = counts[active]
    p = rows / rows.sum(axis=1, keepdims=True)
    offset = x[(rows > 0).argmax(axis=1)]
    grid = np.where(rows > 0, x - offset[:, None], 0.)
    lo, hi = np.zeros(len(p)), np.full(len(p), cap)
    for _ in range(43):
        middle = (lo + hi) / 2.
        q = p * np.exp(-middle[:, None] * grid)
        z = q.sum(axis=1)
        kl = -middle * (q * grid).sum(axis=1) / z - np.log(z)
        lo, hi = np.where(kl <= delta, middle, lo), np.where(kl > delta, middle, hi)
    out[active] = lo
    return out


def kl_grid(p, x, ts):
    tx = ts[:, None] * x
    weights = np.exp(-tx)
    z = p @ weights.T
    mean_x = (p @ (weights * x).T) / z
    kl = np.maximum(0., -ts * mean_x - np.log(z))
    w2 = weights ** 2
    coef = 1. - ts * mean_x
    influence_var = (coef ** 2 * (p @ w2.T) + 2. * coef * ts * (p @ (w2 * x).T)
                     + ts ** 2 * (p @ (w2 * x ** 2).T)) / z ** 2 - 1.
    return kl, np.maximum(0., influence_var)


def _max_ratio_log(z_low, z_high, c, offset):
    z = np.clip(c, z_low, z_high)
    return offset - c / z - np.log(z)


def dkw_upper_bounds(x, p, ts, epsilon):
    """Uniformly valid TV and clipped-CDF analytic envelopes over the DKW band."""
    tx = ts[:, None] * x
    weights = np.exp(-tx)
    y = tx * weights
    bounds = np.exp(-ts)
    zhat, yhat = p @ weights.T, p @ y.T
    a = sharp_coefficient(ts)
    ymax_arg = np.minimum(1., ts)
    ymax = ymax_arg * np.exp(-ymax_arg)
    e = np.minimum(1., np.ravel(epsilon))[:, None]
    lo = np.maximum(bounds, zhat - e * (1. - bounds))
    hi = np.minimum(1., zhat + e * (1. - bounds))
    ymin = np.maximum(0., yhat - e * (2. * ymax - ts * bounds))
    box = np.maximum(0., _max_ratio_log(lo, hi, ymin, 0.))

    # Bound expectations under the two stochastically extremal CDF envelopes.
    cdf = np.cumsum(p, axis=1)
    low_cost_cdf = np.minimum(1., cdf + e)
    high_cost_cdf = np.maximum(0., cdf - e)
    low_cost_cdf[:, -1] = high_cost_cdf[:, -1] = 1.
    qlow = np.diff(low_cost_cdf, axis=1, prepend=0.)
    qhigh = np.diff(high_cost_cdf, axis=1, prepend=0.)
    zlo, zhi = qhigh @ weights.T, qlow @ weights.T

    y_inc_arg = np.minimum(tx, ymax_arg[:, None])
    y_dec_arg = np.maximum(tx, ymax_arg[:, None])
    y_lower = qlow @ (y_inc_arg * np.exp(-y_inc_arg)).T
    y_lower += qhigh @ (y_dec_arg * np.exp(-y_dec_arg)).T - ymax

    def gap(v):
        return v * np.exp(-v) + a[:, None] * np.expm1(-v)

    g_peak = np.minimum(ts, 1. - a)[:, None]
    gap_lower = qlow @ gap(np.minimum(tx, g_peak)).T
    gap_lower += qhigh @ gap(np.maximum(tx, g_peak)).T - gap(g_peak).ravel()
    clipped = _max_ratio_log(zlo, zhi, np.maximum(0., y_lower), 0.)
    joint = _max_ratio_log(zlo, zhi, a + np.maximum(0., gap_lower), a)
    return box, np.maximum(0., np.minimum.reduce([box, clipped, joint]))


def choose(x, counts, delta, alpha, settings, rng):
    """One independently selected normalized t per row and rule."""
    m = counts.sum(axis=1)
    positive = m > 0
    varied = (counts > 0).sum(axis=1) > 1
    cap = settings["t_cap"]
    methods = [name for name in GUARANTEES if name != "oracle"]
    if delta == 0. or len(x) < 2:
        return {name: np.zeros(len(m)) for name in methods}
    out = {
        "empirical_root": capped_root(x, counts, delta, cap),
        "half_budget": capped_root(x, counts, settings["conservative_fraction"] * delta, cap),
        "popoviciu": np.where(positive, min(cap, np.sqrt(8. * delta)), 0.),
        "sharp_support": np.where(positive, sharp_safe(delta, cap), 0.),
    }
    smoothed_empty = counts.copy()
    smoothed_empty[~positive, 0] = 1
    p = smoothed_empty / smoothed_empty.sum(axis=1, keepdims=True)
    ts = np.linspace(0., cap, settings["t_grid_intervals"] + 1)
    empirical, v = kl_grid(p, x, ts)
    eps = np.sqrt(np.log(2. / alpha) / (2. * np.maximum(1, m)))
    moments_bound, joint_bound = dkw_upper_bounds(x, p, ts, eps)

    def passes_grid(bound, numerical_margin=0.):
        return np.max(np.where(bound + numerical_margin <= delta, ts, 0.), axis=1)

    out["dkw_moments"] = np.where(positive, np.maximum(out["sharp_support"], passes_grid(moments_bound, 1e-12)), 0.)
    out["dkw_clipped_joint"] = np.where(positive, np.maximum(out["sharp_support"], passes_grid(joint_bound, 1e-12)), 0.)
    out["influence_wald"] = np.where(varied,
        passes_grid(empirical + norm.ppf(1. - alpha) * np.sqrt(v / np.maximum(1, m)[:, None])), 0.)

    reps = settings["bootstrap_repetitions"]
    boot = np.zeros(len(m))
    if np.any(varied):
        n_varied = int(varied.sum())
        draws = rng.multinomial(m[varied, None], p[varied, None, :], size=(n_varied, reps))
        fitted = capped_root(x, draws.reshape(-1, len(x)), delta, cap).reshape(n_varied, reps)
        boot[varied] = np.quantile(fitted, alpha, axis=1, method="inverted_cdf")
    out["bootstrap"] = boot
    return out


def evaluate(x, counts, t, width):
    """Evaluate a chosen rule under a supplied probability law."""
    law = tilt(x, counts, t)
    p = np.atleast_2d(counts) / np.atleast_2d(counts).sum(axis=1, keepdims=True)
    return law.kl, np.maximum(0., (p @ x - law.mean) * width), law.ess_fraction
