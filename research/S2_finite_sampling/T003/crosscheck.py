"""Independent primal optimization over quantile-cell transport on a finite support grid."""

from fractions import Fraction

import numpy as np
from scipy.optimize import minimize

from .bands import Band, UNIVERSAL, dkw_band, dkw_width, empirical, rank_band
from .dual import solve


def objective(t, delta, z, y):
    return y + z * (np.log(z) + delta)


def primal_transport(band, t, delta):
    """A feasible primal search that uses a general constrained optimizer and interior grid nodes."""
    w, lo, hi = band.arrays()
    nodes = [np.unique(np.linspace(a, b, 5)) for a, b in zip(lo, hi, strict=True)]
    index = np.repeat(np.arange(len(nodes)), [len(x) for x in nodes])
    x = np.concatenate(nodes)
    same_cell = (np.arange(len(w))[:, None] == index[None, :]).astype(float)
    z = np.exp(-t * x)
    y = t * x * z
    start = w[index] / np.bincount(index)[index]

    def function(q):
        return objective(t, delta, z @ q, y @ q)

    def grad(q):
        return y + (1. + delta + np.log(z @ q)) * z

    answer = minimize(function, start, jac=grad, method="SLSQP",
                      bounds=[(0., w[i]) for i in index],
                      constraints=[{"type": "eq", "fun": lambda q: same_cell @ q - w,
                                    "jac": lambda q: same_cell}],
                      options={"ftol": 1e-13, "maxiter": 250})
    # Project tiny solver feasibility residuals back onto each simplex, then evaluate.
    q = np.maximum(0., answer.x)
    q = q * w[index] / (same_cell @ q)[index]
    feasible = max(float(np.max(np.abs(same_cell @ q - w))), -float(np.min(q)))
    return float(function(q)), bool(answer.success), feasible, str(answer.message)


def brute_cell_mixes(band, t, delta, increments=80):
    w, lo, hi = band.arrays()
    if len(w) != 2:
        raise ValueError("The exhaustive two-cell validation uses exactly two cells.")
    fractions = np.linspace(0., 1., increments + 1)
    a, b = np.meshgrid(fractions, fractions)
    mix = np.stack([a.ravel(), b.ravel()], axis=1)
    z_left, z_right = np.exp(-t * lo), np.exp(-t * hi)
    z = (z_left + mix * (z_right - z_left)) @ w
    y_left, y_right = t * lo * z_left, t * hi * z_right
    y = (y_left + mix * (y_right - y_left)) @ w
    return float(np.min(objective(t, delta, z, y))), len(mix)


def validation(settings):
    d = float(settings["delta"])
    r = Fraction(settings["alpha"])
    simple = Band(tuple(map(Fraction, ("0.55", "0.45"))), tuple(map(Fraction, ("0.05", "0.3"))),
                  tuple(map(Fraction, ("0.55", "0.9"))))
    x, counts = empirical([0, 29, 89, 100], [2, 4, 16, 6], [0, 100])
    p = dkw_band(x, counts, dkw_width(counts[-1], r)[1])
    rank = rank_band(x, counts, tuple(map(Fraction, settings["rank_knots"])), r)
    output = []
    for title, band in (("universal", UNIVERSAL), ("two_cells", simple), ("DKW", p), ("rank", rank)):
        for t in (0., .25, .9, 1.8, 4., 8.):
            measured, converged, feasible, message = primal_transport(band, t, d)
            closed = solve(t, d, band.arrays())
            row = {
                "band": title, "t": t, "cell_count": len(band.weight), "primal_transport": measured,
                "optimizer_converged": converged, "optimizer_message": message, "primal_feasibility": feasible,
                "dual": closed.lower, "cut_primal": closed.upper, "transport_minus_dual": measured - closed.lower,
            }
            if title == "two_cells":
                brute, grid_size = brute_cell_mixes(band, t, d)
                row.update(brute_min=brute, brute_mixes=grid_size, brute_minus_dual=brute - closed.lower)
            output.append(row)
    return output
