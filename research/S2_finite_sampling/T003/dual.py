"""Exact quantile-cell dual and outward-rounded safety and feasibility checks."""

from dataclasses import dataclass

import numpy as np

from .rounding import Interval


@dataclass(frozen=True)
class FloatSolution:
    k: float
    lower: float
    upper: float
    cut: int
    mix: float


def solve(t, delta, arrays):
    """Maximize the concave dual over affine pieces and minimize on feasible adjacent primal cuts."""
    if t == 0.:
        return FloatSolution(1. + delta, delta, delta, 0, 0.)
    w, a, b = arrays
    ta, tb = t * a, t * b
    za, zb = np.exp(-ta), np.exp(-tb)
    ya, yb = ta * za, tb * zb
    q = t * (b - a)
    crossing = np.divide(q, np.expm1(q), out=np.ones_like(q), where=q != 0.) - ta
    left, right = 1. + delta - t, 1. + delta
    breaks = np.r_[-np.inf, np.maximum.accumulate(crossing[::-1]), np.inf]
    cell_left, cell_right = np.maximum(left, breaks[:-1]), np.minimum(right, breaks[1:])
    z = np.r_[w @ za, w @ za + np.cumsum((w * (zb - za))[::-1])]
    y = np.r_[w @ ya, w @ ya + np.cumsum((w * (yb - ya))[::-1])]
    candidates = np.clip(1. + delta + np.log(z), cell_left, cell_right)
    candidates = np.clip(candidates, left, right)
    values = np.where(cell_left <= cell_right, y + candidates * z - np.exp(candidates - delta - 1.), -np.inf)
    k = float(candidates[np.argmax(values)])
    lower = float(w @ np.minimum(ya + k * za, yb + k * zb) - np.exp(k - delta - 1.))

    dz = np.diff(z)
    # On a segment, z'(mix) = dz and dy/dz = -crossing.
    target = np.exp(crossing[::-1] - delta - 1.)
    blend = np.divide(target - z[:-1], dz, out=np.zeros_like(dz), where=dz != 0.)
    blend = np.clip(blend, 0., 1.)
    m_z = z[:-1] + blend * dz
    m_y = y[:-1] + blend * np.diff(y)
    objective = m_y + m_z * (np.log(m_z) + delta)
    j = int(np.argmin(objective))
    return FloatSolution(k, lower, float(objective[j]), j, float(blend[j]))


def _cell(t, x):
    tx = t * Interval.point(x)
    z = (Interval.point(0) - tx).exp()
    return z, tx * z


def lower_certificate(t, delta, k, band):
    """Lower bound for J for every law in this band, using a fixed dual witness."""
    if t == 0.:
        return Interval.point(delta).lo
    t, delta, k = (Interval.point(v) for v in (t, delta, k))
    total = Interval.point(0)
    for weight, a, b in zip(band.weight, band.low, band.high, strict=True):
        lz, ly = _cell(t, a)
        if a == b:
            term = ly + k * lz
        else:
            hz, hy = _cell(t, b)
            term = (ly + k * lz).minimum(hy + k * hz)
        total = total + Interval.point(weight) * term
    return (total - (k - delta - Interval.point(1)).exp()).lo


def upper_certificate(t, delta, cut, mix, band):
    """Upper bound for J from a feasible mixture of two adjacent cut laws."""
    if t == 0.:
        return Interval.point(delta).hi
    if not 0. <= mix <= 1. or not 0 <= cut < len(band.weight):
        raise ValueError("Invalid cut mixture.")
    t, delta, mix = (Interval.point(v) for v in (t, delta, mix))
    switch = len(band.weight) - 1 - cut
    one = Interval.point(1)
    z, y = Interval.point(0), Interval.point(0)
    for i, (w, a, b) in enumerate(zip(band.weight, band.low, band.high, strict=True)):
        if i == switch and a != b:
            lz, ly = _cell(t, a)
            hz, hy = _cell(t, b)
            zz, yy = (one - mix) * lz + mix * hz, (one - mix) * ly + mix * hy
        else:
            zz, yy = _cell(t, b if i > switch else a)
        weight = Interval.point(w)
        z, y = z + weight * zz, y + weight * yy
    return (y + z * (z.ln() + delta)).hi
