"""Finite-support calculations for RQ02-T001, independent of the E001 solver."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tilt:
    kl: np.ndarray
    mean: np.ndarray
    tilted_variance: np.ndarray
    influence: np.ndarray
    influence_variance: np.ndarray
    ess_fraction: np.ndarray


def tilt(cost, mass, u):
    """Evaluate one cost support for multiple nonnegative finite tilts or mass rows."""
    cost = np.asarray(cost, dtype=float)
    mass = np.atleast_2d(np.asarray(mass, dtype=float))
    if (cost.ndim != 1 or not cost.size or mass.shape[1] != cost.size
            or not np.all(np.isfinite(cost)) or not np.all(np.diff(cost) > 0)
            or not np.all(np.isfinite(mass) & (mass >= 0))
            or not np.all(mass.sum(axis=1) > 0)):
        raise ValueError("Expected sorted finite support and nonempty nonnegative mass rows.")
    u = np.atleast_1d(np.asarray(u, dtype=float))
    if not np.all(np.isfinite(u) & (u >= 0)):
        raise ValueError("Expected finite nonnegative tilt.")
    p = mass / mass.sum(axis=1, keepdims=True)
    minimum = cost[(p > 0).argmax(axis=1)]
    x = np.maximum(0., cost - minimum[:, None])
    x = np.where(p > 0, x, 0.)
    kernel = np.exp(-u[:, None] * x)
    kernel = np.where(p > 0, kernel, 0.)
    z = (p * kernel).sum(axis=1)
    w = kernel / z[:, None]
    q = p * w
    centered_mean = (q * x).sum(axis=1)
    center = x - centered_mean[:, None]
    psi = 1. - w - u[:, None] * w * center
    return Tilt(
        np.maximum(0., -u * centered_mean - np.log(z)), minimum + centered_mean,
        (q * center ** 2).sum(axis=1), np.where(p > 0, psi, np.nan), (p * psi ** 2).sum(axis=1),
        1. / (p * w ** 2).sum(axis=1),
    )


def solve(cost, mass, delta):
    """Return finite interior roots, status, and empirical saturation budget per row."""
    cost = np.asarray(cost, dtype=float)
    mass = np.atleast_2d(np.asarray(mass, dtype=float))
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("This experiment uses positive, finite KL budgets.")
    if not cost.size:
        return np.full(len(mass), np.nan), np.full(len(mass), "no_success"), np.full(len(mass), np.nan)
    n = mass.sum(axis=1)
    positive = mass > 0
    first = positive.argmax(axis=1)
    support_count = positive.sum(axis=1)
    status = np.full(len(n), "interior", dtype="<U12")
    saturation = np.full(len(n), np.nan)
    nonempty = n > 0
    saturation[nonempty] = -np.log(mass[np.arange(len(n))[nonempty], first[nonempty]] / n[nonempty])
    status[n == 0] = "no_success"
    status[n == 1] = "one_success"
    status[(n > 1) & (support_count == 1)] = "constant"
    status[(support_count > 1) & (delta >= saturation)] = "saturated"
    active = status == "interior"
    root = np.full(len(n), np.nan)
    if not np.any(active):
        return root, status, saturation
    grouped = mass[active]
    p = grouped / grouped.sum(axis=1, keepdims=True)
    x = np.maximum(0., cost - cost[first[active], None])
    gap = np.min(np.where((p > 0) & (x > 0), x, np.inf), axis=1)
    lo = np.zeros(len(p))
    hi = 64. / gap
    for _ in range(48):
        mid = (lo + hi) / 2.
        q = p * np.exp(-mid[:, None] * x)
        z = q.sum(axis=1)
        kl = -mid * (q * x).sum(axis=1) / z - np.log(z)
        lo, hi = np.where(kl <= delta, mid, lo), np.where(kl > delta, mid, hi)
    root[active] = (lo + hi) / 2.
    return root, status, saturation


def finite_difference(cost, p, u, step=1e-6):
    """Second-order right derivative on the contamination path."""
    base = tilt(cost, p, u).kl[0]
    point_mass = np.eye(len(p))
    once = tilt(cost, (1. - step) * p + step * point_mass, u).kl
    twice = tilt(cost, (1. - 2. * step) * p + 2. * step * point_mass, u).kl
    return (4. * (once - base) - (twice - base)) / (2. * step)


def sample_counts(rng, p, repetitions, *, m=None, g=None, success=None):
    """Sample a joint rollout law, with the last category reserved for failure."""
    if m is not None:
        return rng.multinomial(m, p, size=repetitions)
    joint = np.r_[success * p, 1. - success]
    return rng.multinomial(g, joint, size=repetitions)[:, :-1]


def moments(x):
    x = np.asarray(x)
    if not len(x):
        return {"n": 0, "mean": None, "variance": None, "rmse_zero": None}
    return {
        "n": len(x), "mean": float(np.mean(x)),
        "variance": float(np.var(x, ddof=1)) if len(x) > 1 else None,
        "rmse_zero": float(np.sqrt(np.mean(x ** 2))),
    }
