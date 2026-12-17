"""Synthetic policy training. Scheduled queries are interventions, never score terms."""
from itertools import product
import hashlib
import numpy as np

from ..GEOMETRY_E002_POLICY01.actor import (
    ascent, catalogue, forward, gradient, initialize, require,
)
from ..GEOMETRY_E002_POLICY01.train import center, fingerprint, sample


def grid(config, held_out=False):
    items = config["target" if held_out else "source"]
    prices = config["prices"] + (config["unseen_prices"] if held_out else [])
    return list(product(items, prices, config["budgets"]))


def stream(rep, k):
    return np.random.Generator(np.random.PCG64([20261217, 1000 + rep, k]))


def schedule(arm, step):
    require(arm in ("BASE", "EARLY", "SPREAD") and 1 <= step <= 512, "schedule")
    count = 1 if arm == "SPREAD" else 4 if arm == "EARLY" and step <= 128 else 0
    return np.tile(np.arange(12) < count, 60)


def world(draw):
    z = np.where(draw[..., 0] < .5, -1, 1)
    hint = np.where(draw[..., 1] < .5, 0, np.where(draw[..., 1] < .95, z, -z))
    return z, hint


def success(i, z, left, uniform):
    return (uniform < (700 + 27 * i * z * np.where(left, 1, -1)) / 1000).astype(int)


def episode(policy, roots, cells, draw, forced):
    """Numbering follows catalogue. Read each future hint only after an ASK."""
    i, price, cap = cells
    z, hint = world(draw)
    first = sample(policy, roots, draw[:, 2])
    first[forced] = 2
    voluntary = np.flatnonzero(~forced)
    states = [3 * roots[voluntary] + first[voluntary]]
    owners = [voluntary]
    terminal = first.copy()
    one = np.flatnonzero(first == 2)
    obs = roots[one] + 2 + hint[one]
    action = sample(policy, obs, draw[one, 3])
    terminal[one] = action
    states.append(3 * obs + action)
    owners.append(one)
    two = one[action == 2]
    require((cap[two] == 2).all(), "second query over budget")
    obs = roots[two] + 4 + 2 * (hint[two] + 1) + (z[two] > 0)
    action = sample(policy, obs, draw[two, 4])
    terminal[two] = action
    states.append(3 * obs + action)
    owners.append(two)
    require((terminal < 2).all(), "missing terminal action")
    won = success(i, z, terminal == 0, draw[:, 5])
    depth = (first == 2).astype(int)
    depth[two] += 1
    returns = won - price * depth / 1000
    counts = dict(n=len(i), wins=won.sum(), left=(terminal == 0).sum(),
                  forced=forced.sum(), voluntary=len(one) - forced.sum(),
                  second=len(two), second_after_forced=forced[two].sum(),
                  cost_units=price @ depth, forced_units=price @ forced,
                  net=returns.mean())
    return counts, returns, np.concatenate(states), np.concatenate(owners)


def fit(arm, rep, source):
    _, x, allowed, base = catalogue(source)
    roots = np.repeat(base, 12)
    cells = np.repeat(source, 12, axis=0).T
    theta = initialize(1000 + rep)
    moments = [(np.zeros_like(a), np.zeros_like(a)) for a in theta]
    rng = stream(rep, 1)
    digest = hashlib.sha256()
    identity = dict(arm=arm, rep=rep, initial=fingerprint(theta))
    log = []
    for step in range(1, 513):
        eps = .30 - .26 * (step - 1) / 511
        policy, cache = forward(theta, x, allowed, eps)
        draw = rng.random((60, 12, 6))
        digest.update(draw.astype("<f8", copy=False).tobytes())
        counts, returns, index, owners = episode(
            policy, roots, cells, draw.reshape(-1, 6), schedule(arm, step))
        weight = np.bincount(index, weights=center(returns)[owners],
                             minlength=3 * len(x)).reshape(-1, 3) / 720
        ascent(theta, gradient(theta, x, cache, policy, eps, weight), moments, step)
        require(all(np.isfinite(a).all() for a in theta), "actor numerics")
        log.append(dict(arm=arm, rep=rep, step=step, eps=eps, **counts))
        if step == 128:
            identity["quarter"] = fingerprint(theta)
    identity.update(draw=digest.hexdigest(), final=fingerprint(theta))
    return theta, log, identity


def frozen_policy(theta, cells):
    """Store P(ASK) and the route distribution conditional on stopping separately."""
    rows, x, allowed, _ = catalogue(cells)
    p, _ = forward(theta, x, allowed)
    stop, _ = forward(theta, x, np.zeros_like(allowed))
    require(np.isfinite(p).all() and np.isfinite(stop).all(), "policy finite")
    require(np.max(np.abs(p[:, 0] - (1 - p[:, 2]) * stop[:, 0])) < 1e-12, "route")
    require(not p[~allowed, 2].any(), "cap")
    return {row: (ask, left) for row, ask, left in zip(rows, p[:, 2], stop[:, 0], strict=True)}
