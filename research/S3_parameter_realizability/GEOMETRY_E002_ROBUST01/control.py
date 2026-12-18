"""Compute lower-risk local proposals without knowing test-world outcomes."""
from itertools import product, combinations
import numpy as np

from ..GEOMETRY_E002_POLICY01.actor import require
from ..GEOMETRY_E002_CONSTRAINED01.allocation import (
    auto, rules, calibration, choose, validate, D1, D2, N,
)
from .estimation import predictions

MODES = ("AUTO", "SAFE", "GLOBAL", "LOCAL", "SINGLE", "ROBUST")
GUARD = 1e-5
VERTICES = np.array([[0.]*4] + [[1., *q] for q in product((0., 1.), repeat=3)])


def occupancy(actions):
    return np.concatenate((actions[..., :1], actions[..., :1]*actions[..., 1:]), axis=-1)


def optimize(base, gain, fee, cap):
    """Maximize the lesser predicted improvement. Order vertices, then all interior crossings."""
    vertices = VERTICES[:2] if cap == 1 else VERTICES
    direction = vertices[None] - base[:, None]
    improvements = np.stack([(direction*gain[:, None]).sum(2), -(direction*fee[:, None]).sum(2)], axis=2)
    diff = improvements[:, :, 0]-improvements[:, :, 1]
    i, j = np.array(list(combinations(range(len(vertices)), 2))).T
    valid = diff[:, i]*diff[:, j] < 0
    t = np.divide(diff[:, i], diff[:, i]-diff[:, j], where=valid, out=np.zeros_like(diff[:, i]))
    cross = (1-t[:, :, None])*vertices[i] + t[:, :, None]*vertices[j]
    value = (1-t)*improvements[:, i, 0] + t*improvements[:, j, 0]
    scores = np.column_stack([improvements.min(2), np.where(valid, value, -np.inf)])
    best = scores.max(1)
    require(np.isfinite(best).all() and (best >= -1e-12).all(), "AUTO feasible")
    index = (scores >= best[:, None]-1e-12).argmax(1)
    options = np.concatenate([np.broadcast_to(vertices, direction.shape), cross], axis=1)
    chosen = options[np.arange(len(index)), index]
    return chosen, index, best


def propose(cells, original, predicted, mass):
    n = len(cells)
    require(predicted.shape == (3, n, 4) and mass.shape == (3, 3)
            and np.isfinite(predicted).all() and (mass >= 0.).all()
            and np.allclose(mass.sum(1), 1., rtol=0, atol=1e-12), "invalid gains")
    grid = np.array(cells)
    ref = occupancy(original)
    weights = np.column_stack([np.ones(3), mass])[:, None, :]
    g = predicted*weights
    f = grid[None, :, 1:2]*weights/1000
    chosen = np.zeros_like(ref)
    index, best = np.empty(n, int), np.empty(n)
    require(np.isin(grid[:, 2], (1, 2)).all(), "cap")
    for b in (1, 2):
        subset = grid[:, 2] == b
        if subset.any():
            chosen[subset], index[subset], best[subset] = optimize(
                ref[subset], g[0, subset], f[0, subset], b)
    difference = chosen-ref
    gain = (g*difference).sum(2).T
    saving = -(f*difference).sum(2).T
    require(np.max(np.abs(np.minimum(gain[:, 0], saving[:, 0])-best)) <= 2e-12, "optimal value")
    first = chosen[:, :1]
    query = np.column_stack([first, np.divide(chosen[:, 1:], first, where=first > 0,
                                              out=np.zeros_like(chosen[:, 1:]))])
    require(((0 <= query) & (query <= 1)).all() and not query[grid[:, 2] == 1, 1:].any(),
            "infeasible proposal")
    passed = np.minimum(gain, saving) >= GUARD
    info = np.column_stack([index, best, gain, saving, query, passed[:, 0], passed.all(1)])
    return np.where(passed.all(1)[:, None], query, original), np.where(
        passed[:, 0, None], query, original), info


def proposals(cells, policy, models):
    base = auto(cells, policy)
    (kernel, route), mass = predictions(models, cells, policy)
    local, _, kinfo = propose(cells, base, kernel, mass)
    robust, single, rinfo = propose(cells, base, route, mass)
    return base, (kernel[0], route[0]), mass[0], (local, single, robust), (kinfo, rinfo)


def local_calibration(cells, hist, base, policy):
    validate(cells, hist)
    diff = occupancy(policy)-occupancy(base)
    y = diff[:, :1, None]*D1 + diff[:, 1:, None]*D2
    means = (hist*y).sum((1, 2))/N
    variance = (hist*(y-means[:, None, None])**2).sum()/(N-1)
    delta, se = means.mean(), np.sqrt(variance/N)/len(cells)
    fee = ((diff[:, :1]+diff[:, 1:])*hist.sum(2)*np.array(cells)[:, 1:2]).sum()/(len(cells)*N*1000)
    require(np.isfinite([delta, se, fee]).all(), "calibration")
    return delta, se, fee


def select(cells, hist, plan):
    base, gains, mass, local, _ = plan
    choices, log = {}, []
    for mode, values in zip(MODES[1:3], gains, strict=True):
        options = rules(cells, values, mass, np.arange(130))
        d, se, fee = calibration(cells, hist, base, options)
        choices[mode] = choose(d, se, fee, 1.645)
        for j in range(130):
            log.append(dict(mode=mode, j=j, delta=d[j], se=se[j], fee_delta=fee[j],
                            passes=int(d[j] >= 1.645*se[j] and fee[j] < 0)))
    for mode, proposal in zip(MODES[3:], local, strict=True):
        d, se, fee = local_calibration(cells, hist, base, proposal)
        ok = d >= 1.645*se and fee < 0
        choices[mode] = 0 if ok else -1
        log.append(dict(mode=mode, j=0, delta=d, se=se, fee_delta=fee, passes=int(ok)))
    return choices, log


def deploy(cells, plan, choices):
    base, gains, mass, local, _ = plan
    actions = [base]
    for mode, values in zip(MODES[1:3], gains, strict=True):
        j = choices[mode]
        require(-1 <= j <= 129, "global policy code")
        actions.append(base if j < 0 else rules(cells, values, mass, [j])[0])
    for mode, proposal in zip(MODES[3:], local, strict=True):
        require(choices[mode] in (-1, 0), "local policy code")
        actions.append(base if choices[mode] == -1 else proposal)
    return np.stack(actions)
