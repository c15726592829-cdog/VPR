"""Paired interventions, learned value differences and calibration. No test oracle."""
from dataclasses import dataclass
import hashlib
import numpy as np

from ..GEOMETRY_E002_POLICY01.actor import require
from ..GEOMETRY_E002_EXPLORATION01.learner import world, success
from ..GEOMETRY_E002_EXPLORATION01.value import kernel

H = (-1, 0, 1)
BITS = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(float)
D1, D2 = np.diff(BITS, axis=1).T
N = 1024


def draw_counts(cells, policy, r, stream):
    """Paired depths share a world, a route uniform and an outcome uniform."""
    require(stream in (4, 5) and len(cells) == 60, "training partition")
    draw = np.random.Generator(np.random.PCG64([20261217, 2000+r, stream])).random((60, N, 4))
    z, h = world(draw)
    hist = np.zeros((60, 3, 8), dtype=np.int64)
    for j, x in enumerate(cells):
        def bit(left):
            return success(x[0], z[j], draw[j, :, 2] < left, draw[j, :, 3])
        y0 = bit(policy[x + (0, 0, 0)][1])
        route1 = np.array([policy[x + (1, u, 0)][1] for u in H])
        code = y0 + 2 * bit(route1[1+h[j]])
        if x[2] == 2:
            route2 = np.array([[policy[x+(2, u, v)][1] for v in (-1, 1)] for u in H])
            code += 4 * bit(route2[1+h[j], (z[j] > 0).astype(int)])
        hist[j] = np.bincount(8*(h[j]+1) + code, minlength=24).reshape(3, 8)
    validate(cells, hist)
    return hist, hashlib.sha256(draw.astype("<f8", copy=False).tobytes()).hexdigest()


def validate(cells, hist):
    require(hist.shape == (len(cells), 3, 8) and hist.dtype.kind in "iu" and
            (hist >= 0).all() and (hist.sum(axis=(1, 2)) == N).all(), "counts")
    require(not hist[np.array(cells)[:, 2] == 1, :, 4:].any(), "impossible second outcome")
    require((hist.sum(2) > 0).all(), "empty hint group")


def auto(cells, policy):
    return np.array([[policy[x+(0, 0, 0)][0]] + [policy[x+(1, h, 0)][0] for h in H]
                     for x in cells])


@dataclass(frozen=True)
class Values:
    nodes: tuple
    coef: np.ndarray
    mass: np.ndarray

    def predict(self, cells):
        x = np.asarray(cells)
        pred = kernel(x[:, :2], self.nodes) @ self.coef
        cap = x[:, 2].astype(int)
        require(set(cap) <= {1, 2} and np.isfinite(pred).all(), "value support")
        return np.column_stack([pred[np.arange(len(x)), cap-1], pred[:, 2:] * (cap[:, None] == 2)])


def learn(cells, hist):
    validate(cells, hist)
    nodes = tuple(c[:2] for c in cells[::2])
    require(len(set(nodes)) == 30 and cells == [(*p, b) for p in nodes for b in (1, 2)], "source order")
    a = (hist.sum(1) @ D1 / N).reshape(-1, 2)
    second = hist[1::2]
    b = second @ D2 / second.sum(2)
    weights = np.linalg.solve(kernel(nodes, nodes) + .08 * np.eye(30), np.column_stack([a, b]))
    mass = hist.sum(axis=(0, 2)) / hist.sum()
    require(np.isfinite(weights).all(), "fit")
    weights.flags.writeable = mass.flags.writeable = False
    return Values(nodes, weights, mass)


def rules(cells, gains, mass, indices):
    """Batch of candidate policies. Columns are first, then second given h=-1,0,+1."""
    j = np.asarray(indices)
    require(j.ndim == 1 and j.dtype.kind in "iu" and ((j >= 0) & (j <= 129)).all(), "index")
    require(gains.shape == (len(cells), 4) and np.isfinite(gains).all()
            and (mass >= 0).all() and abs(mass.sum()-1) < 1e-12, "gains or mass")
    price = np.asarray(cells)[:, 1] / 1000
    penalty = (j[:, None] / 8) * price
    future = gains[None, :, 1:] - penalty[:, :, None]
    future[:, np.asarray(cells)[:, 2] == 1] = 0.
    first = gains[:, 0] - penalty + np.maximum(future, 0.) @ mass
    out = np.concatenate([(first > 0)[:, :, None], future > 0], axis=2).astype(float)
    out[j == 129] = 0.
    return out


def calibration(cells, hist, base, candidates):
    """Compute stratified paired moments from the full 24-bin sufficient table."""
    validate(cells, hist)
    require(len(cells) == 60 and base.shape == (60, 4) and candidates.shape == (130, 60, 4),
            "selection coverage")
    mix = np.concatenate([candidates, base[None]])
    require(np.isfinite(mix).all() and ((0 <= mix) & (mix <= 1)).all()
            and not mix[:, np.asarray(cells)[:, 2] == 1, 1:].any(), "invalid action")
    p, pq = mix[:, :, :1], mix[:, :, :1]*mix[:, :, 1:]
    gain = (p[:-1]-p[-1])[..., None]*D1 + (pq[:-1]-pq[-1])[..., None]*D2
    means = (gain*hist).sum((2, 3)) / N
    var = ((gain-means[:, :, None, None])**2 * hist).sum((2, 3)) / (N-1)
    se = np.sqrt(var.sum(1) / N) / len(cells)
    # Sum integer fee units before scaling to preserve exact ties among deterministic rules.
    fee = ((p+pq)*hist.sum(2)*np.asarray(cells)[:, 1, None]).sum((1, 2)) / (60*N*1000)
    return means.mean(1), se, fee[:-1] - fee[-1]


def choose(delta, se, fee, margin):
    require(all(v.shape == (130,) and np.isfinite(v).all() for v in (delta, se, fee))
            and (se >= 0).all(), "candidate statistics")
    feasible = np.flatnonzero((delta >= margin*se) & (fee < 0))
    return int(feasible[np.argmin(fee[feasible])]) if len(feasible) else -1


def select(cells, hist, base, values):
    candidates = rules(cells, values.predict(cells), values.mass, np.arange(130))
    d, se, cost = calibration(cells, hist, base, candidates)
    choices = dict(SAFE=choose(d, se, cost, 1.645), POINT=choose(d, se, cost, 0.))
    rows = [dict(j=j, delta=d[j], se=se[j], fee_delta=cost[j],
                 point_ok=int(d[j] >= 0 and cost[j] < 0),
                 safe_ok=int(d[j] >= 1.645*se[j] and cost[j] < 0)) for j in range(130)]
    return choices, rows
