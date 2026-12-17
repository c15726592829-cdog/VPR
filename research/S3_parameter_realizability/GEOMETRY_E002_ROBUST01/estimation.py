"""Matched feedback tables, route differences and kernel controls. No oracle evaluation."""
from dataclasses import dataclass
import hashlib
import numpy as np

from ..GEOMETRY_E002_POLICY01.actor import require
from ..GEOMETRY_E002_EXPLORATION01.learner import world, success
from ..GEOMETRY_E002_CONSTRAINED01.allocation import H, N, D1, D2, validate, learn


# The PR 39 simulation with a new stream and separate histograms for each half.
def draw_counts(cells, policy, r, stream):
    """Paired depths share a world, a route uniform and an outcome uniform."""
    require(stream in (4, 5) and len(cells) == 60, "training partition")
    draw = np.random.Generator(np.random.PCG64([20261217, 3000+r, stream])).random((60, N, 4))
    z, h = world(draw)
    hist = np.zeros((2, 60, 3, 8), dtype=np.int64)
    for j, x in enumerate(cells):
        def bit(left):
            return success(x[0], z[j], draw[j, :, 2] < left, draw[j, :, 3])
        y0 = bit(policy[x + (0, 0, 0)][1])
        route1 = np.array([policy[x + (1, u, 0)][1] for u in H])
        code = y0 + 2 * bit(route1[1+h[j]])
        if x[2] == 2:
            route2 = np.array([[policy[x+(2, u, v)][1] for v in (-1, 1)] for u in H])
            code += 4 * bit(route2[1+h[j], (z[j] > 0).astype(int)])
        for half, cases in enumerate(np.split(8*(h[j]+1) + code, 2)):
            hist[half, j] = np.bincount(cases, minlength=24).reshape(3, 8)
    for block in hist:
        validate(cells, 2*block)
    return hist, hashlib.sha256(draw.astype("<f8", copy=False).tobytes()).hexdigest()


def features(cells, policy):
    """Enumerate published possibilities, never the realized hint of a test world."""
    first = np.zeros((len(cells), 3))
    later = np.zeros((len(cells), 3, 2))
    for k, x in enumerate(cells):
        def direction(t, h, v):
            return 2*policy[x+(t, h, v)][1]-1
        root = direction(0, 0, 0)
        for j, h in enumerate(H):
            now = direction(1, h, 0)
            first[k, j] = (now-root)*x[0]/10
            if x[2] == 2:
                later[k, j] = [(direction(2, h, v)-now)*x[0]/10 for v in (-1, 1)]
    return first, later


@dataclass(frozen=True)
class Routes:
    weights: np.ndarray
    mass: np.ndarray

    def predict(self, cells, policy):
        a, b = features(cells, policy)
        first = (a*self.weights[:, 0]) @ self.mass
        later = (b*self.weights[:, 1:]).sum(axis=2)
        return np.column_stack([first, later])


def train(cells, policy, halves):
    require(halves.shape == (2, 60, 3, 8), "split frequencies")
    first, later = features(cells, policy)
    kernels, routes = [], []
    for j, counts in enumerate((halves.sum(0), *halves)):
        # Duplicate half counts only to use the original validator and mean-target KRR.
        # Source size and unnormalized route ridge always use the observed counts.
        kernel = learn(cells, counts if j == 0 else 2*counts)
        kernels.append(kernel)
        weights = np.zeros((3, 3))
        for u in range(3):
            n = counts[:, u].sum(axis=1)
            design = first[:, u]
            weights[u, 0] = design @ (counts[:, u] @ D1) / (1 + n @ design**2)
            x = later[:, u]  # rows for cap one have zero features
            weights[u, 1:] = np.linalg.solve(x.T @ (n[:, None]*x)+np.eye(2),
                                               x.T @ (counts[:, u] @ D2))
        require(np.isfinite(weights).all(), "route model")
        weights.flags.writeable = False
        routes.append(Routes(weights, kernel.mass))
    return kernels, routes


def predictions(models, cells, policy):
    kernels, routes = models
    mass = np.stack([m.mass for m in kernels])
    y = np.stack([m.predict(cells) for m in kernels])
    z = np.stack([m.predict(cells, policy) for m in routes])
    require(np.isfinite(z).all() and np.isfinite(y).all(), "invalid predictions")
    return (y, z), mass
