"""Finite experiment. Model inputs, complete paired feedback and policy accounting."""
from dataclasses import dataclass
from itertools import product
import hashlib
import numpy as np
from ..GEOMETRY_E002_POLICY01.actor import require

MODES = "ABCDEFGHI"
DEPTH = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 2])
H = np.array([0, -1, 0, 1, -1, -1, 0, 0, 1, 1])
V = np.array([0, 0, 0, 0, -1, 1, -1, 1, -1, 1])
PAIR = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)


def cells(cfg, split):
    require(split in ("source", "calibration", "main", "weak", "price"), "split")
    return np.array(list(product(cfg.get(split, cfg["target"]) if split in ("source","calibration")
                                 else cfg["target"],
                                 cfg["unseen" if split == "price" else "prices"], cfg["caps"])))


def inputs(grid):
    """Padded leaf rows of one-query cells never receive mass or gradients."""
    i, l, cap = grid.T
    return np.stack(np.broadcast_arrays(i[:, None]/10, (l[:, None]-70)/50,
                    cap[:, None]*2-3, DEPTH-1, H, V), axis=-1).reshape(-1, 6)


def policy(t, grid, x=None):
    if x is None:
        x = inputs(grid)
    a, b, c, d = t
    h = np.tanh(x @ a + b[:, None])
    logits = (h @ c + d[:, None]).reshape(len(a), len(grid), 10, 3)
    logits[..., 2] = np.where(DEPTH < grid[:, 2:3], logits[..., 2], -np.inf)
    exp = np.exp(logits - logits.max(-1, keepdims=True))
    return exp / exp.sum(-1, keepdims=True), h


def draw(grid, cfg, rep, stream):
    require(stream in (4, 5) and len(grid) == 60, "partition")
    n = cfg["worlds"]
    rng = np.random.default_rng([cfg["stream"], cfg["actor"]["id"]+rep, stream])
    draws = rng.random((len(grid), n, 3))
    u, v, w = np.moveaxis(draws, 2, 0)
    z = np.where(u < .5, -1, 1)
    h = np.where(v < .5, 0, np.where(v < .95, z, -z))
    offset = 27*grid[:, :1]*z
    code = (w < (700+offset)/1000) + 2*(w < (700-offset)/1000)
    second = (z > 0) & (grid[:, 2:3] == 2)
    index = 24*np.arange(len(grid))[:, None] + 8*(h+1) + 4*second + code
    counts = np.bincount(index.ravel(), minlength=24*len(grid)).reshape(len(grid), 3, 2, 4)
    return counts, hashlib.sha256(draws.astype("<f8").tobytes()).hexdigest()


@dataclass
class Law:
    grid: np.ndarray
    m: np.ndarray     # P(history | forced queries)
    y: np.ndarray     # P(history AND success if taking route a | forced queries)
    cost: np.ndarray  # accumulated fee at each depth


def aggregate(grid, masses, wins):
    n = len(grid)
    def expand(x):
        branch = x.sum(2)
        leaves = x.reshape((n, 6) + x.shape[3:]).copy()
        leaves[grid[:, 2] == 1] = 0
        return np.concatenate([branch.sum(1, keepdims=True), branch, leaves], axis=1)
    m, y = expand(masses), expand(wins)
    require(np.isfinite(m).all() and np.isfinite(y).all() and (m >= 0).all()
            and np.max(abs(m[:, 0]-1)) < 1e-12 and (y >= 0).all()
            and (y <= m[..., None]+1e-12).all(), "invalid tree")
    return Law(grid, m, y, grid[:, 1:2]*DEPTH/1000)


def empirical(grid, counts):
    require(counts.shape == (len(grid), 3, 2, 4) and (counts >= 0).all()
            and (counts == counts.astype(int)).all()
            and (counts.sum((1, 2, 3)) == 1024).all()
            and not counts[grid[:, 2] == 1, :, 1, :].any(), "counts")
    return aggregate(grid, counts.sum(3)/1024, (counts @ PAIR)/1024)


def holdout(grid, probs):
    """Only the scoring stage calls this function."""
    z = np.array([-1, 1])
    match = np.arange(-1, 2)[:, None]*z
    mass = np.broadcast_to(.5*np.take(probs, match), (len(grid), 3, 2))
    reward = .70+.027*grid[:, 0, None, None]*z[:, None]*np.array([1, -1])
    return aggregate(grid, mass, mass[..., None]*reward[:, None])


def reach(p):
    root = p[:, :, :1, 2]
    return np.concatenate([np.ones_like(root), np.repeat(root, 3, axis=-1),
                           np.repeat(root*p[:, :, 1:4, 2], 2, axis=-1)], axis=-1)


def score(p, law):
    require(np.isfinite(p).all() and (p >= 0).all() and np.max(abs(p.sum(-1)-1)) < 1e-12
            and not p[..., 2][:, DEPTH >= law.grid[:, 2:3]].any(), "policy")
    visits = reach(p)
    term = visits * law.m * p[..., :2].sum(-1)
    require(np.max(abs(term.sum(-1)-1)) < 1e-12, "missing path")
    success = visits * (p[..., :2]*law.y).sum(-1)
    return np.stack([success.sum(-1), (term*law.cost).sum(-1), (term*DEPTH).sum(-1),
                     (success*law.cost).sum(-1), term[..., 1:].sum(-1),
                     term[..., 4:].sum(-1)], axis=-1)


def calibration(p, grid, counts, pairs):
    """Integrate policy randomness within world. Resample neither the world nor an action."""
    empirical(grid, counts)
    end = reach(p)[..., None]*p[..., :2]
    leaves = end[:, :, 4:].reshape(len(p), len(grid), 3, 2, 2).copy()
    leaves[:, grid[:, 2] == 1] = 0
    one = end[:, :, 1:4, None, :]
    route = end[:, :, 0, None, None, :] + one + leaves
    wins = route @ PAIR.T
    fees = (one + 2*leaves).sum(-1) * grid[None, :, 1, None, None]/1000
    require(np.max(abs(route.sum(-1)-1)) < 1e-12, "calibration mass")
    result = {}
    for pair in pairs:
        a, b = map(MODES.index, pair)
        change = wins[a]-wins[b]
        d = (counts*change).sum((1, 2, 3))/1024
        se = np.sqrt((counts*(change-d[:, None, None, None])**2).sum()/(1023*1024))/len(grid)
        fee = ((fees[a]-fees[b])*counts.sum(-1)).sum()/(len(grid)*1024)
        result[pair] = dict(ds=d.mean(), se=se, dc=fee, accept=int(d.mean() >= 1.645*se and fee < 0))
    return result
