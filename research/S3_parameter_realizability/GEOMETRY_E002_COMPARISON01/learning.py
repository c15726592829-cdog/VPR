"""Paired learning with and without a detached success-conditioned target."""
import hashlib
import numpy as np
from ..GEOMETRY_E002_POLICY01.actor import require, initialize, forward, catalogue, gradient, ascent
from ..GEOMETRY_E002_POLICY01.train import center, fingerprint
from ..GEOMETRY_E002_EXPLORATION01.learner import episode, schedule
from .system import MODES, policy, inputs, score, reach


def warm(cfg, grid, rep):
    """Identical prefix of EARLY's fixed 512-step schedule, once per replicate."""
    seed = cfg["actor"]["id"]+rep
    _, x, allowed, base = catalogue(grid.tolist())
    roots = np.repeat(base, 12)
    features = np.repeat(grid, 12, axis=0).T
    t = initialize(seed)
    rng = np.random.default_rng([20261217, seed, 1])
    digest = hashlib.sha256()
    moments = [(np.zeros_like(y), np.zeros_like(y)) for y in t]
    identity = dict(rep=rep, initial=fingerprint(t))
    trace = []
    for k in range(1, 129):
        eps = .30-.26*(k-1)/511
        p, cache = forward(t, x, allowed, eps)
        draw = rng.random((720, 6))
        digest.update(draw.astype("<f8").tobytes())
        log, r, index, owner = episode(p, roots, features, draw, schedule("EARLY", k))
        w = np.bincount(index, weights=center(r)[owner], minlength=3*len(x)).reshape(-1, 3)/720
        ascent(t, gradient(t, x, cache, p, eps, w), moments, k)
        trace.append(dict(rep=rep, step=k, **log))
    identity.update(draw=digest.hexdigest(), warm=fingerprint(t))
    return [np.repeat(v[None], len(MODES), 0) for v in t], trace, identity


def backup(p, law, visit):
    # Each column already includes exogenous history mass. Subtree sums integrate
    # the empirical next-hint law without divisions at zero-frequency histories.
    q = np.zeros_like(p)
    q[..., :2] = law.y
    fees = np.ones((len(p), 1))
    fees[MODES.index("B")] = 2
    c = fees*law.grid[:, 1]/1000
    v2 = (q[:, :, 4:]*p[:, :, 4:]).sum(-1)
    d, e = MODES.index("D"), MODES.index("E")
    v2[d] = law.y[:, 4:].max(-1)
    q[:, :, 1:4, 2] = v2.reshape(len(p), len(law.grid), 3, 2).sum(-1)-c[..., None]*law.m[:, 1:4]
    q[:, law.grid[:, 2] == 1, 1:4, 2] = 0
    v1 = (q[:, :, 1:4]*p[:, :, 1:4]).sum(-1)
    v1[d] = q[d, :, 1:4].max(-1)
    stop = p[e, :, 1:4, :2]
    v1[e] = (law.y[:, 1:4]*stop).sum(-1)/stop.sum(-1)
    q[:, :, 0, 2] = v1.sum(-1)-c
    w = p*q
    for k in "ABCH":
        w[MODES.index(k)] *= visit[MODES.index(k), ..., None]
    return w


def tilt(mass, costs, beta):
    """mass is joint on-policy probability of a successful terminal at each history."""
    p = mass.sum(-1, keepdims=True)
    avg = lambda x: np.divide((mass*x).sum(-1, keepdims=True), p,
                              out=np.zeros_like(p), where=p>0)
    e = np.exp(-beta*costs)
    ratio = np.divide(e, avg(e), out=np.ones_like(mass), where=p>0)
    delta = mass*(ratio-1)
    residual = np.abs(delta.sum(-1))
    expense = (costs*delta).sum(-1)
    kl = avg(ratio*np.log(ratio))[..., 0]
    mu = avg(costs)
    var = avg((costs-mu)**2)[..., 0]
    require(np.max(residual) < 1e-12 and np.max(expense) <= 1e-12 and np.min(kl) >= -1e-12,
            "mass or monotonicity")
    return (ratio-1)/beta, mu-costs, dict(mass_error=residual.max(-1), ideal_dc=expense.mean(-1),
        kl=kl.mean(-1), zero=(p[..., 0] == 0).sum(-1), flat=(var <= 1e-15).sum(-1),
        improved=(expense < -1e-12).sum(-1))


def add_scores(stop):
    """Propagate each weighted terminal event to every ancestral query."""
    w = np.zeros((*stop.shape[:-1], 3))
    w[..., :2] = stop
    w[..., 1:4, 2] = stop[..., 4:, :].reshape(*stop.shape[:2], 3, 4).sum(-1)
    w[..., 0, 2] = stop[..., 1:, :].sum((-1, -2))
    return w


def weights(p, law, beta):
    visit = reach(p)
    base = backup(p, law, visit)
    won = p[..., :2]*law.y*visit[..., None]
    factor, first, stats = tilt(won.sum(-1), law.cost, beta)
    exp, linear = [add_scores(won*scale[..., None]) for scale in (factor, first)]
    extra = np.zeros_like(base)
    for k in "CGHI":
        j = MODES.index(k)
        extra[j] = (exp if k in "CG" else linear)[j]
    return base, extra, stats


def backprop(t, x, h, p, w):
    # Derivative of sum of fixed action weights times log pi.
    dz = (w-p*w.sum(-1, keepdims=True)).reshape(len(p), -1, 3)/(len(x)//10)
    dh = (dz @ t[2].transpose(0, 2, 1))*(1-h*h)
    return [x.T @ dh, dh.sum(1), h.transpose(0, 2, 1) @ dz, dz.sum(1)]


def norm(arrays):
    return np.sqrt(sum((v.reshape(len(v), -1)**2).sum(1) for v in arrays))


def learn(t, law, cfg, rep):
    x = inputs(law.grid)
    moments = [(np.zeros_like(v), np.zeros_like(v)) for v in t]
    require(all(np.array_equal(v, np.broadcast_to(v[:1], v.shape)) for v in t), "initial pairing")
    trace = []
    snapshots = [[v[0].copy() for v in t]]
    for k in range(1, cfg["actor"]["steps"]+1):
        p, h = policy(t, law.grid, x)
        base, delta, stat = weights(p, law, cfg["beta"])
        g = backprop(t, x, h, p, base+delta)
        stat.update(grad=norm(g), component=norm(backprop(t, x, h, p, delta)))
        ascent(t, g, moments, k)
        after = score(policy(t, law.grid, x)[0], law).mean(1)
        require(np.isfinite(after).all() and all(np.isfinite(v).all() for v in t), "nonfinite fit")
        if k == 1:
            snapshots.append([v.copy() for v in t])
        for j, arm in enumerate(MODES):
            trace.append(dict(rep=rep, arm=arm, step=k, success=after[j, 0], cost=after[j, 1],
                              **{name: arr[j] for name, arr in stat.items()}))
    return trace, snapshots
