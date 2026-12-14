"""E002 CPU FP64. All fits see A only. X x G equal-sized frozen prefix grid."""
import numpy as np
from scipy.optimize import nnls

TOL = 1e-10
CHECK = 1e-8
DIMS = (16, 32, 64)
METHOD = ("D0", "D1", "D2", "D3", "D4", "D5")
TARGET = (0, 1, 2, 1, 1, 1)
MODE = ("mixture", "free", "mixture", "mixture", "prefix", "cone")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check(a, b, label):
    error = np.max(np.abs(np.asarray(a) - b) / (1 + np.abs(b)), initial=0.)
    require(error <= CHECK, f"{label}: {error}")
    return float(error)


def cosine(a, b):
    x, y = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.clip(a @ b / (x*y), -1, 1)) if min(x, y) > TOL else None


def terms(r, c, loo=False):
    count = r.sum(axis=1)
    total = count.sum()
    require(total > 0, "no mixture successes")
    mu = (r*c).sum()/total
    px = r.mean(axis=1)
    local = np.divide((r*c).sum(axis=1), count, out=np.zeros_like(px), where=count > 0)
    w = r*(local[:, None]-c)
    m = (r-px[:, None])*(mu-local[:, None])
    f = r*(mu-c)
    fc = f - f.mean(axis=1, keepdims=True)
    residual = max(check(w+m, fc, "split"), check(w.mean(1), 0., "conditional mean"),
                   check((r*w).mean(1), 0., "conditional success"),
                   check((w*m).mean(1), 0., "conditional orthogonality"),
                   check(np.mean(w*w + m*m), np.mean(fc*fc), "energy"))
    if loo:
        w *= np.divide(count, count-1, out=np.zeros_like(px), where=count > 1)[:, None]
        fc = w + m
    return np.stack((fc, w, m), axis=2), residual


class Batch:
    def __init__(self, z, r, c, centered=False, loo=False):
        self.r, self.c = np.asarray(r, float), np.asarray(c, float)
        require(self.r.ndim == 2 and r.shape == c.shape == z.shape[:2] and
                np.isin(self.r, [0, 1]).all() and np.isfinite(z).all() and
                np.isfinite(c).all(), "invalid sample")
        self.z = z-z.mean(1, keepdims=True) if centered else z
        self.x = self.z.reshape(r.size, -1)
        self.count = self.r.sum(1).astype(int)
        self.px = self.r.mean(1)
        self.h, self.res = terms(self.r, self.c, loo)
        self.energy = (self.h**2).mean(axis=(0, 1))
        self.g = (self.z*self.r[:, :, None]).mean(1)

    def support(self):
        return {"success_n": int(self.count.sum()), "zero": int(sum(self.count == 0)),
                "single": int(sum(self.count == 1)), "counts": self.count.tolist(),
                "energies": self.energy.tolist(), "split_residual": self.res}


def constraints(matrix):
    lengths = np.linalg.norm(matrix, axis=1)
    valid = lengths > TOL
    rows = matrix[valid] / lengths[valid, None]
    _, s, vh = np.linalg.svd(rows, full_matrices=False)
    rank = int(sum(s > TOL*s[0])) if len(s) else 0
    return rows, vh[:rank], np.flatnonzero(valid)


def solve(free, system, cone=False):
    rows, basis, ids = system
    if not len(rows):
        return free.copy(), [], 0.
    if cone:
        # Projection onto {u: rows @ u >= 0} via the polar cone.
        lam = nnls(rows.T, -free, maxiter=1000)[0]
        u = free + rows.T @ lam
        gap = rows @ u
        residual = max(float(np.max(-gap)), float(np.max(-lam)),
                       float(np.max(np.abs(lam*gap)) / (1+free@free)))
        active = ids[np.abs(gap) <= TOL]
    else:
        u = free - basis.T @ (basis @ free)
        residual = max(float(np.max(np.abs(rows @ u))),
                       float(np.linalg.norm((free-u)-basis.T@(basis@(free-u)))))
        active = ids
    require(residual <= CHECK, "KKT feasibility or complementarity")
    return u, active.tolist(), residual


def fit(a, d, delta=0.01, full=False):
    n = a.r.size
    design = a.x[:, :d] / np.sqrt(n)
    left, s, vt = np.linalg.svd(design, full_matrices=False)
    keep = s > TOL*s[0]
    white = vt[keep].T / s[keep]
    rank = int(keep.sum())
    free = left[:, keep].T @ (a.h.reshape(n, 3)/np.sqrt(n))
    grad = a.g[:, :d] @ white
    mix = constraints(grad.mean(axis=0, keepdims=True))
    by_prefix = constraints(grad)
    empty = (np.empty((0, rank)), np.empty((0, rank)), np.array([], int))
    systems = (mix, empty, mix, mix, by_prefix, by_prefix)
    out, raw, vec, projected = [], [], [], []
    for j, target in enumerate(TARGET):
        q = free[:, target]
        system = systems[j]
        u, active, kkt = solve(q, system, j == 5)
        v = white @ u
        en = float(u@u)
        energy = a.energy[target]
        error = max(kkt, check(q@u, en, "projection"), check((design@v)@(design@v), en, "Fisher"))
        status = ("ZERO_RANK" if not rank else "ZERO_TARGET" if energy == 0 else
                  "ZERO_DIRECTION" if np.sqrt(en) <= TOL else "OK")
        scale = np.sqrt(2*delta/en) if status == "OK" else None
        info = dict(status=status, chi=en/energy if energy > 0 else None,
                    rank=rank, constraint_rank=len(system[1]), active=len(active),
                    scale=scale, residual=error, projected_energy=en,
                    representation_loss=energy-q@q, constraint_loss=(q-u)@(q-u))
        if full:
            info.update(direction=v.tolist(), active_ids=active, retained_ids=system[2].tolist())
        out.append(info)
        raw.append(v)
        vec.append(v*scale if scale is not None else np.zeros(d))
        projected.append(u)
    linearity = check(projected[0], projected[2]+projected[3], "linear projector")
    modes = {}
    for key, x, y in (("free", free[:, 1], free[:, 2]), ("mixture", projected[3], projected[2])):
        co = cosine(x, y)
        modes[key] = dict(inner=x@y, cosine=co,
                          degrees=np.degrees(np.arccos(co)) if co is not None else None,
                          energy_within=x@x, energy_composition=y@y,
                          chi_within=x@x/a.energy[1] if a.energy[1] else None,
                          chi_composition=y@y/a.energy[2] if a.energy[2] else None)
    singular2 = s*s
    stats = dict(rank=rank,
                 effective_rank=singular2.sum()**2/(singular2@singular2) if rank else 0.,
                 fisher_condition=(s[0]/s[keep][-1])**2 if rank else None,
                 cross=modes, linearity=linearity, kkt_max=max(i["residual"] for i in out))
    if full:
        stats.update(eigenvalues=singular2.tolist(),
                     gradients=((design.T @ a.h.reshape(n, 3))/np.sqrt(n)).T.tolist())
        remainder, _, _ = solve(free[:, 2], by_prefix)
        stats["composition_norm_after_prefix_equal"] = np.linalg.norm(remainder)
    return np.array(vec).T, out, stats


def evaluate(b, directions, valid, full=False):
    """Use the unmodified within/composition definitions even when fitting LOO."""
    r, c = b.r, b.c
    t = b.z[:, :, :directions.shape[0]] @ directions
    u = t - t.mean(axis=1, keepdims=True)
    dp = (t*r[:, :, None]).mean(1)
    du = (u*r[:, :, None]).mean(1)
    count = r.sum()
    w, m = terms(r, c)[0][:, :, 1:].transpose(2, 0, 1)
    own = (w[:, :, None]*u).sum(1)/count
    shift = (m[:, :, None]*u).sum(1)/count
    W, J = own.sum(0), shift.sum(0)
    direct = (r[:, :, None]*((r*c).sum()/count-c)[:, :, None]*u).sum((0, 1))/count
    check(W+J, direct, "conditional improvement")
    all_cost = -(c[:, :, None]*u).mean((0, 1))
    fail = None
    if count < r.size:
        nu = ((1-r)*c).sum()/(r.size-count)
        fail = (((1-r)*(nu-c))[:, :, None]*u).sum((0, 1))/(r.size-count)
        check(r.mean()*direct+(1-r.mean())*fail+(nu-(r*c).sum()/count)*du.mean(0),
              all_cost, "all path costs")
    result = []
    for j, ok in enumerate(valid):
        if not ok:
            result.append(None)
            continue
        record = dict(W=W[j], J=J[j], conditional=direct[j], all_cost=all_cost[j],
                      failure=fail[j] if fail is not None else None,
                      dp=dp[:, j].mean(), centered_dp=du[:, j].mean(),
                      kl=0.5*np.mean(t[:, :, j]**2), L=np.maximum(-dp[:, j], 0).mean(),
                      worst=dp[:, j].min(), negative=float(np.mean(dp[:, j] < -TOL)))
        if full:
            local = []
            for i, n in enumerate(b.count):
                local.append(dict(n=int(n), dp=dp[i, j], centered_dp=du[i, j],
                                  W=own[i, j] if n else None, J=shift[i, j] if n else None,
                                  gain=own[i, j]*count/n if n else None,
                                  kl=0.5*np.mean(t[i, :, j]**2)))
            record["prefix"] = local
            record["equal_question"] = np.mean([p["gain"] for p in local]) if b.count.min() else None
        result.append(record)
    return result


def analyze(a, b, d, full=False):
    vec, rows, stats = fit(a, d, full=full)
    valid = [r["status"] == "OK" for r in rows]
    result = dict(zip(METHOD, rows, strict=True))
    for name, batch in (("A", a), ("B", b)):
        for r, y in zip(rows, evaluate(batch, vec, valid, full), strict=True):
            r[name] = y
    return dict(methods=result, geometry=stats), vec
