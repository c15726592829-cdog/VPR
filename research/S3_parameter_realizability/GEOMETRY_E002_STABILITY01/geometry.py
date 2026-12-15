"""FP64 matched-C directions and diagnostics. No model or sampled text."""
from dataclasses import dataclass

import numpy as np

from ..GEOMETRY_E002_SIGNAL01.common import check, require


@dataclass
class Map:
    K: np.ndarray
    F: np.ndarray
    g: np.ndarray
    weak: np.ndarray
    active: int
    rank: int
    cond: float


def build(F, g, arm, q):
    """Spectral square root implementation including the constrained subspace."""
    s, U = np.linalg.eigh(F)
    require(s[0] > s[-1]*q["rtol"] and s[0] > 0, "raw metric rank")
    weak = s < q["cut"] * s.mean()
    lam, basis = s, U
    if arm == "RIDGE":
        lam = s + q["ridge"] * s.mean()
    elif arm == "CUT":
        lam, basis = s[~weak], U[:, ~weak]
    elif arm == "DIAG":
        w = q["diagonal_mix"]
        lam, basis = np.linalg.eigh((1-w)*F + w*np.diag(np.diag(F)))
    else:
        require(arm == "EQ", "unknown method")
    require(len(lam) and lam[0] > 0, "empty metric")
    H = basis / np.sqrt(lam)
    h = H.T @ g
    active = int(np.linalg.norm(h) > q["rtol"])
    if active:
        unit = h / np.linalg.norm(h)
        H = H - np.outer(H @ unit, unit)
    K = H @ H.T
    return Map(K, F, g, U[:, weak], active, len(lam), float(lam[-1]/lam[0]))


def direction(op, a, q):
    u = op.K @ a
    energy = u @ op.F @ u
    if energy <= q["rtol"]**2:
        return None
    v = u * np.sqrt(2*q["delta"]/energy)
    check(v @ op.F @ v/2, q["delta"], "raw C scale")
    if op.active:
        check(op.g @ v, 0, "C equality")
    return v


def local(v, z, cost, y):
    t = z @ v
    dp = (t*y).mean(1)
    down = np.maximum(-dp, 0.)
    all_gain = -((t-t.mean(1, keepdims=True))*cost).mean(1)
    mass = y.sum(1)
    mu = (y*cost).sum(1)/np.maximum(mass, 1)
    within = ((mu[:, None]-cost)*y*t).sum(1)
    kl = (t*t).mean(1)/2
    return dp, down, all_gain, within, kl


def measure(op, a, b, z, cost, y, q, v_eq):
    v = direction(op, a, q)
    if v is None:
        return {"status": "ZERO_FIT"}, None, None
    K = op.K
    E = (a @ K @ a + b @ K @ b)/2
    S = a @ K @ b
    check(E, S + (a-b) @ K @ (a-b)/2, "bilinear decomposition")
    dp, down, gain, within, kl = local(v, z, cost, y)
    k, T, L = kl.mean(), b @ v, down.mean()
    delta = q["delta"]
    fac = np.sqrt(delta/k) if k > 1e-20 else None
    row = dict(status="OK", rank=op.rank, condition=op.cond, active=op.active,
               C_kl=v @ op.F @ v/2, C_dp=op.g @ v,
               cos_EQ=(v @ op.F @ v_eq)/(2*delta) if v_eq is not None else None,
               weak_share=np.linalg.norm(op.weak.T @ v)**2/(v @ v),
               ratio=S/E if E > 1e-20 else None, E=E, S=S,
               B_kl=k, multiplier=k/delta, drift=k-delta, excess=max(0., k-delta),
               D=abs(k-delta), T=T, W=within.sum()/y.sum(), L=L, B_dp=dp.mean(),
               B_worst=dp.min(), B_all=gain.mean(), T_star=T*fac if fac is not None else None,
               L_star=L*fac if fac is not None else None)
    return row, v, (dp, down, gain, within, kl)


def compare(row, ref):
    if row["status"] != "OK" or ref["status"] != "OK":
        return
    for k in ("D", "T", "L", "T_star", "L_star", "W", "B_all"):
        if row[k] is not None and ref[k] is not None:
            row["diff_"+k] = row[k] - ref[k]
    row.update(H1=int(row["D"] < ref["D"]), T_improves=int(row["T"] > ref["T"]),
               T_positive=int(row["T"] > 0), L_ok=int(row["L"] <= ref["L"]))
    row["H2"] = int(all(row[k] for k in ("H1", "T_improves", "T_positive", "L_ok")))


def cos_lr(left, right, z):
    if left is None or right is None:
        return None
    u, v = (z @ left).ravel(), (z @ right).ravel()
    den = np.linalg.norm(u)*np.linalg.norm(v)
    return float(u @ v / den) if den > 0 else None


def controls(cfg):
    c, q = cfg["control"], cfg["real"]
    F, g = np.diag(c["F_C"]), np.array(c["g"])
    a, b = np.array(c["a"]), np.array(c["b"])
    results = []
    for arm in q["arms"]:
        v = direction(build(F, g, arm, q), a, q)
        for case, f in enumerate(c["F_B"]):
            k = (v*np.array(f)) @ v/2
            results.append(dict(arm=arm, case=case, v=v, C_kl=v @ F @ v/2,
                                B_kl=k, D=abs(k-q["delta"]), T=b @ v))
    return results
