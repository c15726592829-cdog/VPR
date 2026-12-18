"""Outcome-blind deployment interface. Fit reads only the calibration table."""
import itertools
import numpy as np

from common import ARMS, CFG, DATA, PUBLIC, check, obj, save, seed, file_sha, table


def normalized(x):
    return x / x.sum()


def soft(x):
    return normalized(np.exp(x - np.max(x)))


def project(x):
    """Euclidean simplex projection, equal priors only."""
    y = np.sort(x)[::-1]
    t = (y.cumsum() - 1) / np.arange(1, len(y) + 1)
    return normalized(np.maximum(0, x - t[np.flatnonzero(y > t)[-1]]))


def solve(s, c, kind="KL"):
    s, c = np.asarray(s, float), np.asarray(c, float)
    check(np.isfinite(s).all() and np.isfinite(c).all(), "nonfinite fit")
    target = s[0]
    active = (s == target) if target == max(s) else np.ones(len(s), bool)

    def choice(lam):
        x = (lam * (s[active] - target) - c[active]) / CFG["eta_tokens"]
        q = np.zeros_like(s)
        q[active] = soft(x) if kind == "KL" else project((1 + x) / len(s))
        return q

    q = choice(0)
    if q @ (s - target) >= 0:
        return q
    lo, hi = 0., 1.
    while choice(hi) @ (s - target) < 0:
        hi *= 2
        check(hi < 1e14, "could not bracket dual")
    for _ in range(90):
        mid = (lo + hi) / 2
        if choice(mid) @ (s - target) < 0:
            lo = mid
        else:
            hi = mid
    return choice(hi)


def linear(s, c):
    unit = np.eye(len(s))
    feasible = [v for i, v in enumerate(unit) if s[i] >= s[0]]
    fixed = min(feasible, key=lambda v: v @ c)
    for i, j in itertools.combinations(range(len(s)), 2):
        if (s[i] - s[0]) * (s[j] - s[0]) < 0:
            w = (s[0] - s[j]) / (s[i] - s[j])
            feasible.append(w * unit[i] + (1 - w) * unit[j])
    return min(feasible, key=lambda v: v @ c), fixed


def cfvo(success, cost):
    """Preserve success mass separately within each question, including zero success."""
    w = np.full_like(cost, 1 / 8, dtype=float)
    for v, s, c in zip(w, success, cost):
        mask = s.astype(bool)
        if mask.any():
            v[mask] = soft(-c[mask] / CFG["eta_tokens"]) * s.mean()
    check(np.allclose(w.sum((1, 2)), 1) and np.allclose((w * success).sum((1, 2)),
          success.mean((1, 2))), "path mass")
    return w


def fit(rows):
    ids, arr = table(rows, "fit")
    result = {}
    for ds in DATA:
        mask = np.array([d == ds for d, _ in ids])
        success, cost = arr["v0"][mask], arr["cost"][mask]
        s, c = success.mean((0, 1)), cost.mean((0, 1))
        lp, fixed = linear(s, c)
        w = cfvo(success, cost)
        strategies = dict(zip(ARMS, np.eye(4)))
        strategies.update(prior=np.array(CFG["prior"]), KL=solve(s, c), LP=lp, fixed=fixed,
                          quadratic=solve(s, c, "quadratic"), unconstrained=soft(-c / CFG["eta_tokens"]),
                          projected=w.sum(1).mean(0))
        for name, q in strategies.items():
            check(abs(q.sum() - 1) < 1e-12 and min(q) >= 0, "policy probability")
            if name in ("KL", "quadratic", "LP", "fixed"):
                check(q @ s >= s[0] - 1e-12, "success constraint")
        result[ds] = dict(s=s.tolist(), c=c.tolist(),
                          weights={k: v.tolist() for k, v in strategies.items()},
                          ideal_cost=float(np.mean((w * cost).sum((1, 2)))),
                          ideal_success=float(success.mean()), prior_cost=float(cost.mean()))
    return result


def lock(fitted, roster):
    decisions = []
    for item in roster:
        if item["split"] != "test":
            continue
        for rep in range(2):
            u = (seed("choice", item["id"], rep) >> 7) / 2**53
            weights = fitted[item["ds"]]["weights"]
            actions = {}
            for name, w in weights.items():
                f = np.cumsum(w)
                f[-1] = 1.
                actions[name] = int(np.searchsorted(f, u, side="right"))
            decisions.append(dict(id=item["id"], rep=rep, selected=actions))
    check(len(decisions) == CFG["splits"]["test"] * 4, "commit decision count")
    return decisions


if __name__ == "__main__":
    fit_file = PUBLIC / "fit.json"
    roster_file = PUBLIC / "roster.json"
    fitted = fit(obj(fit_file))
    save(PUBLIC / "policies.json", fitted)
    save(PUBLIC / "choices.json", lock(fitted, obj(roster_file)))
    save(PUBLIC / "commitment.json", {name: file_sha(PUBLIC / name) for name in (
        "fit.json", "policies.json", "choices.json", "roster.json", "preflight.json",
        "fit_devices.json", "fit_resources.json")})
