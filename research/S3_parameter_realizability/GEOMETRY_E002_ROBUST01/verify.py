"""Independent ROBUST01 auditor using the PR 39 reader, kernel reference and QA helpers only."""
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import sys
import time
import numpy as np
from ..GEOMETRY_E002_CONSTRAINED01.verify import (
    H, M, Audit, require, sha, rows, take, load_routes, refit, original, rule,
)

EXEC = "e41de23cd0e80e5cdd4196db250901e735c335cc"
BASE = "3a4f324f342cc21b38b45b376be64c28e032c94e"
FREEZE = "715fda3848ea8626abb383d72e86bdb66297e216"
MODES = ("AUTO", "SAFE", "GLOBAL", "LOCAL", "SINGLE", "ROBUST")
EPS = 1e-5

def training(it, r, lock, ck):
    init = np.random.default_rng([20261216, 3000+r, 0])
    raw = b""
    for a, b in [(6, 32), (32, 3)]:
        scale = (6/(a+b))**.5
        raw += init.uniform(-scale, scale, (a, b)).astype("<f8").tobytes() + bytes(8*b)
    require(sha(raw) == lock["initial"] and int(lock["actor_id"]) == r+3000, "init")
    rng = np.random.default_rng([20261217, 3000+r, 1])
    digest = hashlib.sha256()
    asks = units = 0
    for k in range(1, 513):
        digest.update(rng.random(4320).astype("<f8").tobytes())
        d = take(it, rep=r, step=k, arm="EARLY", n=720,
                 forced=240 if k <= 128 else 0, forced_units=16000 if k <= 128 else 0)
        n = int(d["voluntary"])+int(d["forced"])
        q, w, f = (int(d[t]) for t in ("second", "wins", "cost_units"))
        require(0 <= q <= n <= 720 and 0 <= w <= 720 and 0 <= int(d["left"]) <= 720
                and 0 <= int(d["second_after_forced"]) <= min(q, int(d["forced"]))
                and (n+q)*20 <= f <= (n+q)*120, "training accounting")
        ck.close([d["net"], d["eps"]], [(w-f*.001)/720, .30-.26*(k-1)/511], "training")
        asks += n+q
        units += f
    require(digest.hexdigest() == lock["draw"], "actor stream")
    return np.array([asks, units])


def reconstruct(cells, routes, it, lock, r, part, ck):
    """Decode each of the 7,864,320 paired worlds, also return independent calibration inputs."""
    rng = np.random.default_rng([20261217, 3000+r, 4 if part == "fit" else 5])
    raw = rng.random((60, 1024, 4))
    require(sha(raw.astype("<f8").tobytes()) == lock[part+"_draw"], "stream")
    u, v, w, coin = raw.transpose(2, 0, 1)
    z = 2*(u >= .5).astype(int)-1
    hint = z*((v >= .5).astype(int)-2*(v >= .95).astype(int))
    y = np.zeros((3, 60, 1024))
    grids = np.zeros((2, 60, 3, 8), dtype=np.int64)
    ordered = [[take(it, rep=r, split=part, half=n, i=i, l=l, b=b)
                for i, l, b in cells] for n in (0, 1)]
    for k, (i, l, b) in enumerate(cells):
        x = (i, l, b)
        for depth in range(b+1):
            table = np.array([[routes[x, depth, h if depth else 0, sign if depth == 2 else 0][1]
                               for sign in (-1, 1)] for h in H])
            p = table[hint[k]+1, (z[k]+1)//2]
            sign = 2*(w[k] < p).astype(int)-1
            y[depth, k] = coin[k]*1000 < 700+27*i*z[k]*sign
        enc = (hint[k]+1)*8 + (np.array([1, 2, 4]) @ y[:, k]).astype(int)
        for half in (0, 1):
            row = ordered[half][k]
            observed = [int(row[f"n{j}"]) for j in range(24)]
            bins = np.bincount(enc[512*half:512*(half+1)], minlength=24)
            ck.exact(observed, bins, "split feedback")
            grids[half, k] = bins.reshape(3, 8)
    return grids, hint, np.diff(y, axis=0)


def estimators(grid, table, halves):
    """Use augmented least squares, avoiding production's normal equations."""
    def contrasts(cells, tab, h):
        first, second = [], []
        for x in cells:
            p = tab[x, 1, h, 0][1]
            first.append([x[0]*(p-tab[x, 0, 0, 0][1])/5])
            second.append([x[0]*(tab[x, 2, h, z][1]-p)/5 for z in (-1, 1)]
                          if x[2] == 2 else [0., 0.])
        return np.array(first), np.array(second)

    def ridge(x, y, n):
        design = np.vstack([x*np.sqrt(n[:, None]), np.eye(x.shape[1])])
        target = np.r_[y/np.sqrt(n), np.zeros(x.shape[1])]
        return np.linalg.lstsq(design, target, rcond=None)[0]

    functions, coefs, masses = [], [], []
    for factor, counts in [(1, halves.sum(0)), (2, halves[0]), (2, halves[1])]:
        pred, mass = refit(grid, factor*counts)
        functions.append(pred)
        masses.append(mass)
        w = []
        for j, h in enumerate(H):
            x1, x2 = contrasts(grid, table, h)
            f = counts[:, j]
            n = f.sum(axis=1)
            d1 = f[:, [2, 6]].sum(1)-f[:, [1, 5]].sum(1)
            d2 = f[:, [4, 5]].sum(1)-f[:, [2, 3]].sum(1)
            # Y2 is undefined for cap one. Omit these rows, including their
            # constant residual, from the augmented least-squares problem.
            valid = np.array([cell[2] == 2 for cell in grid])
            w.append((ridge(x1, d1, n), ridge(x2[valid], d2[valid], n[valid])))
        coefs.append(w)

    def apply(cells, tab):
        source = [contrasts(cells, tab, h) for h in H]
        route = np.zeros((3, len(cells), 4))
        for t in range(3):
            for j, (x1, x2) in enumerate(source):
                a, b = coefs[t][j]
                route[t, :, 0] += masses[t][j]*(x1 @ a)
                route[t, :, j+1] = x2 @ b
        return np.stack([f(cells) for f in functions]), route, np.stack(masses)
    return apply


def lift(action):
    return np.column_stack([action[:, 0], action[:, 1:]*action[:, :1]])


def dual(a, b):
    """min over intercept/slope upper envelope. Enumerate its kinks, not primal mixtures."""
    i, j = np.array(list(combinations(range(a.shape[1]), 2))).T
    slopes = a-b
    change = slopes[:, i]-slopes[:, j]
    t = np.divide(b[:, j]-b[:, i], change, out=np.zeros_like(change), where=change != 0)
    t = np.column_stack([np.zeros(len(a)), np.ones(len(a)), t.clip(0, 1)])
    return (b[:, :, None]+slopes[:, :, None]*t[:, None, :]).max(1).min(1)


def inspect_local(cells, base, predictions, mass, recs, ck):
    """Verify upper bounds and feasible policies, including the recorded vertex-pair index."""
    q = np.array([[float(d[k]) for k in ("first", "neg", "empty", "pos")] for d in recs])
    index = np.array([float(d["index"]) for d in recs])
    require(((q >= 0) & (q <= 1)).all(), "proposal bounds")
    ref, plan = lift(base), lift(q)
    g = predictions.copy()
    g[:, :, 1:] *= mass[:, None, :]
    f = np.array(cells)[:, 1, None]*.001*np.column_stack([np.ones(3), mass])[:, None, :]
    gain = np.einsum("ij,kij->ik", plan-ref, g)
    saved = np.einsum("ij,kij->ik", ref-plan, f)
    ck.close([[d[k] for k in ("gain", "gain_a", "gain_b", "saving", "saving_a", "saving_b")]
              for d in recs], np.column_stack((gain, saved)), "local improvement")
    for cap in [1, 2]:
        mask = np.array([x[2] == cap for x in cells])
        vertices = np.array([[0.]*4]+[[1., *bits] for bits in product(range(cap), repeat=3)])
        delta = vertices[None, :, :]-ref[mask, None, :]
        up = np.einsum("ijk,ik->ij", delta, g[0, mask])
        down = -np.einsum("ijk,ik->ij", delta, f[0, mask])
        bound = dual(up, down)
        ck.close(bound, [r["optimum"] for keep, r in zip(mask, recs) if keep], "dual bound")
        ck.close(bound, np.minimum(gain[mask, 0], saved[mask, 0]), "primal feasible")
        if cap == 1:
            require(not q[mask, 1:].any(), "illegal second")
        # A tight primal certificate must have the archived vertex or crossing endpoints.
        left, right = np.array(list(combinations(range(len(vertices)), 2))).T
        ids = index[mask].astype(int)
        ck.exact(index[mask], ids, "index integer")
        require((ids >= 0).all() and (ids < len(vertices)+len(left)).all(), "index range")
        endpoint = ids < len(vertices)
        cond = plan[mask]
        if endpoint.any():
            ck.exact(cond[endpoint], vertices[ids[endpoint]], "pure")
        if (~endpoint).any():
            k = ids[~endpoint]-len(vertices)
            l, r = vertices[left[k]], vertices[right[k]]
            values = cond[~endpoint]
            fraction = ((values-l)*(r-l)).sum(1)/((r-l)**2).sum(1)
            require(((fraction >= -1e-12) & (fraction <= 1+1e-12)).all(), "mix")
            ck.close(values, l+(r-l)*fraction[:, None], "line membership")
            ck.close(gain[mask, 0][~endpoint], saved[mask, 0][~endpoint], "crossing")
    full = (gain[:, 0] >= EPS) & (saved[:, 0] >= EPS)
    both = (gain.min(1) >= EPS) & (saved.min(1) >= EPS)
    ck.exact([[float(r["full"]), float(r["both"])] for r in recs], np.column_stack([full, both]), "veto")
    return np.where(both[:, None], q, base), np.where(full[:, None], q, base)


def plans(grid, tab, predict, records, rep, part, ck):
    base = original(grid, tab)
    kernel, direct, freq = predict(grid, tab)
    proposals = {}
    for estimator, pred in (("kernel", kernel), ("route", direct)):
        data = [take(records, rep=rep, split=part, estimator=estimator, i=i, l=l, b=b) for i, l, b in grid]
        both, single = inspect_local(grid, base, pred, freq, data, ck)
        if estimator == "kernel":
            proposals["LOCAL"] = both
        else:
            proposals.update(SINGLE=single, ROBUST=both)
    return base, {"SAFE": kernel[0], "GLOBAL": direct[0]}, freq[0], proposals


def calibration(grid, plan, hints, diffs, records, rep, ck):
    base, predictions, freq, local = plan
    basis = np.stack([diffs[0]]+[diffs[1]*(hints == u) for u in H], axis=1)
    mu = basis.mean(2)
    centered = basis-mu[:, :, None]
    cov = centered @ centered.transpose(0, 2, 1)/(1023*1024)
    exposure = np.column_stack([np.full(60, 1024)]+[(hints == h).sum(1) for h in H])
    exposure *= np.array(grid)[:, 1, None]
    before = lift(base)
    choices = {}
    for name in MODES[1:]:
        passing = []
        for j in range(130 if name in predictions else 1):
            a = rule(j, grid, predictions[name], freq) if name in predictions else local[name]
            act = lift(a)
            diff = act-before
            d = (diff*mu).sum()/60
            se = np.sqrt(max(0., np.einsum("ij,ijk,ik->", diff, cov, diff)))/60
            units = (exposure*act).sum()
            fee = (exposure*diff).sum()/61440000
            ok = d >= 1.645*se and fee < 0
            archived = take(records, rep=rep, mode=name, j=j, passes=int(ok))
            ck.close([archived[key] for key in ("delta", "se", "fee_delta")], [d, se, fee], name)
            if ok:
                passing.append((units, j))
        choices[name] = min(passing)[1] if passing else -1
    return choices


def outcomes(grid, routes, plan, choices, records, rep, ck):
    base, values, mass, local = plan
    policies = [base]
    for name in MODES[1:]:
        j = choices[name]
        policies.append(base if j < 0 else
                        rule(j, grid, values[name], mass) if name in values else local[name])
    action = np.stack(policies)
    # Integrate posterior signs rather than forming joint world probabilities.
    changes = np.zeros((len(grid), 2, 3))
    for k, x in enumerate(grid):
        for j, h in enumerate(H):
            def direction(t, z):
                return 2*routes[x, t, h, z][1]-1
            post = .8*h
            changes[k, 0, j] = .027*x[0]*post*direction(1, 0)
            if x[2] == 2:
                changes[k, 1, j] = .027*x[0]*sum((1+z*post)*z*direction(2, z)/2 for z in (-1, 1))
    p = action[:, :, 0]
    twice = M*action[:, :, 1:]*p[:, :, None]
    once = p[:, :, None]*M-twice
    second = twice.sum(2)
    s1 = (once*(.7+changes[:, 0])).sum(2)
    s2 = (twice*(.7+changes[:, 1])).sum(2)
    win = .7*(1-p)+s1+s2
    price = np.array(grid)[:, 1]/1000
    bill = price*(p+second)
    expected = np.stack([win, bill, p+second, p, second, price*(s1+2*s2), win-bill], axis=2)
    actual, observed = [], []
    for i, l, b in grid:
        data = [take(records, rep=rep, i=i, l=l, b=b, mode=mode) for mode in MODES]
        observed.append([[float(d[f]) for f in ("first", "q_neg", "q_empty", "q_pos")] for d in data])
        actual.append([[float(d[f]) for f in METRICS] for d in data])
    actual = np.array(actual).transpose(1, 0, 2)
    ck.exact(np.array(observed).transpose(1, 0, 2), action, "all deployed actions")
    ck.close(expected, actual, "enumeration")
    occ = np.stack([lift(act) for act in policies])
    # Use verified stored precision for strict sign classification near zero.
    return actual, np.max(abs(occ-occ[0]), axis=2) <= 1e-12


METRICS = ("success", "cost", "queries", "first", "second", "win_cost", "net")


def recompute(data, inactive, choices, mode):
    base, arm = data[:, 0], data[:, MODES.index(mode)]
    a, s = base[:, :, 0], arm[:, :, 0]
    d = (s-a).reshape(64, 40, -1).mean(2)
    fee = arm[:, :, 1]-base[:, :, 1]
    p, c = (s-a).mean(1), fee.mean(1)
    joint = (p >= 0) & (c < 0)
    before = base[:, :, 5].sum(1)/a.sum(1)
    after = arm[:, :, 5].sum(1)/s.sum(1)
    counter = (a*arm[:, :, 5]/s).sum(1)/a.sum(1)
    values = dict(zip(METRICS, arm.mean(1).T, strict=True))
    values.update(success_delta=p, fee_delta=c, joint=joint,
        fallback=[r.get(mode, 0) == -1 for r in choices], harm=(d < 0).mean(1),
        loss=-d.clip(max=0.).mean(1), worst=d.min(1), harm_01pp=(d <= -.001).mean(1),
        cell_harm=(s < a).mean(1), unchanged=inactive.mean(1), inactive=inactive.all(1),
        material=joint & (-c >= base[:, :, 1].mean(1)/100), win_fee=after, within=counter-before,
        mix=after-counter, fee_added=fee.clip(min=0).mean(1), fee_removed=fee.clip(max=0).mean(1),
        success_down=p < 0, lower_fee=c < 0)
    return {k: np.asarray(v, float) for k, v in values.items()}


def risks(grid, data, tables, split, label, ck):
    a, s = data[:, 0], data[:, MODES.index(label)]
    dc = (s-a).mean(0)
    records = tables["risk"]
    counts = {}
    for group, keys in (("item", [(i, "", "") for i in sorted({x[0] for x in grid})]), ("cell", grid)):
        damaged, joint = 0, 0
        worst = 1.
        for i, l, b in keys:
            ix = [k for k, x in enumerate(grid) if x[0] == i and (not l or x[1:] == (l, b))]
            d, c = dc[ix, :2].mean(0)
            worse, good = int(d < 0), int(d >= 0 and c < 0)
            damaged += worse
            joint += good
            worst = min(worst, d)
            row = take(records, split=split, mode=label, level=group, i=i, l=l, b=b, harm=worse, joint=good)
            ck.close([row[k] for k in ("success_delta", "fee_delta", "auto", "success", "auto_fee", "fee")],
                     [d, c, a[:, ix, 0].mean(), s[:, ix, 0].mean(), a[:, ix, 1].mean(), s[:, ix, 1].mean()],
                     "risk")
        if group == "item":
            counts.update(harmed_items=damaged, joint_items=joint, worst_item=worst)
        else:
            counts.update(harmed_cells=damaged)
    return counts


def analysis(h, tables, grid, data, inactive, choices, ck):
    rng = np.random.default_rng(2026121702)
    index = rng.integers(0, 64, size=(20000, 64))
    bootstrap = np.stack([np.bincount(x, minlength=64) for x in index])/64.
    intervals, damage = {}, {}
    for split, prices in (("seen", [20, 60, 120]), ("unseen", [40, 90])):
        ix = [j for j, g in enumerate(grid) if g[1] in prices]
        cells = [grid[j] for j in ix]
        block = data[:, :, ix]
        calculated = {}
        for m, mode in enumerate(MODES):
            findings = recompute(block, inactive[:, m, ix], choices, mode)
            calculated[mode] = findings
            counts = risks(cells, block, tables, split, mode, ck)
            if split == "seen":
                damage[mode] = counts["harmed_items"]
            for r in range(64):
                rec = take(tables["replicates"], split=split, mode=mode, rep=r)
                ck.close([rec[k] for k in findings], [v[r] for v in findings.values()], "repeat")
            rec = take(tables["summary"], split=split, mode=mode)
            ck.close([rec[k] for k in findings], [v.mean() for v in findings.values()], "summary")
            ck.close([rec[k] for k in counts], list(counts.values()), "risk totals")
            for factor, levels in (("price", prices), ("cap", [1, 2]), ("abs_i", ["low", "high"])):
                for level in levels:
                    use = [j for j, (i, l, b) in enumerate(cells) if
                           {"price": l, "cap": b, "abs_i": "low" if abs(i)<5 else "high"}[factor] == level]
                    obs = take(tables["strata"], split=split, mode=mode, factor=factor, key=level, cells=len(use))
                    ck.close([obs[f] for f in ("success_delta", "fee_delta", "query_delta", "unchanged")],
                             [*(block[:, m, use]-block[:, 0, use]).mean((0, 1))[:3],
                              inactive[:, m, ix][:, use].mean()], "stratum")
        for name in MODES[1:-1]:
            calculated["ROBUST-"+name] = {k: v-calculated[name][k] for k, v in calculated["ROBUST"].items()}
        for name, stats in calculated.items():
            for metric, vec in stats.items():
                row = take(tables["intervals"], split=split, comparison=name, metric=metric)
                # Direct paired resampling for decision metrics, frequency weights elsewhere.
                if split == "seen" and name in ("ROBUST", "ROBUST-SAFE") and metric in (
                        "joint", "success_delta", "fee_delta", "fallback", "harm", "loss"):
                    v = vec[index].mean(1)
                else:
                    v = bootstrap @ vec
                q = np.percentile(v, [1, 2.5, 97.5, 99])
                ck.close([row[f] for f in ("mean", "lo01", "lo025", "hi975", "hi99")],
                         [vec.mean(), *q], "interval")
                if split == "seen":
                    intervals[name, metric] = (vec.mean(), *q)
    require(h["harmed_items"] == damage, "pooled harms")
    checks = [("ROBUST", "success_delta", 2, lambda v: v >= 0),
              ("ROBUST", "fee_delta", 3, lambda v: v < 0),
              ("ROBUST", "joint", 1, lambda v: v > .5),
              ("ROBUST-SAFE", "joint", 1, lambda v: v > 0)]
    checks += [("ROBUST-SAFE", k, 4, lambda v: v < 0) for k in ("fallback", "harm", "loss")]
    points, limits = [], []
    for (name, metric, ix, condition), row in zip(checks, h["checks"], strict=True):
        vals = intervals[name, metric]
        points.append(bool(condition(vals[0])))
        limits.append(bool(condition(vals[ix])))
        ck.close([row["estimate"], row["limit"]], [vals[0], vals[ix]], "decision")
        require(row["metric"] == metric and row["point_pass"] == points[-1]
                and row["bound_pass"] == limits[-1], "gate")
    points.append(damage["ROBUST"] < damage["SAFE"])
    def verdict(p, b):
        return "NOT_MET" if not all(p) else "SUPPORTED" if all(b) else "INSUFFICIENT_EVIDENCE"
    status = dict(H1=verdict(points[:2], limits[:2]), H2=verdict(points[2:], limits[2:]),
                  overall=verdict(points, limits))
    require(all(h[k] == v for k, v in status.items()), "verdict")
    return dict(**status, harmed_items=damage, joint_lower_99=intervals["ROBUST", "joint"][1],
                point_checks=points, uncertainty_checks=limits)


def run(root):
    start = time.process_time()
    rec = json.loads((root/"execution_receipt.json").read_bytes())
    meta = json.loads((root/"provenance.json").read_bytes())
    require(meta["config"]["base"] == BASE and meta["protocol"] == rec["freeze"] == FREEZE
            and meta["execution"] == rec["execution"] == EXEC, "identity")
    fit = list(product([*range(-10, 0, 2), *range(2, 11, 2)], [20, 60, 120], (1, 2)))
    cal = list(product(range(-9, 10, 2), [20, 60, 120], (1, 2)))
    test = list(product([i/4 for i in range(-39, 40, 2)], [20, 60, 120, 40, 90], (1, 2)))
    streams = {name.split(".")[0]: rows(root, name) for name in rec["rows"]}
    ck, totals = Audit(), np.zeros(2)
    choices, models = [], []
    for r in range(64):
        lock = take(streams["locks"], rep=r, actor_id=r+3000)
        totals += training(streams["training"], r, lock, ck)
        tab = load_routes(streams["routes"], r, "fit", fit)
        halves, _, _ = reconstruct(fit, tab, streams["frequencies"], lock, r, "fit", ck)
        predict = estimators(fit, tab, halves)
        models.append(predict)
        tab = load_routes(streams["routes"], r, "cal", cal)
        _, hints, diffs = reconstruct(cal, tab, streams["frequencies"], lock, r, "cal", ck)
        plan = plans(cal, tab, predict, streams["local"], r, "cal", ck)
        selection = calibration(cal, plan, hints, diffs, streams["candidates"], r, ck)
        require(all(selection[k] == int(lock[k]) for k in selection), "selection")
        choices.append(selection)
    ck.exact(totals, [rec["actor_queries"], rec["actor_training_fee_units"]], "training totals")
    ck.exact([rec[k] for k in ("actor_trials", "paired_worlds", "paired_terminal_feedback",
             "paired_queries", "paired_fee_units")],
             [64*512*720, 128*60*1024, 128*150*1024, 128*120*1024, 128*1024*10*4*200], "budget")
    scores, inactive = [], []
    for r in range(64):
        tab = load_routes(streams["routes"], r, "test", test)
        plan = plans(test, tab, models[r], streams["local"], r, "test", ck)
        y, same = outcomes(test, tab, plan, choices[r], streams["test"], r, ck)
        scores.append(y)
        inactive.append(same)
    result = analysis(rec["primary"], streams, test, np.stack(scores), np.stack(inactive), choices, ck)
    require(all(next(stream, None) is None for stream in streams.values()), "extra rows")
    return dict(status="PASS", execution=EXEC, checks=ck.count, max_scaled_difference=ck.largest,
                calibration_candidates=16832, paired_worlds=7864320, deployed_rows=153600,
                local_duals=58880, cpu_seconds=time.process_time()-start,
                scope="Reconstructed paired feedback, model fits, selection, local primal/dual, "
                      "deployed probabilities, metrics and bootstrap. Archived actor is an input. "
                      "No independent rewrite of neural optimization.", **result)


if __name__ == "__main__":
    root, output = map(Path, sys.argv[1:])
    findings = run(root)
    with output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(findings, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(findings))
