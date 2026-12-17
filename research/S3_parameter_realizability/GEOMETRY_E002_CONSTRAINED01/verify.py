"""Independent numerical auditor. Reads only exported records. No study imports."""
import csv
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import linprog

H = (-1, 0, 1)
M = np.array([.25, .5, .25])
MODES = ("AUTO", "UNIT", "POINT", "SAFE", "POOLED", "FLAT", "STOP")
METRICS = ("success", "cost", "queries", "first", "second", "win_cost", "net")
BASE = "b5460bfaea9bb19477cfb6aeb0a044f45f81ce57"
FREEZE = "098fcf30b98b1aafd0772746ed2cd1b874a7beee"
EXEC = "19ca29c3ac1e2b93b2dc6d2ab20ae4df879c73dd"


def require(ok, key):
    if not ok:
        raise ValueError(key)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Audit:
    def __init__(self):
        self.count = 0
        self.largest = 0.

    def close(self, a, b, field):
        a, b = np.asarray(a, float), np.asarray(b, float)
        require(a.shape == b.shape, field)
        gap = np.max(abs(a-b)/(1.+abs(b)))
        require(gap <= 1e-8, (field, gap))
        self.largest = max(self.largest, float(gap))
        self.count += a.size

    def exact(self, a, b, field):
        require(np.array_equal(a, b), field)
        self.count += np.size(a)


def rows(root, name):
    f = root/name
    with (gzip.open if name.endswith(".gz") else open)(f, "rt", encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def take(it, **keys):
    row = next(it)
    require(all(row[k] == str(v) for k, v in keys.items()), keys)
    return row


def load_routes(it, r, part, cells):
    tab = {}
    for x in cells:
        states = [(0, 0, 0)] + [(1, u, 0) for u in H]
        if x[2] == 2:
            states += [(2, u, z) for u in H for z in (-1, 1)]
        for t, h, z in states:
            d = take(it, rep=r, split=part, i=x[0], l=x[1], b=x[2], t=t, h=h, observed=z)
            ask, left = float(d["ask"]), float(d["left_if_stop"])
            require(0 <= left <= 1 and 0 <= ask <= 1 and (t < x[2] or ask == 0), "actions")
            tab[x, t, h, z] = ask, left
    return tab


def training(it, r, lock, ck):
    init = np.random.default_rng([20261216, 2000+r, 0])
    raw = b""
    for a, b in [(6, 32), (32, 3)]:
        scale = (6/(a+b))**.5
        raw += init.uniform(-scale, scale, (a, b)).astype("<f8").tobytes() + bytes(8*b)
    require(sha(raw) == lock["initial"] and int(lock["actor_id"]) == r+2000, "init")
    rng = np.random.default_rng([20261217, 2000+r, 1])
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
    rng = np.random.default_rng([20261217, 2000+r, 4 if part == "fit" else 5])
    raw = rng.random((60, 1024, 4))
    require(sha(raw.astype("<f8").tobytes()) == lock[part+"_draw"], "stream")
    u, v, w, coin = raw.transpose(2, 0, 1)
    z = 2*(u >= .5).astype(int)-1
    hint = z*((v >= .5).astype(int)-2*(v >= .95).astype(int))
    y = np.zeros((3, 60, 1024))
    grids = []
    for k, (i, l, b) in enumerate(cells):
        x = (i, l, b)
        for depth in range(b+1):
            table = np.array([[routes[x, depth, h if depth else 0, sign if depth == 2 else 0][1]
                               for sign in (-1, 1)] for h in H])
            p = table[hint[k]+1, (z[k]+1)//2]
            sign = 2*(w[k] < p).astype(int)-1
            y[depth, k] = coin[k]*1000 < 700+27*i*z[k]*sign
        enc = (hint[k]+1)*8 + (np.array([1, 2, 4]) @ y[:, k]).astype(int)
        f = take(it, rep=r, split=part, i=i, l=l, b=b)
        counts = np.array([int(f[f"n{a}"]) for a in range(24)])
        ck.exact(counts, np.bincount(enc, minlength=24), "paired worlds")
        grids.append(counts.reshape(3, 8))
    return np.stack(grids), hint, np.diff(y, axis=0)


def refit(cells, counts):
    """Different node order, explicit RBF and Cholesky instead of the study solver."""
    order = sorted(range(0, 60, 2), key=lambda i: cells[i][1::-1])
    group = counts[order]
    pair = counts[np.array(order)+1]
    first = np.array([((j>>1)&1)-(j&1) for j in range(8)])
    second = np.array([(j>>2)-((j>>1)&1) for j in range(8)])
    targets = np.column_stack([(c @ first).sum(1)/1024 for c in (group, pair)]
                              + [(pair @ second)/pair.sum(2)])
    x = np.array([cells[i][:2] for i in order]) / [2.5, 60]
    def gram(query):
        u = np.array(query)[:, :2] / [2.5, 60]
        return np.exp(-.5*np.sum(np.square(u[:, None]-x), axis=2))
    ch = np.linalg.cholesky(gram([cells[i] for i in order])+.08*np.identity(30))
    theta = np.linalg.solve(ch.T, np.linalg.solve(ch, targets))
    def predict(query):
        raw = gram(query) @ theta
        return np.array([[row[b-1], *(row[2:] if b == 2 else [0.]*3)]
                         for row, (_, _, b) in zip(raw, query, strict=True)])
    return predict, counts.sum((0, 2))/61440


def original(cells, tab):
    return np.array([[tab[x, 0, 0, 0][0], *(tab[x, 1, h, 0][0] for h in H)] for x in cells])


def rule(j, grid, pred, freq):
    if j == 129:
        return np.zeros((len(grid), 4))
    charge = np.asarray(grid)[:, 1]*j/8000
    take = (pred[:, 1:] > charge[:, None]) & (np.asarray(grid)[:, 2:3] == 2)
    reward = pred[:, 0] + np.sum(take*pred[:, 1:]*freq, axis=1)
    bill = charge*(1 + np.sum(take*freq, axis=1))
    return np.column_stack([reward > bill, take]).astype(float)


def selection(cells, routes, values, freq, hints, diffs, it, r, ck):
    # Directly integrate over the observed draws, without using encoded frequencies.
    before = original(cells, routes)
    def lifted(policy):
        return np.column_stack((policy[:, 0], policy[:, 0, None]*policy[:, 1:]))
    basis = np.stack([diffs[0]] + [diffs[1]*(hints == u) for u in H], axis=1)
    mu = basis.mean(2)
    centered = basis-mu[:, :, None]
    cov = centered @ centered.transpose(0, 2, 1) / (1023*1024)
    exposure = np.column_stack([np.full(60, 1024)] + [(hints == h).sum(1) for h in H])
    exposure *= np.array(cells)[:, 1, None]
    baseline = lifted(before)
    candidates = {"SAFE": [], "POINT": []}
    for j in range(130):
        act = lifted(rule(j, cells, values, freq))
        diff = act-baseline
        d = (diff*mu).sum()/60
        se = np.sqrt(max(0., np.einsum("ij,ijk,ik->", diff, cov, diff)))/60
        units = int((exposure*act).sum())
        fee = (units-(exposure*baseline).sum())/61440000
        ok, extra = fee < 0 and d >= 0, fee < 0 and d >= 1.645*se
        row = take(it, rep=r, j=j, point_ok=int(ok), safe_ok=int(extra))
        ck.close([row[k] for k in ("delta", "se", "fee_delta")], [d, se, fee], "candidate")
        if ok:
            candidates["POINT"].append((units, j))
        if extra:
            candidates["SAFE"].append((units, j))
    return {k: min(v)[1] if v else -1 for k, v in candidates.items()}


def test_tree(cells, tab, pred, freq, choices, pred_it, test_it, r, ck):
    base = original(cells, tab)
    point, safe = [base if choices[name] < 0 else rule(choices[name], cells, pred, freq)
                   for name in ("POINT", "SAFE")]
    flat = safe.copy()
    flat[:, 1:] = (safe[:, 1:] @ M)[:, None]
    pooled = flat.copy()
    for pair in {g[1:] for g in cells}:
        idx = [j for j, g in enumerate(cells) if g[1:] == pair]
        p = flat[idx, 0].sum()
        joint = flat[idx, 0]*flat[idx, 1]
        pooled[idx, 0] = p/len(idx)
        # Also match the archived ratio-of-means rounding, for exact action checks.
        q = joint.mean()/pooled[idx[0], 0] if p > 0 else 0.
        ck.close(q, (flat[idx, 0] @ flat[idx, 1])/p if p else 0., "pooled ratio of sums")
        pooled[idx, 1:] = q
    action = np.stack([base, rule(8, cells, pred, freq), point, safe, pooled, flat, np.zeros_like(base)])
    # Posterior E[z | h] = 0.8 h. The second query observes z exactly.
    after = np.zeros((len(cells), 2, 3))
    for k, x in enumerate(cells):
        info = dict(rep=r, i=x[0], l=x[1], b=x[2])
        rec = take(pred_it, **info)
        ck.close([rec[f] for f in ("a", "b_neg", "b_empty", "b_pos")], pred[k], "test fit")
        for j, h in enumerate(H):
            def sign(t, z):
                return 2*tab[x, t, h, z][1]-1
            post = .8*h
            after[k, 0, j] = .027*x[0]*post*sign(1, 0)
            if x[2] == 2:
                after[k, 1, j] = .027*x[0]*sum((1+z*post)*z*sign(2, z)/2 for z in (-1, 1))
    cost = np.asarray(cells)[:, 1]/1000
    p = action[:, :, 0]
    again = M*action[:, :, 1:]*p[:, :, None]
    once = p[:, :, None]*M-again
    twice = again.sum(2)
    s1 = (once*(.7+after[:, 0])).sum(2)
    s2 = (again*(.7+after[:, 1])).sum(2)
    success = .7*(1-p)+s1+s2
    fee = cost*(p+twice)
    outcomes = np.stack([success, fee, p+twice, p, twice, cost*(s1+2*s2), success-fee], axis=2)
    for k, x in enumerate(cells):
        for m, label in enumerate(MODES):
            row = take(test_it, rep=r, i=x[0], l=x[1], b=x[2], mode=label)
            ck.exact([float(row[f]) for f in ("first", "q_neg", "q_empty", "q_pos")],
                     action[m, k], "deployed actions")
            ck.close([row[f] for f in METRICS], outcomes[m, k], "test outcomes")
    return outcomes, after


def lower_bound(cells, after, baseline):
    # An independent occupancy LP with p and three joint query rates per cell.
    n = len(cells)
    reward = np.column_stack([after[:, 0] @ M, (after[:, 1]-after[:, 0])*M]).ravel()
    fee = (np.array(cells)[:, 1, None]*np.array([1., .25, .5, .25])/1000).ravel()
    mat = np.zeros((1+3*n, 4*n))
    mat[0] = -reward
    i = np.arange(3*n)
    mat[1+i, i//3*4] = -1.
    mat[1+i, i//3*4+1+i%3] = 1.
    limits = [(0., 1. if j == 0 or x[2] == 2 else 0.) for x in cells for j in range(4)]
    rhs = np.zeros(1+3*n)
    rhs[0] = (.7-baseline)*n
    solution = linprog(fee, A_ub=mat, b_ub=rhs, bounds=limits, method="highs",
                       options={"primal_feasibility_tolerance": 1e-10,
                                "dual_feasibility_tolerance": 1e-10})
    require(solution.success and (mat @ solution.x-rhs).max() < 1e-8, "LP")
    return solution.fun/n


def aggregate(data, records, cells, truth, decisions, ck):
    boot = np.random.default_rng(2026121701).integers(0, 64, size=(20000, 64))
    weights = np.array([np.bincount(row, minlength=64) for row in boot])/64.
    result = {}
    for split, prices in (("seen", [20, 60, 120]), ("unseen", [40, 90])):
        ix = [k for k, x in enumerate(cells) if x[1] in prices]
        grid = [cells[k] for k in ix]
        scores = data[:, :, ix]
        a, s = scores[:, 0], scores[:, 3]
        av = scores.mean(2)
        for m, mode in enumerate(MODES):
            for r in range(64):
                d = take(records["replicates"], split=split, mode=mode, rep=r)
                ck.close([d[k] for k in METRICS], av[r, m], "replicate")
            d = take(records["summary"], split=split, mode=mode)
            ck.close([d[k] for k in METRICS], av[:, m].mean(0), "summary")
        for m, ref in [(j, 0) for j in range(1, 7)]+[(3, 5), (5, 4), (3, 4), (3, 2)]:
            main = split == "seen" and (m, ref) == (3, 0)
            row = take(records["contrasts"], split=split, primary=int(main),
                       comparison=MODES[m]+"-"+MODES[ref])
            diff = av[:, m]-av[:, ref]
            center = diff.mean(0)
            low, high = np.percentile(weights @ diff, [2.5, 97.5], axis=0)
            for suffix, values in zip(("", "_lo", "_hi"), (center, low, high), strict=True):
                ck.close([row[k+suffix] for k in METRICS], values, "bootstrap")
            if main:
                verdict = "NOT_MET"
                if center[0] >= 0 and center[1] < 0:
                    verdict = "SUPPORTED" if low[0] >= 0 and high[1] < 0 else "INSUFFICIENT_EVIDENCE"
                result["primary"] = verdict
                result["success_delta"] = [low[0], center[0], high[0]]
                result["cost_delta"] = [low[1], center[1], high[1]]
                require(row["verdict"] == verdict, "gate")
            else:
                require(row["verdict"] == "DESCRIPTIVE", "secondary")
        for r in range(64):
            d = take(records["account"], split=split, rep=r, choice=decisions[r])
            bound = lower_bound(grid, truth[r, ix], av[r, 0, 0])
            da = av[r, 3]-av[r, 0]
            dc = s[r, :, 1]-a[r, :, 1]
            pre, post = [t[r, :, 5].sum()/t[r, :, 0].sum() for t in (a, s)]
            counter = np.average(s[r, :, 5]/s[r, :, 0], weights=a[r, :, 0])
            ck.close([d[k] for k in ("delta", "fee_delta", "oracle_min", "auto_minus_floor",
                     "safe_minus_floor", "added", "removed", "before_win_fee", "after_win_fee",
                     "within", "mix")], [*da[:2], bound, av[r, 0, 1]-bound, av[r, 3, 1]-bound,
                     dc.clip(min=0).mean(), dc.clip(max=0).mean(), pre, post, counter-pre, post-counter],
                     "account and lower bound")
            ck.exact([int(d[k]) for k in ("meets_success", "joint")],
                     [da[0] >= 0, da[0] >= 0 and da[1] < 0], "repeat signs")
        harm = {}
        for level, keys in (("item", [(i, "", "") for i in sorted(set(x[0] for x in grid))]),
                            ("cell", grid)):
            lost = 0
            for i, l, b in keys:
                columns = [j for j, x in enumerate(grid) if x[0] == i and (l == "" or x[1:] == (l, b))]
                u, v = [t[:, columns].mean((0, 1)) for t in (a, s)]
                lost += int(v[0] < u[0])
                d = take(records["risk"], split=split, level=level, i=i, l=l, b=b,
                         harm=int(v[0] < u[0]), joint=int(v[0] >= u[0] and v[1] < u[1]))
                ck.close([d[k] for k in ("auto", "safe", "auto_fee", "safe_fee", "delta", "fee_delta",
                         "query_delta")], [u[0], v[0], u[1], v[1], *(v-u)[:3]], level)
            harm[level] = lost
        for factor, choices in [("price", prices), ("cap", [1, 2]), ("abs_i", ["low", "high"])]:
            for choice in choices:
                indices = [t for t, (i, l, b) in enumerate(grid)
                           if {"price": l, "cap": b, "abs_i": "low" if abs(i) < 5 else "high"}[factor] == choice]
                for m, label in enumerate(MODES):
                    row = take(records["strata"], split=split, factor=factor, key=choice, mode=label, n=len(indices))
                    ck.close([row[k] for k in METRICS], scores[:, m, indices].mean((0, 1)), "stratum")
        delta = av[:, 3]-av[:, 0]
        result[split] = dict(harms=harm, joint=int(np.sum((delta[:, 0] >= 0) & (delta[:, 1] < 0))),
                             lower_fee=int(sum(delta[:, 1] < 0)), success_down=int(sum(delta[:, 0] < 0)))
    return result


def verify(root):
    start = time.process_time()
    read = lambda name: json.loads((root/name).read_bytes())
    meta = read("provenance.json")
    receipt = read("execution_receipt.json")
    require(meta["config"]["base"] == BASE and meta["protocol"] == receipt["freeze"] == FREEZE
            and meta["execution"] == receipt["execution"] == EXEC, "commits")
    fit = list(product([*range(-10, 0, 2), *range(2, 11, 2)], [20, 60, 120], (1, 2)))
    cal = list(product(range(-9, 10, 2), [20, 60, 120], (1, 2)))
    test = list(product(np.arange(-9.5, 10.), [20, 60, 120, 40, 90], (1, 2)))
    tables = {name.split(".")[0]: rows(root, name) for name in receipt["rows"]}
    totals, ck = np.zeros(2), Audit()
    data, truth, decisions, frozen = [], [], [], []
    for r in range(64):
        lock = take(tables["locks"], rep=r, actor_id=2000+r)
        totals += training(tables["training"], r, lock, ck)
        routes = load_routes(tables["routes"], r, "fit", fit)
        hist, _, _ = reconstruct(fit, routes, tables["frequencies"], lock, r, "fit", ck)
        predict, freq = refit(fit, hist)
        routes = load_routes(tables["routes"], r, "cal", cal)
        _, hints, diffs = reconstruct(cal, routes, tables["frequencies"], lock, r, "cal", ck)
        choice = selection(cal, routes, predict(cal), freq, hints, diffs, tables["candidates"], r, ck)
        require(all(int(lock[k]) == choice[k] for k in choice), "deployment choice")
        decisions.append(choice["SAFE"])
        frozen.append((predict, freq, choice))
    # The archive seals every training and calibration split before opening test routes.
    for r, (predict, freq, choice) in enumerate(frozen):
        routes = load_routes(tables["routes"], r, "test", test)
        y, t = test_tree(test, routes, predict(test), freq, choice, tables["predictions"], tables["test"], r, ck)
        data.append(y)
        truth.append(t)
    ck.exact(totals, [receipt["actor_queries"], receipt["actor_training_fee_units"]], "training totals")
    ck.exact([receipt[k] for k in ("actor_trials", "paired_worlds", "paired_terminal_feedback",
             "paired_queries", "paired_fee_units")],
             [64*512*720, 128*60*1024, 128*150*1024, 128*120*1024, 128*1024*10*4*200], "effort")
    findings = aggregate(np.stack(data), tables, test, np.stack(truth), decisions, ck)
    require(all(next(it, None) is None for it in tables.values()), "extra record")
    require(receipt["primary"]["verdict"] == findings["primary"], "primary")
    return dict(status="PASS", execution=EXEC, checks=ck.count, max_scaled_difference=ck.largest,
                calibration_candidates=8320, paired_worlds=7864320, deployed_rows=89600, independent_LPs=128,
                auto_fallback=decisions.count(-1), cpu_seconds=time.process_time()-start,
                scope="Reconstruct interventions, calibration, policies, exact outcomes, LP bounds and bootstrap. "
                      "Actor routes are inputs. Training hashes and counts checked, no optimizer rewrite.",
                **findings)


if __name__ == "__main__":
    root, output = map(Path, sys.argv[1:])
    result = verify(root)
    with output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result))
