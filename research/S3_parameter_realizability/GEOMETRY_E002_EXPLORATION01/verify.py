"""Reconstruct EXPLORATION01 results from the archive, without importing any runner code."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import product
import json
from math import exp, isfinite, sqrt
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

BASE = "31c9f53d1da727745428190b697b7baa6f416bce"
FREEZE = "891e295e6fcdb88462839f81f968c2be63710e5d"
EXEC = "dd955f633d15aeb8bd2de32d98afbc064a9850a8"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/"
ARMS = ("BASE", "EARLY", "SPREAD")
MODES = ("AUTO", "VALUE")
PRICES = {"seen": (20, 60, 120), "unseen": (40, 90)}
TRAIN = list(product([-10, -8, -6, -4, -2, 2, 4, 6, 8, 10], PRICES["seen"], (1, 2)))
HELD = list(product(range(-9, 10, 2), (20, 60, 120, 40, 90), (1, 2)))
H = (-1, 0, 1)
METRICS = ("success cost queries net first second ask_gain root_loss empty informative "
           "flat_net timing value_calls").split()
COUNTS = {"receipts.csv": 96, "training.csv.gz": 49152, "interventions.csv.gz": 14400,
          "policies.csv.gz": 67200, "decisions.csv.gz": 24000, "deployments.csv.gz": 19200,
          "effects.csv.gz": 9600, "calibration.csv": 36, "contrasts.csv": 14,
          "replicates.csv": 384, "summary.csv": 12, "risk.csv": 360}
CHECKS, ERRORS = Counter(), defaultdict(float)


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def compare(group, row, **fields):
    for key, expected in fields.items():
        where = (group, key, row[key], expected)
        if isinstance(expected, (float, np.floating)):
            err = abs(expected - float(row[key])) / (1 + abs(expected))
            require(err <= 1e-8, where)
            ERRORS[group] = max(ERRORS[group], float(err))
        else:
            require(row[key] == str(expected), where)
        CHECKS[group] += 1


def rows(root, filename):
    path = root / filename
    with (gzip.open(path, "rt", encoding="utf8") if filename.endswith(".gz")
          else path.open(encoding="utf8")) as f:
        n = 0
        for row in csv.DictReader(f):
            n += 1
            yield row
        require(n == COUNTS[filename], (filename, n))


def tag(row):
    return row["arm"], int(row["rep"])


def cell(row):
    return tuple(int(row[k]) for k in ("i", "l", "b"))


def groupby(root, filename):
    g = defaultdict(list)
    for row in rows(root, filename):
        g[tag(row)].append(row)
    require(set(g) == set(product(ARMS, range(32))), filename)
    return g


def digest(content):
    return hashlib.sha256(content).hexdigest()


def provenance(root):
    git = lambda *args: subprocess.check_output(["git", *args])
    p = json.loads((root / "provenance.json").read_bytes())
    require(git("rev-parse", EXEC + "^", EXEC + "^^").decode().split() == [FREEZE, BASE], "lineage")
    require((p["protocol"], p["execution"], p["config"]["base"]) == (FREEZE, EXEC, BASE), "identity")
    for filename in ("PROTOCOL.md", "design.json"):
        f = SRC + filename
        data = git("show", FREEZE + ":" + f)
        require(digest(data) == p["sha256"][f] and git("show", EXEC + ":" + f) == data, filename)
    require(p["config"] == json.loads(data), "config")
    receipt = json.loads((root / "execution_receipt.json").read_bytes())
    require(receipt["rows"] == COUNTS and receipt["execution"] == EXEC and receipt["freeze"] == FREEZE,
            "denominators")
    require(receipt["samples"] == 35389440 and receipt["valuation"] == 8847360, "sample sizes")
    require(receipt["run"] == "e002-exploration01-001", "run")
    return receipt


def flow(r, k):
    return np.random.default_rng([20261217, 1000 + r, k])


def initial(r):
    rng = np.random.default_rng([20261216, 1000 + r, 0])
    x = []
    for n, m in ((6, 32), (32, 3)):
        radius = sqrt(6 / (m + n))
        x.append(rng.uniform(-radius, radius, (n, m)))
        x.append(np.zeros(m))
    return x


def first_batch(theta, arm, draws):
    """Independent active-mask simulator for the first batch of every fit."""
    i, l, b = np.repeat(TRAIN, 12, axis=0).T
    sign = 2 * (draws[:, 0] >= .5).astype(int) - 1
    hint = np.select([draws[:, 1] >= .95, draws[:, 1] >= .50], [-sign, sign], default=0)
    forced = (np.arange(720) % 12) < {"BASE": 0, "SPREAD": 1, "EARLY": 4}[arm]
    stop = np.full(720, 2)
    depth = np.zeros(720, dtype=int)
    for k in range(3):
        active = stop == 2
        depth[active] = k
        x = np.stack([i / 10, (l - 70) / 50, b * 2 - 3, np.full(720, k - 1),
                      hint * (k > 0), sign * (k > 1)], axis=1)
        raw = np.exp(np.tanh(x @ theta[0]) @ theta[2])
        raw[:, 2] *= b > k
        choices = .7 * raw / raw.sum(1, keepdims=True) + .3 / (2 + (b[:, None] > k))
        actions = (np.cumsum(choices[:, :2], axis=1) <= draws[:, [k + 2]]).sum(1)
        if k == 0:
            actions[forced] = 2
        stop[active] = actions[active]
    wins = draws[:, 5] < (.70 + .027 * i * sign * (1 - 2 * stop))
    return dict(left=int((stop == 0).sum()), wins=int(wins.sum()), second=int((depth == 2).sum()),
                second_after_forced=int((depth[forced] == 2).sum()), cost_units=int(l @ depth),
                voluntary=int((depth[~forced] > 0).sum()))


def traces(root):
    counts = groupby(root, "training.csv.gz")
    headers = groupby(root, "receipts.csv")
    queries = 0
    for r in range(32):
        rng = flow(r, 1)
        h = hashlib.sha256()
        for block in range(8):
            draw = rng.random((64, 720, 6))
            h.update(draw.astype("<f8").tobytes())
            if block == 0:
                start = draw[0].copy()
        theta = initial(r)
        init_hash = digest(b"".join(v.astype("<f8").tobytes() for v in theta))
        h1 = digest(flow(r, 2).random(30 * 1024 * 4).astype("<f8").tobytes())
        h0 = digest(flow(r, 3).random(60 * 1024 * 4).astype("<f8").tobytes())
        for arm in ARMS:
            head, = headers[arm, r]
            compare("streams", head, initial=init_hash, draw=h.hexdigest(), draw_t0=h0, draw_t1=h1)
            steps = counts[arm, r]
            compare("initial_batch", steps[0], **first_batch(theta, arm, start))
            for step, rec in zip(range(1, 513), steps, strict=True):
                f = 60 if arm == "SPREAD" else (240 if arm == "EARLY" and step <= 128 else 0)
                y, v, s, sf, cost = (int(rec[k]) for k in ("wins", "voluntary", "second",
                                                           "second_after_forced", "cost_units"))
                require(0 <= y <= 720 and 0 <= v <= 720-f and 0 <= sf <= f // 2 and
                        sf <= s <= min(360, sf + v) and 20*(f+v+s) <= cost <= 120*(f+v+s), "counts")
                compare("training", rec, n=720, step=step, forced=f, forced_units=f * 200 // 3,
                        eps=.04 + .26 * (512-step)/511, net=y/720-cost/720000)
                queries += f + v + s
    return queries


def rebuild_value(data):
    grouped = defaultdict(dict)
    queries = 0
    sizes = defaultdict(lambda: [0, 0])
    for row in data:
        i, l, b = cell(row)
        t, h, ns, na, ws, wa, extra = [int(row[k]) for k in (
            "t", "h", "stop_n", "ask_n", "stop_wins", "ask_wins", "extra")]
        require(0 <= ws <= ns and 0 <= wa <= na and 0 < min(ns, na) and 0 <= extra <= na,
                "value counts")
        require(not extra or (not t and b == 2), "impossible extra")
        sizes[i, l, b, t][0] += ns
        sizes[i, l, b, t][1] += na
        if t:
            compare("interventions", row, t=1, b=2)
        n = t * (ns + na) + na + extra
        queries += n
        y = wa/na - ws/ns - extra/na * (l/1000)
        compare("interventions", row, gross=y, cost_units=n*l)
        grouped[t, b, h][i, l] = y
    require(len(data) == 150 and len(grouped) == 5 and len(sizes) == 90
            and all(v == [512, 512] for v in sizes.values()), "allocation")

    # Rebuild the 5 fits in price-major order via Cholesky, scalar distances.
    values = {}
    for (t, b, h), y in grouped.items():
        def features(i, l):
            return [exp(-.08*(i-x)**2 - (l-p)**2/7200) for x, p in nodes]
        nodes = sorted(y, key=lambda x: x[::-1])
        require(set(nodes) == {(i, l) for i, l, _ in TRAIN}, "source nodes")
        lower = np.linalg.cholesky(np.array([features(*s) for s in nodes]) + .08 * np.eye(30))
        weights = np.linalg.solve(lower.T, np.linalg.solve(lower, [y[s] for s in nodes]))
        for i, l, cap in HELD:
            if cap == b:
                values[i, l, b, t, h] = float(np.dot(weights, features(i, l))) - l / 1000
    return values, queries



def check_cell(x, pol, reg, hist, outcomes, delta):
    """Use posterior signed margin instead of joint terminal probabilities."""
    i, l, b = x
    fee, d = l / 1000, 27 * i / 1000
    first = [pol[0, 0, 0][0], int(reg[x + (0, 0)] > 0)]
    margins = np.zeros(3)
    q = np.zeros((2, 3))
    improvements = np.zeros(3)
    weights = np.array([.25, .5, .25])
    for n, h in enumerate(H):
        auto, left = pol[1, h, 0]
        margins[n] = d * (.8 * h) * (2 * left - 1)
        if b == 2:
            posterior = .5 + .4 * h
            final = d * (posterior * (2 * pol[2, h, 1][1] - 1) -
                         (1 - posterior) * (2 * pol[2, h, -1][1] - 1))
            improvements[n] = final - margins[n] - fee
            q[:, n] = auto, reg[x + (1, h)] > 0
    gains = (margins + q * improvements) @ weights - fee
    result = {}
    for m, mode in enumerate(MODES):
        p = first[m]
        avg = float(q[m] @ weights)
        net = .7 + p * gains[m]
        cost = p * (1 + avg) * fee
        timing = p * ((q[m] - avg) * improvements @ weights)
        result[mode] = vals = dict(first=p, second=p * avg, queries=p * (1 + avg), cost=cost,
            success=net + cost, net=net, ask_gain=gains[m], root_loss=max(0., gains[m])-p*gains[m],
            empty=q[m, 1], informative=(q[m, 0]+q[m, 2]) / 2, timing=timing, flat_net=net-timing,
            value_calls=int(m > 0) * (1 + p * (b-1)))
        compare("deployment", outcomes[mode], **{k: float(v) for k, v in vals.items()})
    changes = {k: result["VALUE"][k]-result["AUTO"][k] for k in ("success", "cost", "queries", "net")}
    changes["root_effect"] = (first[1]-first[0]) * gains[1]
    changes["later_effect"] = first[0] * (gains[1]-gains[0])
    compare("effect", delta, **changes)

    for t, h in [(0, 0)] + ([(1, z) for z in H] if b == 2 else []):
        row = hist[t, h]
        pred = reg[x + (t, h)]
        follow = improvements[h+1] if t else gains[1]
        native = improvements[h+1] if t else gains[0]
        prob = q[0, h+1] if t else first[0]
        chosen = int(pred > 0)
        mass = weights[h+1] if t else 1.
        compare("decision", row, predicted=pred, stop=.7 + (margins[h+1] if t else 0.),
                gain=follow, auto_gain=native, auto=prob, value=chosen, weight=mass,
                reach_auto=mass * first[0] if t else 1., reach_value=mass * first[1] if t else 1.,
                error=pred-follow, wrong=int(chosen != (follow > 0)), loss=max(0., follow)-chosen*follow,
                auto_loss=max(0., native)-prob*native, disagree=abs(chosen-prob))
    return result


def reconstruct(root):
    mc = groupby(root, "interventions.csv.gz")
    pi = groupby(root, "policies.csv.gz")
    effects = groupby(root, "effects.csv.gz")
    hist = groupby(root, "decisions.csv.gz")
    dep = groupby(root, "deployments.csv.gz")
    grouped = defaultdict(list)
    queries = 0
    for pair in product(ARMS, range(32)):
        v, count = rebuild_value(mc.pop(pair))
        queries += count
        states, decisions, outcomes = defaultdict(dict), defaultdict(dict), defaultdict(dict)
        for r in pi.pop(pair):
            k = cell(r)
            t, h, z = [int(r[f]) for f in ("t", "h", "z_seen")]
            ask, left = float(r["ask"]), float(r["stop_left"])
            require(0 <= ask <= 1 and 0 <= left <= 1 and (t < k[2] or ask == 0), "illegal action")
            states[k][t, h, z] = ask, left
        for r in hist[pair]:
            decisions[cell(r)][int(r["t"]), int(r["h"])] = r
        for r in dep.pop(pair):
            outcomes[cell(r)][r["mode"]] = r
        diffs = {cell(r): r for r in effects[pair]}
        for k in HELD:
            result = check_cell(k, states[k], v, decisions[k], outcomes[k], diffs[k])
            sub = "seen" if k[1] in PRICES["seen"] else "unseen"
            for mode in MODES:
                grouped[pair[0], mode, sub, pair[1]].append([result[mode][f] for f in METRICS])
    return grouped, hist, effects, queries


def summarize(root, grouped):
    aggregated = {}
    seeds = {(r["arm"], r["mode"], r["subset"], int(r["rep"])): r
             for r in rows(root, "replicates.csv")}
    for r in rows(root, "summary.csv"):
        key = r["arm"], r["mode"], r["subset"]
        vals = []
        positive = 0
        for rep in range(32):
            samples = np.array(grouped.pop((*key, rep)))
            m = samples.mean(0)
            ok = int(sum(samples[:, METRICS.index("ask_gain")] > 0))
            positive += ok
            compare("replicates", seeds.pop((*key, rep)), n=len(samples), positive_ask=ok,
                    **dict(zip(METRICS, m)))
            vals.append(m)
        aggregated[key] = panel = np.array(vals)
        compare("summary", r, n=32 * len(samples), rare_repeats=int(sum(panel[:, 4] < .001)),
                positive_ask=positive, **dict(zip(METRICS, panel.mean(0))))
    require(not seeds and not grouped and len(aggregated) == 12, "summary grid")
    return aggregated


def compare_intervals(root, aggregated):
    draws = np.random.default_rng(20261219).integers(32, size=640000).reshape(-1, 32)
    freq = np.stack([np.bincount(v, minlength=32) for v in draws]) / 32
    found, primary = set(), None
    expected = {(a, "VALUE", a, "AUTO", s) for a in ARMS for s in PRICES}
    expected.update(("EARLY", m, a, m, s) for m, a, s in product(MODES, ["BASE", "SPREAD"], PRICES))
    for r in rows(root, "contrasts.csv"):
        key = a, m, ref, c, sub = tuple(r[k] for k in ("arm", "mode", "reference", "control", "subset"))
        found.add(key)
        d = aggregated[a, m, sub] - aggregated[ref, c, sub]
        sorted_draws = np.sort(freq @ d, axis=0)
        lo = .025 * sorted_draws[499] + .975 * sorted_draws[500]
        hi = .975 * sorted_draws[19499] + .025 * sorted_draws[19500]
        mean = d.mean(0)
        for j, field in enumerate(METRICS):
            compare("bootstrap", r, **{field: mean[j], field + "_lo": lo[j], field + "_hi": hi[j]})
        main = key == ("EARLY", "VALUE", "EARLY", "AUTO", "seen")
        status = "DESCRIPTIVE"
        if main:
            status = "NOT_MET" if mean[0] < 0 or mean[1] >= 0 else (
                "SUPPORTED" if lo[0] >= 0 and hi[1] < 0 else "INSUFFICIENT_EVIDENCE")
            primary = dict(success=mean[0], success_lower=lo[0], cost=mean[1], cost_upper=hi[1],
                           verdict=status)
        compare("bootstrap", r, primary=int(main), verdict=status,
                joint=int(sum((d[:, 0] >= 0) & (d[:, 1] < 0))))
    require(found == expected, "contrasts")
    return primary



def calibration_risk(root, histories, effects):
    by_hist, by_risk = defaultdict(list), defaultdict(list)
    for (arm, _), data in histories.items():
        for r in data:
            sub = "seen" if int(r["l"]) in PRICES["seen"] else "unseen"
            by_hist[arm, sub, int(r["t"])].append(r)
    for (arm, _), data in effects.items():
        for r in data:
            i, l, cap = cell(r)
            sub = "seen" if l in PRICES["seen"] else "unseen"
            by_risk[arm, sub, i, l, cap].append(r)
            by_risk[arm, sub, i, 0, 0].append(r)
    for r in rows(root, "risk.csv"):
        i, l, b = cell(r)
        group = by_risk.pop((r["arm"], r["subset"], i, l, b))
        changes = {field: sum(float(x[field]) for x in group)/len(group)
                   for field in ("success", "cost", "queries", "net", "root_effect", "later_effect")}
        compare("risk", r, n=len(group), level="cell" if l else "item",
                drop=int(changes["success"] < 0), **changes)
    require(not by_risk, "risk coverage")
    expected = set(product(by_hist, ("weight", "reach_value", "reach_auto")))
    for r in rows(root, "calibration.csv"):
        key = r["arm"], r["subset"], int(r["t"])
        weight = r["weighting"]
        expected.remove((key, weight))
        group = by_hist[key]
        totals, mass = Counter(), 0.
        for row in group:
            w = float(row[weight])
            mass += w
            g, p = float(row["gain"]), float(row["predicted"])
            cols = dict(mae=abs(p-g), mse=(p-g)**2, bias=p-g, correct=int((g > 0) == (p > 0)),
                        positive=int(g > 0), predicted_positive=int(p > 0), gain=g, pred=p, zero_mse=g*g)
            for field in ("loss", "disagree", "auto_loss"):
                cols[field] = float(row[field])
            for name, val in cols.items():
                totals[name] += w * val
        avg = {name: v/mass if mass else "" for name, v in totals.items()}
        avg["rmse"] = sqrt(avg["mse"]) if mass else ""
        avg["zero_rmse"] = sqrt(avg["zero_mse"]) if mass else ""
        compare("calibration", r, n=len(group), mass=mass, **avg)
    require(not expected, "calibration coverage")


def audit(root):
    CHECKS.clear()
    ERRORS.clear()
    rec = provenance(root)
    n = traces(root)
    samples, histories, effects, extra = reconstruct(root)
    require(rec["synthetic_queries"] == n and rec["valuation_queries"] == extra, "query totals")
    aggregated = summarize(root, samples)
    primary = compare_intervals(root, aggregated)
    calibration_risk(root, histories, effects)
    require(primary["verdict"] == rec["primary"], "primary")
    return dict(status="PASS", scientific_review="PENDING", protocol=FREEZE, execution=EXEC,
                independent_optimizer_reimplementation=False, initial_batches=96,
                training_queries=n, valuation_queries=extra, rows=COUNTS,
                checked=dict(CHECKS), total=sum(CHECKS.values()), max_scaled_error=dict(ERRORS),
                tolerance=1e-8, primary=primary)


if __name__ == "__main__":
    value = audit(Path(sys.argv[1]))
    report = json.dumps(value, indent=2, allow_nan=False)
    with Path(sys.argv[2]).open("x", encoding="utf8", newline="\n") as f:
        f.write(report + "\n")
    print(report)
    print("CPU seconds", time.process_time())
