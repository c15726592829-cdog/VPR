"""Matched, prefix-stratified uncertainty and device-balanced nested A studies."""
from collections import Counter, defaultdict
import numpy as np

from .geometry import METHOD, DIMS, Batch, analyze, cosine, require

METRICS = ("W", "J", "conditional", "all_cost", "failure", "dp", "centered_dp",
           "L", "worst", "negative", "kl")
PRIMARY = ("W3-W0", "W3", "L4-L3", "L5-L3")


def series(x, fraction=0., alpha=0.05):
    vals = np.array([v for v in x if v is not None], dtype=float)
    require(np.isfinite(vals).all(), "nonfinite summary")
    ci = None
    if len(vals) and len(vals) >= len(x)*fraction:
        ci = np.quantile(vals, [alpha/2, 1-alpha/2]).tolist()
    return dict(planned=len(x), valid=len(vals), mean=vals.mean() if len(vals) else None, interval=ci)


def paired(table):
    def get(d, i, key):
        obj = table[d]["methods"][METHOD[i]]["B"]
        return obj[key] if obj else None

    def mean(vector):
        return float(np.mean(vector)) if None not in vector else None

    result = {}
    for name, key, hi, lo in (("W3-W0", "W", 3, 0), ("W3", "W", 3, None),
                              ("L4-L3", "L", 4, 3), ("L5-L3", "L", 5, 3),
                              ("W4-W3", "W", 4, 3), ("W5-W3", "W", 5, 3),
                              ("L3-L0", "L", 3, 0), ("all3-all0", "all_cost", 3, 0)):
        diffs = []
        for d in DIMS:
            a, b = get(d, hi, key), get(d, lo, key) if lo is not None else 0
            diff = a-b if a is not None and b is not None else None
            result[f"{name}_d{d}"] = diff
            diffs.append(diff)
        result[name] = mean(diffs)
    return result


def intervals(point, reps):
    answer = {}
    for k, value in paired(point).items():
        alpha = 0.05 / len(PRIMARY) if k in PRIMARY else 0.05
        stats = series([r[k] for r in reps], .90, alpha)
        lo, hi = stats["interval"] or (None, None)
        sign = ("INSUFFICIENT" if lo is None or value is None else "POSITIVE" if lo > 0 else
                "NEGATIVE" if hi < 0 else "CROSSES_ZERO")
        answer[k] = dict(point=value, nominal=1-alpha, sign=sign, **stats)
    return answer


def matrix_batch(raw, batch, label, index=None, variant="raw"):
    z, r, c = raw[batch]
    r = r[label]
    if index is not None:
        k = np.arange(len(index))[:, None], index
        z, r, c = z[k], r[k], c[k]
    return Batch(z, r, c, centered=variant == "centered", loo=variant == "loo" and batch == "A")


def labels_data(rows):
    index = {(i["prefix_id"], i["batch"], i["rollout_index"]): i for i in rows}
    require(len(index) == len(rows) == 768, "input coverage")
    raw = {}
    groups = [index[f"X{j:02}", "A", 0]["dataset"] for j in range(12)]
    require(Counter(groups) == {"math": 6, "gsm8k": 6}, "datasets")
    for b in "AB":
        def arr(key):
            return np.asarray([[index[f"X{x:02}", b, i][key] for i in range(32)]
                               for x in range(12)], dtype=np.float64)
        raw[b] = arr("score"), {lab: arr(lab) for lab in ("V0", "V1")}, arr("cost_tokens")
    return raw, np.array(groups)


def group_risk(record, groups, low):
    dp = np.array([r["dp"] for r in record["prefix"]])
    out = {}
    for name, mask in [("math", groups == "math"), ("gsm8k", groups == "gsm8k"), ("low_A", low)]:
        x = dp[mask]
        out[name] = dict(n=len(x), L=np.maximum(-x, 0).mean() if len(x) else None,
                         mean=x.mean() if len(x) else None, worst=x.min() if len(x) else None,
                         negative=int((x < -1e-10).sum()))
    return out


def main_grid(raw, groups):
    points, reference = {}, {}
    for variant in ("raw", "loo", "centered"):
        points[variant] = {}
        for label in ("V0", "V1"):
            a, b = (matrix_batch(raw, tag, label, variant=variant) for tag in "AB")
            table = {}
            for d in DIMS:
                cell, v = analyze(a, b, d, full=True)
                if variant == "raw":
                    reference[label, d] = a.x[:, :d] @ v
                if variant == "centered":
                    require(cell["geometry"]["composition_norm_after_prefix_equal"] < 1e-8,
                            "centered prefix constraint span")
                for method in cell["methods"].values():
                    if method["B"]:
                        method["B"]["risk_groups"] = group_risk(method["B"], groups, a.px <= .25)
                table[d] = cell
            points[variant][label] = dict(A=a.support(), B=b.support(), grid=table)
    return points, reference


def boot_indices(seed, rep, batch):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 1, rep, batch])))
    return rng.integers(0, 32, size=(12, 32))


def nesting(seed, rep):
    if rep == -1:
        return np.tile(np.arange(32), (12, 1))
    grid = np.empty((12, 32), dtype=int)
    for x in range(12):
        for parity in range(2):
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 2, rep, x, parity])))
            grid[x, parity::2] = rng.permutation(np.arange(parity, 32, 2))
    return grid


def collect(cells, a, b, d, angles=None):
    for j, (method, obj) in enumerate(cells["methods"].items()):
        A, B = obj["A"], obj["B"]
        result = dict(d=d, method=method, status=obj["status"], rank=obj["rank"],
                      effective_rank=cells["geometry"]["effective_rank"],
                      constraint_rank=obj["constraint_rank"], active=obj["active"], chi=obj["chi"],
                      residual=obj["residual"], energy=obj["projected_energy"],
                      A_success=a.count.sum(), A_zero=(a.count == 0).sum(), A_single=(a.count == 1).sum(),
                      B_success=b.count.sum(), B_zero=(b.count == 0).sum(), B_single=(b.count == 1).sum(),
                      A_W=A["W"] if A else None, A_L=A["L"] if A else None,
                      cosine=angles[j] if angles is not None else None)
        result.update({key: B[key] if B else None for key in METRICS})
        x, y = result["A_W"], result["W"]
        result["abs_error"] = abs(x-y) if B else None
        result["sign_match"] = int(np.sign(x) == np.sign(y)) if B else None
        yield result


def summarize(memory, fraction=0.):
    ans = {}
    for key, rows in memory.items():
        metrics = {k: series([r[k] for r in rows], fraction) for k in rows[0]
                   if k not in ("d", "method", "status")}
        freq = {k: dict(Counter(str(r[k]) for r in rows)) for k in
                ("status", "rank", "constraint_rank", "active", "A_zero", "A_single", "B_zero", "B_single")}
        ans[key] = dict(metrics=metrics, frequencies=freq)
    return ans


def nested(raw, reference, config, emit, monitor):
    memory, fixed = defaultdict(list), []
    for rep in range(-1, config["permutations"]):
        monitor("subsets", rep)
        indices = nesting(config["seed"], rep)
        for g in config["nested_A"]:
            if g == 32 and rep >= 0:
                continue
            ix = np.sort(indices[:, :g], axis=1)
            for label in config["labels"]:
                a, b = matrix_batch(raw, "A", label, ix), matrix_batch(raw, "B", label)
                for d in DIMS:
                    cell, v = analyze(a, b, d)
                    predicted = raw["A"][0][:, :, :d].reshape(-1, d) @ v
                    angles = [cosine(x, y) for x, y in zip(predicted.T, reference[label, d].T, strict=True)]
                    for r in collect(cell, a, b, d, angles):
                        emit(dict(rep=rep, G=g, label=label, **r))
                        if rep < 0:
                            fixed.append(dict(G=g, label=label, **r))
                        else:
                            memory[f"{label}/G{g}/d{d}/{r['method']}"].append(r)
    return dict(ordered=fixed, permutations=summarize(memory))


def bootstrap(raw, points, config, emit, contrast, monitor):
    # Store one compact table per repeat. Numeric output contains no route IDs or raw labels.
    memory = defaultdict(list)
    paired_draws = defaultdict(list)
    high = 0.
    for rep in range(config["bootstrap"]):
        monitor("bootstrap", rep)
        ai, bi = (boot_indices(config["seed"], rep, b) for b in (0, 1))
        for label in config["labels"]:
            a, b = matrix_batch(raw, "A", label, ai), matrix_batch(raw, "B", label, bi)
            table = {}
            for d in DIMS:
                cell, _ = analyze(a, b, d)
                table[d] = cell
                high = max(high, a.res, b.res, cell["geometry"]["linearity"], cell["geometry"]["kkt_max"])
                for r in collect(cell, a, b, d):
                    emit(dict(rep=rep, label=label, **r))
                    memory[f"{label}/d{d}/{r['method']}"].append(r)
            pairs = paired(table)
            paired_draws[label].append(pairs)
            contrast(dict(rep=rep, label=label, **pairs))
    return dict(paired={k: intervals(points["raw"][k]["grid"], v) for k, v in paired_draws.items()},
                methods=summarize(memory, .90), max_residual=high)
