"""Frozen comparisons. Repeats are the resampling unit, never cells or paths."""
import numpy as np
from ..GEOMETRY_E002_POLICY01.actor import require
from .evaluate import MODES, MEASURES, floor


def verdict(d, c, lower, upper):
    if d < 0 or c >= 0:
        return "NOT_MET"
    if lower < 0 or upper >= 0:
        return "INSUFFICIENT_EVIDENCE"
    return "SUPPORTED"


def risk_rows(split, cells, base, safe):
    # Summarize across training repeats first. Never select items by realized reward.
    rows = []
    for level, keys in (("item", [(i, "", "") for i in sorted({x[0] for x in cells})]),
                        ("cell", cells)):
        for i, l, b in keys:
            match = np.array([x[0] == i and (level == "item" or x[1:] == (l, b)) for x in cells])
            before = base[:, match].mean((0, 1))
            after = safe[:, match].mean((0, 1))
            d, c, n = (after-before)[:3]
            rows.append(dict(split=split, level=level, i=i, l=l, b=b,
                             auto=before[0], safe=after[0], delta=d,
                             auto_fee=before[1], safe_fee=after[1], fee_delta=c, query_delta=n,
                             harm=int(d < 0), joint=int(d >= 0 and c < 0)))
    return rows


def strata(split, cells, vals):
    i, l, b = np.array(cells).T
    groups = [("price", int(k), l == k) for k in sorted(set(l))]
    groups += [("cap", int(k), b == k) for k in (1, 2)]
    groups += [("abs_i", "low", abs(i) < 5), ("abs_i", "high", abs(i) >= 5)]
    rows = []
    for factor, key, mask in groups:
        require(mask.any(), "empty stratum")
        agg = vals[:, :, mask].mean((0, 2))
        for idx, name in enumerate(MODES):
            rows.append(dict(split=split, factor=factor, key=key, mode=name, n=int(mask.sum()),
                             **dict(zip(MEASURES, agg[idx], strict=True))))
    return rows


def decomposition(split, cells, base, safe, truth, choices):
    out = []
    for r, (a, s, response) in enumerate(zip(base, safe, truth, strict=True)):
        low = floor(cells, response, a[:, 0].mean())
        # Change conditional cost first, then success composition.
        wa, ws = a[:, 0]/a[:, 0].sum(), s[:, 0]/s[:, 0].sum()
        ca, cs = a[:, 5]/a[:, 0], s[:, 5]/s[:, 0]
        within, mix = wa @ (cs-ca), (ws-wa) @ cs
        delta = s[:, 1]-a[:, 1]
        require(abs(within+mix-(ws @ cs-wa @ ca)) < 1e-12, "conditional decomposition")
        require(low <= a[:, 1].mean()+1e-10, "AUTO feasible")
        d = (s[:, 0]-a[:, 0]).mean()
        if d >= 0:
            require(low <= s[:, 1].mean()+1e-10, "SAFE feasible")
        out.append(dict(split=split, rep=r, choice=choices[r]["SAFE"], delta=d,
                        fee_delta=delta.mean(), added=np.maximum(0, delta).mean(),
                        removed=np.minimum(0, delta).mean(), within=within, mix=mix,
                        before_win_fee=wa @ ca, after_win_fee=ws @ cs, oracle_min=low,
                        auto_minus_floor=a[:, 1].mean()-low, safe_minus_floor=s[:, 1].mean()-low,
                        meets_success=int(d >= 0), joint=int(d >= 0 and delta.mean() < 0)))
    return out


def analyse(cfg, cells, scores, response, choices, records):
    require(scores.shape == (64, 7, 200, 7) and np.isfinite(scores).all(), "full evaluation")
    boot = np.random.Generator(np.random.PCG64(cfg["bootstrap"]["seed"])).integers(
        0, 64, (20000, 64), dtype=np.int64)
    primary = None
    for split, prices in (("seen", cfg["prices"]), ("unseen", cfg["unseen_prices"])):
        mask = np.array([c[1] in prices for c in cells])
        grid = [c for c in cells if c[1] in prices]
        data = scores[:, :, mask]
        avg = data.mean(2)
        records["risk.csv"].extend(risk_rows(split, grid, data[:, 0], data[:, 3]))
        records["strata.csv"].extend(strata(split, grid, data))
        records["account.csv"].extend(decomposition(
            split, grid, data[:, 0], data[:, 3], response[:, mask], choices))
        for m, label in enumerate(MODES):
            for r, metrics in enumerate(avg[:, m]):
                records["replicates.csv"].append(dict(split=split, rep=r, mode=label,
                    **dict(zip(MEASURES, metrics, strict=True))))
            records["summary.csv"].append(dict(split=split, mode=label,
                **dict(zip(MEASURES, avg[:, m].mean(0), strict=True))))
        pairs = [(m, 0) for m in range(1, len(MODES))] + [(3, 5), (5, 4), (3, 4), (3, 2)]
        for m, ref in pairs:
            diff = (data[:, m]-data[:, ref]).mean(1)
            # Calculate one column at a time to keep working memory bounded.
            results = {}
            for field, values in zip(MEASURES, diff.T, strict=True):
                lo, hi = np.quantile(values[boot].mean(1), [.025, .975], method="linear")
                results.update({field: values.mean(), field+"_lo": lo, field+"_hi": hi})
            main = (split, m, ref) == ("seen", 3, 0)
            row = dict(split=split, comparison=MODES[m]+"-"+MODES[ref], primary=int(main),
                       verdict=verdict(results["success"], results["cost"],
                                       results["success_lo"], results["cost_hi"]) if main else "DESCRIPTIVE",
                       **results)
            records["contrasts.csv"].append(row)
            if main:
                primary = row
    require(primary is not None, "missing primary")
    return primary
