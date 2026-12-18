"""Equal-weight holdouts, paired uncertainty, and risk before/after averaging training repeats."""
import numpy as np

from ..GEOMETRY_E002_POLICY01.actor import require
from ..GEOMETRY_E002_CONSTRAINED01.evaluate import MEASURES
from .control import MODES, occupancy

STATS = MEASURES + ("success_delta", "fee_delta", "joint", "fallback", "harm", "loss",
    "worst", "harm_01pp", "cell_harm", "unchanged", "inactive", "material",
    "win_fee", "within", "mix", "fee_added", "fee_removed", "success_down", "lower_fee")


def metrics(a, s, unchanged, fallback, item_count):
    """One row per repeat. Shape of a and s is (repeats, cells, 7)."""
    dr, dc = s[:, :, 0]-a[:, :, 0], s[:, :, 1]-a[:, :, 1]
    items = dr.reshape(len(a), item_count, -1).mean(2)
    d, f = dr.mean(1), dc.mean(1)
    joint = (d >= 0) & (f < 0)
    material = joint & (-f >= .01*a[:, :, 1].mean(1))
    require(not np.any(fallback & (~unchanged.all(1) | joint)), "fallback change")
    wa = a[:, :, 0]/a[:, :, 0].sum(1, keepdims=True)
    ws = s[:, :, 0]/s[:, :, 0].sum(1, keepdims=True)
    ca, cs = a[:, :, 5]/a[:, :, 0], s[:, :, 5]/s[:, :, 0]
    within, mix = (wa*(cs-ca)).sum(1), ((ws-wa)*cs).sum(1)
    cond = (ws*cs).sum(1)
    require(np.max(abs(cond-(wa*ca).sum(1)-within-mix)) < 1e-12, "composition")
    return np.column_stack([s.mean(1), d, f, joint, fallback, (items < 0).mean(1),
        np.maximum(-items, 0).mean(1), items.min(1), (items <= -.001).mean(1), (dr < 0).mean(1),
        unchanged.mean(1), unchanged.all(1), material, cond, within, mix,
        dc.clip(min=0).mean(1), dc.clip(max=0).mean(1), d < 0, f < 0])


def row(values):
    return dict(zip(STATS, values, strict=True))


def risks(split, label, grid, before, after):
    dr, dc = (after-before).mean(0)[:, :2].T
    items = sorted({c[0] for c in grid})
    data = []
    for level, keys in (("item", [(i, "", "") for i in items]), ("cell", grid)):
        for i, l, b in keys:
            mask = [x[0] == i and (not l or x[1:] == (l, b)) for x in grid]
            d, f = dr[mask].mean(), dc[mask].mean()
            data.append(dict(split=split, mode=label, level=level, i=i, l=l, b=b,
                success_delta=d, fee_delta=f, harm=int(d < 0), joint=int(d >= 0 and f < 0),
                auto=before[:, mask, 0].mean(), success=after[:, mask, 0].mean(),
                auto_fee=before[:, mask, 1].mean(), fee=after[:, mask, 1].mean()))
    return data


def verdict(point, intervals):
    if not all(point):
        return "NOT_MET"
    return "SUPPORTED" if all(intervals) else "INSUFFICIENT_EVIDENCE"


def judge(entries, damage):
    checks = []
    for hypothesis, metric, reference, bound, threshold in (
        ("H1", "success_delta", "AUTO", "lo025", 0.),
        ("H1", "fee_delta", "AUTO", "hi975", 0.),
        ("H2", "joint", "absolute", "lo01", .5),
        ("H2", "joint", "SAFE", "lo01", 0.),
        ("H2", "fallback", "SAFE", "hi99", 0.),
        ("H2", "harm", "SAFE", "hi99", 0.),
        ("H2", "loss", "SAFE", "hi99", 0.)):
        key = "ROBUST-SAFE" if reference == "SAFE" else "ROBUST"
        values = entries[key, metric]
        def passes(x):
            if metric == "success_delta":
                return bool(x >= threshold)
            return bool(x > threshold) if bound.startswith("lo") else bool(x < threshold)
        checks.append(dict(hypothesis=hypothesis, metric=metric, reference=reference, threshold=threshold,
                           estimate=values["mean"], bound=bound, limit=values[bound],
                           point_pass=passes(values["mean"]), bound_pass=passes(values[bound])))
    status = {}
    for label in ("H1", "H2"):
        group = [x for x in checks if x["hypothesis"] == label]
        tests = [x["point_pass"] for x in group]
        if label == "H2":
            tests.append(damage["ROBUST"] < damage["SAFE"])
        status[label] = verdict(tests, [x["bound_pass"] for x in group])
    status["overall"] = ("NOT_MET" if "NOT_MET" in status.values() else
                         "SUPPORTED" if set(status.values()) == {"SUPPORTED"} else "INSUFFICIENT_EVIDENCE")
    return dict(**status, checks=checks, harmed_items=damage)


def analyse(cells, scores, actions, selections, records):
    require(scores.shape == (64, 6, 400, 7) and np.isfinite(scores).all(), "full scores")
    delta = np.abs(occupancy(actions)-occupancy(actions[:, :1]))
    unchanged = np.max(delta, axis=-1) <= 1e-12
    boot = np.random.Generator(np.random.PCG64(2026121702)).integers(0, 64, (20000, 64), dtype=np.int64)
    freq = np.zeros((20000, 64), dtype=float)
    np.add.at(freq, (np.arange(len(freq))[:, None], boot), 1./64)
    result = {}
    for split, prices in (("seen", (20, 60, 120)), ("unseen", (40, 90))):
        grid = [x for x in cells if x[1] in prices]
        mask = [x[1] in prices for x in cells]
        block = scores[:, :, mask]
        damaged, entries, matrices = {}, {}, {}
        for m, label in enumerate(MODES):
            fallback = np.array([choice.get(label, 0) < 0 for choice in selections])
            data = metrics(block[:, 0], block[:, m], unchanged[:, m][:, mask], fallback, 40)
            matrices[label] = data
            for r, values in enumerate(data):
                records["replicates.csv"].append(dict(split=split, mode=label, rep=r, **row(values)))
            risk = risks(split, label, grid, block[:, 0], block[:, m])
            records["risk.csv"].extend(risk)
            items = [q for q in risk if q["level"] == "item"]
            damaged[label] = sum(t["harm"] for t in items)
            records["summary.csv"].append(dict(split=split, mode=label, **row(data.mean(0)),
                harmed_items=damaged[label], joint_items=sum(t["joint"] for t in items),
                harmed_cells=sum(t["harm"] for t in risk if t["level"] == "cell"),
                worst_item=min(t["success_delta"] for t in items)))
            for field, values in (("price", prices), ("cap", (1, 2)), ("abs_i", ("low", "high"))):
                for key in values:
                    take = [dict(price=l, cap=b, abs_i="low" if abs(i) < 5 else "high")[field] == key
                            for i, l, b in grid]
                    d = (block[:, m]-block[:, 0])[:, take].mean((0, 1))
                    records["strata.csv"].append(dict(split=split, mode=label, factor=field, key=key,
                        cells=sum(take), success_delta=d[0], fee_delta=d[1], query_delta=d[2],
                        unchanged=unchanged[:, m][:, mask][:, take].mean()))
        for label in MODES[1:-1]:
            matrices["ROBUST-"+label] = matrices["ROBUST"]-matrices[label]
        for name, matrix in matrices.items():
            draws = freq @ matrix
            quantiles = np.quantile(draws, [.01, .025, .975, .99], axis=0, method="linear")
            for j, field in enumerate(STATS):
                values = dict(mean=matrix[:, j].mean(), lo01=quantiles[0, j], lo025=quantiles[1, j],
                              hi975=quantiles[2, j], hi99=quantiles[3, j])
                records["intervals.csv"].append(dict(split=split, comparison=name, metric=field, **values))
                entries[name, field] = values
        if split == "seen":
            result = judge(entries, damaged)
    return result
