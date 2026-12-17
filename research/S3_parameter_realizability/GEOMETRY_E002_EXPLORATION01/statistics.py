"""No tuning. All displays are derived from recorded cells and paired by training repeat."""
from collections import defaultdict
from itertools import product
import numpy as np

from ..GEOMETRY_E002_POLICY01.actor import require
from .evaluate import MODES

ARMS = ("BASE", "EARLY", "SPREAD")
METRICS = ("success", "cost", "queries", "net", "first", "second", "ask_gain", "root_loss",
           "empty", "informative", "flat_net", "timing", "value_calls")
SUBSETS = {"seen": (20, 60, 120), "unseen": (40, 90)}


def subset(l):
    return "seen" if l in SUBSETS["seen"] else "unseen"


def select(row, keys):
    return [row[k] for k in keys]


def classify(dr, dc, lower_r, upper_c):
    if dr < 0 or dc >= 0:
        return "NOT_MET"
    if lower_r >= 0 and upper_c < 0:
        return "SUPPORTED"
    return "INSUFFICIENT_EVIDENCE"


def by_repeat(outcomes):
    grouped = defaultdict(list)
    for r in outcomes:
        grouped[r["arm"], r["mode"], subset(r["l"]), r["rep"]].append(select(r, METRICS))
    records, summary, arrays = [], [], {}
    for arm, mode, sub in product(ARMS, MODES, SUBSETS):
        label = dict(arm=arm, mode=mode, subset=sub)
        key = (arm, mode, sub)
        n = 20 * len(SUBSETS[sub])
        data = np.array([grouped.pop((*key, rep)) for rep in range(32)])
        require(data.shape == (32, n, len(METRICS)), "repeat panel")
        means = arrays[key] = data.mean(1)
        for rep, stats in enumerate(means):
            positive = int((data[rep, :, METRICS.index("ask_gain")] > 0).sum())
            records.append(dict(**label, rep=rep, n=n, **dict(zip(METRICS, stats)), positive_ask=positive))
        summary.append(dict(**label, n=n * 32, **dict(zip(METRICS, means.mean(0))),
                            positive_ask=int((data[:, :, METRICS.index("ask_gain")] > 0).sum()),
                            rare_repeats=int((means[:, METRICS.index("first")] < .001).sum())))
    require(not grouped, "extra cells")
    return records, summary, arrays


def comparisons(arrays):
    indices = np.random.default_rng(20261219).integers(0, 32, (20000, 32), dtype=np.int64)
    pairs = [(arm, "VALUE", arm, "AUTO") for arm in ARMS]
    pairs.extend(("EARLY", mode, ref, mode) for mode in MODES for ref in ("BASE", "SPREAD"))
    records = []
    for sub, (arm, mode, ref, control) in product(SUBSETS, pairs):
        diffs = arrays[arm, mode, sub] - arrays[ref, control, sub]
        primary = int((sub, arm, mode, ref, control) == ("seen", "EARLY", "VALUE", "EARLY", "AUTO"))
        out = dict(subset=sub, arm=arm, mode=mode, reference=ref, control=control, primary=primary)
        for j, metric in enumerate(METRICS):
            draws = diffs[indices, j].mean(axis=1)
            low, high = np.quantile(draws, (.025, .975), method="linear")
            out[metric] = diffs[:, j].mean()
            out[metric + "_lo"], out[metric + "_hi"] = low, high
        out["joint"] = int(((diffs[:, 0] >= 0) & (diffs[:, 1] < 0)).sum())
        out["verdict"] = classify(out["success"], out["cost"], out["success_lo"], out["cost_hi"]) \
            if primary else "DESCRIPTIVE"
        records.append(out)
    return records


def calibration(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["arm"], subset(r["l"]), r["t"]].append(r)
    result = []
    for (arm, sub, t), data in sorted(grouped.items()):
        def col(k):
            return np.array([r[k] for r in data])
        err = col("error")
        truth = col("gain")
        pred = col("predicted")
        fields = dict(bias=err, mae=abs(err), mse=err ** 2, zero_mse=truth ** 2,
                      correct=1 - col("wrong"), loss=col("loss"), disagree=col("disagree"),
                      positive=(truth > 0), predicted_positive=(pred > 0), gain=truth, pred=pred,
                      auto_loss=col("auto_loss"))
        for k in ("weight", "reach_auto", "reach_value"):
            w = col(k)
            if w.sum() == 0:
                out = {name: "" for name in fields}
                out["rmse"] = out["zero_rmse"] = ""
            else:
                out = {name: np.average(v, weights=w) for name, v in fields.items()}
                out["rmse"], out["zero_rmse"] = np.sqrt(out["mse"]), np.sqrt(out["zero_mse"])
            result.append(dict(arm=arm, subset=sub, t=t, weighting=k, n=len(data), mass=w.sum(), **out))
    return result


def risks(rows):
    # Average repetitions for each item or cell before classifying harm.
    groups = defaultdict(list)
    for r in rows:
        sub = subset(r["l"])
        for l, b in ((r["l"], r["b"]), (0, 0)):
            groups[r["arm"], sub, r["i"], l, b].append(
                select(r, ("success", "cost", "queries", "net", "root_effect", "later_effect")))
    records = []
    for (arm, sub, i, l, b), vals in sorted(groups.items()):
        dr, dc, dn, dg, root, suffix = np.mean(vals, axis=0)
        records.append(dict(arm=arm, subset=sub, level="cell" if b else "item", i=i, l=l, b=b,
                            n=len(vals), success=dr, cost=dc, queries=dn, net=dg,
                            root_effect=root, later_effect=suffix, drop=int(dr < 0)))
    return records
