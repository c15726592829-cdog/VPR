"""Post-hoc analysis from sealed records. Never provides inputs to the runner."""
from collections import Counter, defaultdict
import csv
import json
from itertools import product
from pathlib import Path
import sys
import numpy as np

from .verify import H, M, dual, load_routes, original, lift, rows, take, require


def true_system(cells, tab):
    """Diagnostic only, using the known law of the finite simulator after evaluation."""
    g, f = [], []
    for x in cells:
        i, fee, cap = x
        one, two = [], []
        for h in H:
            def direction(t, z):
                return 2*tab[x, t, h, z][1]-1
            b = .027*i*.8*h*direction(1, 0)
            one.append(b)
            two.append(.027*i*sum(.5*(1+z*.8*h)*z*direction(2, z) for z in (-1, 1))-b
                       if cap == 2 else 0.)
        g.append([M @ one, *(M*two)])
        f.append(np.r_[1, M]*fee/1000)
    return np.array(g), np.array(f)


def ideal_margin(cells, base, gain, expense):
    result = np.zeros(len(cells))
    for b in (1, 2):
        ix = np.array([x[2] == b for x in cells])
        pure = np.array([[0]*4]+[[1, *q] for q in product(range(b), repeat=3)])
        diff = pure[None]-base[ix, None]
        result[ix] = dual(np.sum(diff*gain[ix, None], 2), -np.sum(diff*expense[ix, None], 2))
    require((result > -1e-10).all(), "known-law feasibility")
    return result


def gate_reason(entry, admitted):
    if entry["passes"] == "1":
        return "accepted"
    if not admitted:
        return "no_local_proposal"
    if float(entry["fee_delta"]) >= 0:
        return "fee"
    if float(entry["delta"]) < 0:
        return "negative_gain"
    return "margin"


def describe(root, dest):
    cfg = json.loads((root/"provenance.json").read_bytes())["config"]
    streams = {n: rows(root, n+".csv.gz") for n in ("routes", "test", "local")}
    cal = list(product(cfg["calibration"], cfg["prices"], cfg["budgets"]))
    fit = list(product(cfg["source"], cfg["prices"], cfg["budgets"]))
    test = list(product(cfg["target"], cfg["prices"]+cfg["unseen_prices"], cfg["budgets"]))
    candidates = [r for r in rows(root, "candidates.csv.gz") if r["mode"] == "ROBUST"]
    summary, case_rows, items = {}, [], []
    rep_data = {(d["split"], int(d["rep"]), d["mode"]): d for d in rows(root, "replicates.csv")}
    reasons = {}
    for phase, cells in (("cal", cal), ("test", test)):
        for r in range(64):
            if phase == "cal":
                load_routes(streams["routes"], r, "fit", fit)
            routes = load_routes(streams["routes"], r, phase, cells)
            base = lift(original(cells, routes))
            g, f = true_system(cells, routes)
            margin = ideal_margin(cells, base, g, f)
            for label in ("kernel", "route"):
                log = [take(streams["local"], rep=r, split=phase, estimator=label, i=i, l=l, b=b)
                       for i, l, b in cells]
            full, accepted = np.array([[int(float(d[k])) for d in log] for k in ("full", "both")])
            if phase == "cal":
                reasons[r] = gate_reason(candidates[r], accepted.sum())
            else:
                test_rows = []
                for i, l, b in cells:
                    for mode in cfg["modes"]:
                        d = take(streams["test"], rep=r, i=i, l=l, b=b, mode=mode)
                        if mode == "ROBUST":
                            test_rows.append(d)
                action = lift(np.array([[float(d[k]) for k in ("first", "q_neg", "q_empty", "q_pos")]
                                         for d in test_rows]))
                diff = action-base
                dr = diff*g
                dc = diff*f
                require(np.max(abs(.7+(action*g).sum(1)-[float(d["success"]) for d in test_rows])) < 1e-12,
                        "test law")
                require(np.max(abs((action*f).sum(1)-[float(d["cost"]) for d in test_rows])) < 1e-12,
                        "test fee")
            for split in (("cal",) if phase == "cal" else ("seen", "unseen")):
                prices = cfg["unseen_prices"] if split == "unseen" else cfg["prices"]
                use = np.array([l in prices for _, l, _ in cells])
                fees = (base*f).sum(1)
                record = dict(split=split, rep=r, gate=reasons[r], cells=int(use.sum()),
                    auto_fee=fees[use].mean(), auto_max_fee=max(fees[use]),
                    room=int((margin[use] >= 1e-5).sum()), max_balanced=margin[use].max(),
                    full_pass=int(full[use].sum()), half_pass=int(accepted[use].sum()),
                    vetoed=int((full[use]-accepted[use]).sum()),
                    changed="", first_gain="", later_gain="", first_fee="", later_fee="")
                if phase == "test":
                    record.update(changed=int((abs(diff[use]).max(1)>1e-12).sum()),
                        first_gain=dr[use, 0].mean(), later_gain=dr[use, 1:].sum(1).mean(),
                        first_fee=dc[use, 0].mean(), later_fee=dc[use, 1:].sum(1).mean())
                    original_rows = rep_data[split, r, "ROBUST"]
                    require(abs(float(original_rows["success_delta"])-dr[use].sum(1).mean()) < 1e-12,
                            "success accounting")
                    require(abs(float(original_rows["fee_delta"])-dc[use].sum(1).mean()) < 1e-12,
                            "fee accounting")
                    for i in cfg["target"]:
                        ix = [v and x[0] == i for v, x in zip(use, cells, strict=True)]
                        items.append(dict(split=split, rep=r, i=i, success_delta=dr[ix].sum(1).mean(),
                            fee_delta=dc[ix].sum(1).mean(), changed=int((abs(diff[ix]).max(1)>1e-12).sum())))
                case_rows.append(record)
    require(all(next(source, None) is None for source in streams.values()), "post hoc coverage")
    for split in ("cal", "seen", "unseen"):
        cases = [r for r in case_rows if r["split"] == split]
        breakdown = {}
        for key in ["all", *sorted(set(reasons.values()))]:
            sample = [r for r in cases if key in ("all", r["gate"])]
            stats = dict(n=len(sample), no_true_room=sum(int(not r["room"]) for r in sample),
                         all_fees_below_floor=sum(int(r["auto_max_fee"] < 1e-5) for r in sample),
                         median_auto_fee=float(np.median([r["auto_fee"] for r in sample])))
            for k in ("cells", "room", "full_pass", "half_pass", "vetoed", "changed"):
                if sample[0][k] != "":
                    stats[k] = sum(r[k] for r in sample)
            if split != "cal":
                for k in ("first_gain", "later_gain", "first_fee", "later_fee"):
                    stats[k] = sum(r[k] for r in sample)/len(sample)
            breakdown[key] = stats
        summary[split] = breakdown
    for split in ("seen", "unseen"):
        for r in range(64):
            row = rep_data[split, r, "ROBUST"]
            damaged = sum(x["success_delta"] < 0 for x in items if x["split"] == split and x["rep"] == r)
            require(abs(damaged/40-float(row["harm"])) < 1e-12, "harm verification")
    dest.mkdir(exist_ok=True, parents=True)
    for name, data in [("diagnostics.csv", case_rows), ("item_repeats.csv", items)]:
        with (dest/name).open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    with (dest/"posthoc.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(dict(scope="POST_HOC_DIAGNOSTICS_ONLY", **summary), stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("PASS", dict(Counter(reasons.values())), len(items))


if __name__ == "__main__":
    describe(*map(Path, sys.argv[1:]))
