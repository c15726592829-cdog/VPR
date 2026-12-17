"""Post-hoc accounting only. Reuses all archived rows. Does not select or fit anything."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np


def rows(root, name):
    with (gzip.open if name.endswith(".gz") else open)(root/name, "rt", encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def read_data(root):
    chosen = {int(r["rep"]): int(r["SAFE"]) for r in rows(root, "locks.csv")}
    items, policy = {}, defaultdict(dict)
    for row in rows(root, "routes.csv.gz"):
        if row["split"] != "test":
            continue
        rep, t, h, z = (int(row[f]) for f in ("rep", "t", "h", "observed"))
        key = (rep, float(row["i"]), int(row["l"]), int(row["b"]))
        policy[key][t, h, z] = 2*float(row["left_if_stop"])-1
    for row in rows(root, "test.csv.gz"):
        if row["mode"] not in ("AUTO", "SAFE"):
            continue
        k = int(row["rep"]), float(row["i"]), int(row["l"]), int(row["b"])
        items[k, row["mode"]] = [float(row[f]) for f in ("first", "second", "success", "cost")]
    if len(items) != 25600 or len(policy) != 12800 or set(chosen) != set(range(64)):
        raise ValueError("missing input")
    return chosen, items, policy


def control(x, prob, signals):
    """Flatten second allocation within each cell, then pool across items by price and cap."""
    first, twice, success, cost = prob.T
    avg, full = [], []
    for (_, i, _, cap), s in zip(x, signals, strict=True):
        v = .027*i
        avg.append(.7 + v*.2*(s[1, 1, 0]-s[1, -1, 0]))
        benefit = 0.
        if cap == 2:
            for z in [-1, 1]:
                for h, mass in [(0, .5), (z, .45), (-z, .05)]:
                    benefit += .5*mass*v*z*s[2, h, z]
        full.append(.7+benefit)

    def flat(p, t):
        return (.7*(1-p)+(p-t)*avg + t*full).mean()

    fp, ft = first.copy(), twice.copy()
    for lc in sorted(set(k[2:] for k in x)):
        idx = [k[2:] == lc for k in x]
        fp[idx], ft[idx] = first[idx].mean(), twice[idx].mean()
    if abs(np.mean((fp+ft)*np.array(x)[:, 2]*.001)-cost.mean()) > 1e-12:
        raise ValueError("fee")
    plain, pooled = flat(first, twice), flat(fp, ft)
    return np.array([pooled, plain-pooled, success.mean()-plain])


def bucket(d, fee, j):
    if j == -1:
        if d != 0 or fee != 0:
            raise ValueError("changed fallback")
        return "fallback"
    if d >= 0:
        return "joint" if fee < 0 else "success_only"
    return "fee_only" if fee < 0 else "neither"


def report(root, dest):
    chosen, items, policy = read_data(root)
    receipt = json.loads((root/"execution_receipt.json").read_bytes())
    out, parts = {}, []
    for split, prices in (("seen", [20, 60, 120]), ("unseen", [40, 90])):
        for rep, j in chosen.items():
            x = [k for k in policy if k[0] == rep and k[2] in prices]
            signals = [policy[k] for k in x]
            a, s = [np.array([items[k, mode] for k in x]) for mode in ("AUTO", "SAFE")]
            d, fee = (s-a).mean(0)[2:]
            auto, safe = [control(x, arr, signals) for arr in (a, s)]
            change = safe-auto
            if abs(change.sum()-d) > 1e-12:
                raise ValueError("allocation")
            parts.append(dict(split=split, rep=rep, choice=j, group=bucket(d, fee, j),
                delta=d, fee_delta=fee, pooled_change=change[0], item_change=change[1],
                response_change=change[2], auto_item=auto[1], auto_response=auto[2],
                safe_item=safe[1], safe_response=safe[2]))
        data = [row for row in parts if row["split"] == split]
        summary = {}
        for group in ("all", "fallback", "joint", "success_only", "fee_only", "neither", "active"):
            subset = [row for row in data if group in ("all", row["group"]) or
                      (group == "active" and row["choice"] >= 0)]
            summary[group] = dict(n=len(subset), **{
                k+"_contribution": sum(r[k] for r in subset)/64
                for k in data[0] if k not in ("split", "rep", "choice", "group")})
        out[split] = summary
    fee = receipt["paired_fee_units"]/64000
    reduction = -out["seen"]["all"]["fee_delta_contribution"]
    out["cost"] = dict(incremental_feedback_per_actor=receipt["paired_terminal_feedback"]//64,
                       incremental_queries_per_actor=receipt["paired_queries"]//64,
                       incremental_fee_per_actor=fee, saving_per_test_item=reduction,
                       fee_only_break_even=fee/reduction if reduction > 0 else None,
                       scope="Ratio of mean synthetic fees only. No latency or compute inference.")
    out["status"] = "POST_HOC_DESCRIPTIVE"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/"mechanism.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(parts[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(parts)
    with (dest/"posthoc.json").open("x", newline="\n", encoding="utf8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(out["status"], len(parts))


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
