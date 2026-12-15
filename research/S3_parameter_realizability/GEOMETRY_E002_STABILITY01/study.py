"""Matched comparisons. Read only committed anonymized G32 and diagnostic records."""
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io

import numpy as np

from ..GEOMETRY_E002_SIGNAL01 import real
from ..GEOMETRY_E002_SIGNAL01.common import check, dump, git, require, write
from .geometry import build, compare, controls, cos_lr, measure


def previous(cfg):
    table = {}
    for name, digest in cfg["signal_hashes"].items():
        raw = git("show", cfg["base"]+":"+cfg["signal"]+"/"+name)
        require(sha256(raw).hexdigest() == digest, name)
        if name.endswith(".json"):
            continue
        buf = gzip.decompress(raw) if name.endswith(".gz") else raw
        for r in csv.DictReader(io.StringIO(buf.decode())):
            if r["G"] != "24" or r["scope"] not in ("FULL12", "TEN"):
                continue
            block = {"EQ":"C", "EQ_LEFT":"LEFT", "EQ_RIGHT":"RIGHT"}.get(r["metric"])
            if block:
                key = (int(r["fold"]), int(r["rep"]), block, r["label"], int(r["d"]), r["scope"])
                require(key not in table, "duplicate #32")
                table[key] = r
    require(len(table) == 6288, "SIGNAL01 matches")
    return table


def anchor(old, row):
    require(row["status"] == old["status"] and row["unsupported"] == old["unsupported"],
            "SIGNAL01 support")
    if row["status"] != "OK":
        return 0.
    return max(check(row[x], float(old[y]), "SIGNAL01 "+y) for x, y in
               (("condition","condition"), ("T","B_gain"), ("B_dp","B_dp"), ("L","B_L"),
                ("B_kl","B_kl"), ("B_all","B_all"), ("ratio","ratio"), ("S","S"), ("E","E")))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["rep"] >= 0 and r["scope"] == "TEN":
            groups[r["fold"], r["label"], r["d"], r["arm"]].append(r)
    result = []
    for (f, lab, d, arm), group in groups.items():
        require(len(group) == 128, "allocation count")
        valid = [r for r in group if r["status"] == "OK"]
        item = dict(fold=f, label=lab, d=d, arm=arm, planned=len(group), valid=len(valid),
                    paired=sum("H1" in r for r in valid))
        for k in ("H1", "T_improves", "T_positive", "L_ok", "H2"):
            item[k] = sum(r[k] for r in valid if "H1" in r)
        for k in ("B_kl", "D", "T", "L", "W", "B_all", "T_star", "L_star", "diff_D",
                  "diff_T", "diff_L", "diff_T_star", "diff_L_star", "diff_W", "diff_B_all"):
            x = np.array([r[k] for r in valid if r.get(k) is not None])
            item[k+"_n"] = len(x)
            if len(x):
                item[k+"_positive"] = int(sum(x > 0))
                item[k+"_negative"] = int(sum(x < 0))
                item[k+"_zero"] = int(sum(x == 0))
                item[k+"_lo"], item[k+"_median"], item[k+"_hi"] = np.quantile(x, [.025,.5,.975])
        result.append(item)
    require(len(result) == 96, "summary groups")
    return result


def metric_maps(z, labels, dev, C, keep, q):
    out = {}
    for ix in (C, C[:4], C[4:], keep):
        require(((dev[:, :, ix] == dev[:, :, :1]).sum(2) == len(ix)//2).all(), "devices")
    for name, ix in zip(q["blocks"], (C, C[:4], C[4:])):
        for d in q["dimensions"]:
            x = z[:, :, ix, :d].reshape(-1, d)
            F = x.T @ x / len(x)
            for lab, r in labels.items():
                g = x.T @ r[:, :, ix].ravel() / len(x)
                for arm in q["arms"]:
                    out[name, d, lab, arm] = build(F, g, arm, q)
    return out


def finite(rows):
    require(all(np.isfinite(x) for r in rows for x in r.values() if isinstance(x, (float, np.floating))),
            "non-finite diagnostics")


def evaluate(cfg, out, monitor):
    dump(out/"control.json", controls(cfg))
    z, c, labels, dev, masks, _ = real.inputs(cfg)
    q = cfg["real"]
    old = previous(cfg)
    require(np.count_nonzero(labels["V0"] != labels["V1"]) == 135, "label identity")
    sets = {"FULL12":np.arange(12), "TEN":np.array(q["ten"])}
    rows, prefix, halves, support = [], [], [], []
    max_err = 0.
    for f in range(q["folds"]):
        C, keep = real.split(f, q["G"])
        maps = metric_maps(z, labels, dev, C, keep, q)
        for rep in range(-1, q["masks"]):
            def select(arr):
                signal = arr[:, :, keep]
                return signal if rep < 0 else real.exchange(signal, masks[rep][:, keep])
            zz, cost = select(z), select(c)
            for lab, y0 in labels.items():
                y = select(y0)
                n, U = real.gradients(zz, cost, y)
                support.append(dict(fold=f, rep=rep, label=lab,
                    **{f"{batch}{i:02}":n[j,i] for j,batch in enumerate("AB") for i in range(12)}))
                for d in q["dimensions"]:
                    zB = zz[1, :, :, :d]
                    for scope, ids in sets.items():
                        miss = ids[(n[:, ids] < 2).any(0)]
                        key = dict(fold=f, rep=rep, label=lab, d=d, scope=scope)
                        vs = {}
                        for block in (q["blocks"] if rep < 0 else ["C"]):
                            ref = None
                            for arm in q["arms"]:
                                desc = dict(**key, block=block, arm=arm)
                                rec = dict(**desc, unsupported=".".join(map(str, miss)))
                                v = None
                                if len(miss):
                                    rec["status"] = "NOT_ESTIMABLE"
                                else:
                                    a, b = U[:, ids, :d].mean(1)
                                    op = maps[block, d, lab, arm]
                                    m, v, parts = measure(op, a, b, zB, cost[1], y[1], q,
                                                         vs.get((block, "EQ")))
                                    rec.update(m)
                                    if v is not None and rep < 0:
                                        dp, harm, fall, mass, kl = parts
                                        for x in range(12):
                                            prefix.append(dict(**desc, x=f"X{x:02}", nA=n[0,x], nB=n[1,x],
                                                in_objective=int(x in ids), T=U[1,x,:d] @ v if n[1,x]>=2 else None,
                                                W_part=mass[x]/y[1].sum(), dp=dp[x], harm=harm[x], all_gain=fall[x],
                                                kl=kl[x]))
                                vs[block, arm] = v
                                if arm == "EQ":
                                    ref = rec
                                    max_err = max(max_err, anchor(old.pop((f,rep,block,lab,d,scope)),rec))
                                compare(rec, ref)
                                rows.append(rec)
                        if rep < 0:
                            for arm in q["arms"]:
                                lr = cos_lr(vs["LEFT",arm], vs["RIGHT",arm], zB)
                                halves.append(dict(**key, arm=arm, cos_LR=lr))
        monitor("fold", f, len(rows))
    raw = [r for r in rows if r["rep"] < 0]
    swaps = [r for r in rows if r["rep"] >= 0]
    require(not old and (len(raw),len(swaps),len(halves),len(support)) == (576,24576,192,1032),
            "grid or anchors")
    require(len(prefix) == 12*sum(r["status"]=="OK" for r in raw), "prefix detail")
    for name, table in (("observed.csv",raw),("exchanges.csv.gz",swaps),("left_right.csv",halves),
                        ("prefix.csv",prefix),("support.csv",support),("exchange_summary.csv",summarize(swaps))):
        finite(table)
        write(out/name, table)
    return dict(planned=len(rows), observed=len(raw), swaps=len(swaps), prefix=len(prefix),
                left_right=len(halves), support=len(support), anchors=6288, max_anchor_error=max_err,
                status={scope:{state:sum(r["scope"]==scope and r["status"]==state for r in rows)
                       for state in ("OK","NOT_ESTIMABLE","ZERO_FIT")} for scope in sets})
