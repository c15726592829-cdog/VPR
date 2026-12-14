"""Independent rational example and cross-checks using the original T001 active-set solver."""
from fractions import Fraction as F
import itertools
import numpy as np

from ..T001.geometry import project
from .geometry import check, require, METHOD, MODE, TARGET


def rational():
    # Six equiprobable atoms. Scores integrate to zero for each question.
    er = lambda a: sum(a, F(0))/len(a)
    dot = lambda a, b: er([x*y for x, y in zip(a, b, strict=True)])
    mu = er([1, 3, 5, 7])
    w, m = [], []
    for costs in ((1, 3, 7), (5, 7, 9)):
        mx = er(costs[:2])
        r = (1, 1, 0)
        wx = [s*(mx-c) for s, c in zip(r, costs)]
        mxs = [(s-er(r))*(mu-mx) for s in r]
        f = [s*(mu-c) for s, c in zip(r, costs)]
        require(er(wx) == dot(wx, r) == er(mxs) == dot(wx, mxs) == 0, "rational means")
        require([x+y for x,y in zip(wx,mxs)] == [x-er(f) for x in f], "exact split")
        w.extend(wx)
        m.extend(mxs)
    total = [x+y for x,y in zip(w,m)]
    require(dot(total,total) == dot(w,w)+dot(m,m), "Pythagoras")
    out = dict(within=dot(w,w), composition=dot(m,m), total=dot(total,total),
               independent_axes_cross=dot(w,m), conditional_score_and_mass_residual=F(0))
    for sign, name in ((1,"shared_plus_cross"),(-1,"shared_minus_cross")):
        z = [x+sign*y for x,y in zip(w,m)]
        require(dot(z,[1,1,0]*2) == 0, "mixture equality")
        out[name] = dot(w,z)*dot(m,z)/dot(z,z)
    require(out["shared_plus_cross"] == -out["shared_minus_cross"] == F(8,21), "counterexample")
    return {k:str(v) for k,v in out.items()}


def independently_check(rows, points, original):
    # Fresh row grouping, A responses from success lists, independent pair differences on B.
    high = {"fit":0., "B":0., "D0_archive":0.}
    tested = 0
    for label, analysis in (("V0","V0_primary"),("V1","V1_sensitivity")):
        groups = {b:[[r for r in rows if r["batch"]==b and r["prefix_id"]==f"X{j:02}"]
                     for j in range(12)] for b in "AB"}
        A = sum(groups["A"], [])
        mu = np.mean([r["cost_tokens"] for r in A if r[label]])
        X = np.array([r["score"] for r in A])
        y = np.array([r[label] for r in A], float)
        targets, gs = [], []
        for j, g in enumerate(groups["A"]):
            success = [r["cost_tokens"] for r in g if r[label]]
            gs.append(X[32*j:32*j+32].T @ y[32*j:32*j+32]/32)
            local = np.mean(success) if success else 0.
            f = [float(r[label])*(mu-r["cost_tokens"]) for r in g]
            for row, x in zip(g, f):
                fc = x-np.mean(f)
                w = local-row["cost_tokens"] if row[label] else 0.
                targets.append((fc,w,fc-w))
        responses = np.array(targets)
        for dim, table in points["raw"][label]["grid"].items():
            d = int(dim)
            saved = original[analysis]["details"]["secondary"]["H3_3_KL_matched"][str(d)]
            for j, method in enumerate(METHOD):
                entry = table["methods"][method]
                kind = MODE[j]
                constraints = np.array(gs).T[:d]
                if kind == "mixture":
                    constraints = constraints.mean(1)
                sol = project(np.full(384,1/384), X[:,:d], responses[:,TARGET[j]], constraints,
                              kind={"mixture":"equal","free":"free","cone":"nondecreasing","prefix":"equal"}[kind])
                high["fit"] = max(high["fit"], check(entry["direction"],sol.direction,"independent direction"),
                                  check(entry["projected_energy"],sol.fisher_energy,"energy"))
                tested += 1
                if entry["status"] != "OK":
                    require(sol.fisher_energy <= 1e-20, "unavailable A")
                    continue
                v = sol.direction*np.sqrt(.02/sol.fisher_energy)
                if j == 0:
                    high["D0_archive"] = max(high["D0_archive"], check(v,saved["direction"],"D0"))
                all_success = [r["cost_tokens"] for g in groups["B"] for r in g if r[label]]
                M = len(all_success)
                wsum = shift = harm = kl = mean = allcost = 0.
                for i, group in enumerate(groups["B"]):
                    t = np.array([np.dot(r["score"][:d],v) for r in group])
                    c = [r["cost_tokens"] for r in group]
                    ids = [k for k,r in enumerate(group) if r[label]]
                    delta = sum(t[ids])/32
                    harm += max(0., -delta)/12
                    mean += delta/12
                    kl += t@t/768
                    allcost -= np.dot(c,t-np.mean(t))/384
                    local = entry["B"]["prefix"][i]
                    if not ids:
                        require(local["W"] is None and local["gain"] is None, "missing support")
                        continue
                    pair = sum((c[l]-c[k])*(t[k]-t[l]) for k,l in itertools.combinations(ids,2))
                    wsum += pair/(len(ids)*M)
                    shift += (np.mean(all_success)-np.mean([c[k] for k in ids]))*sum(t[ids]-t.mean())/M
                for k, expected in dict(W=wsum,J=shift,L=harm,dp=mean,kl=kl,all_cost=allcost).items():
                    high["B"] = max(high["B"],check(entry["B"][k], expected, "B "+k))
    return dict(tested=tested,scaled_residual=high,method="T001 active-set enumeration and B unordered pairs")
