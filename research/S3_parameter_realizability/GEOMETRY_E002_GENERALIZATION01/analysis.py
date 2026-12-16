"""Planned denominators and comparisons. Scopes enter after all directions have been fitted."""
from collections import defaultdict
from itertools import product
import numpy as np
from .core import METHODS,require


def avg(xs):
    a = [x for x in xs if x is not None]
    return float(np.mean(a)) if a else None


def summary(rows):
    t = [r for r in rows if r.get("T") is not None]
    ok = [r for r in rows if r["state"]=="OK"]
    out = dict(planned=len(rows),directions=len(ok),valid=len(t),
               both_pos=sum(r["sign"]=="BOTH_POS" for r in rows),
               both_neg=sum(r["sign"]=="BOTH_NEG" for r in rows),
               mixed=sum(r["sign"]=="MIXED" for r in rows),
               zero=sum(r["sign"]=="ZERO" for r in rows),
               missing_target=len(ok)-len(t))
    for key in ("NO_SUPPORT","NO_WEIGHT","ZERO_DIRECTION"):
        out[key] = sum(r["state"]==key for r in rows)
    for k in ("T","T_A","T_B","Tstar","U","s","L","k","D"):
        out[k] = avg(r.get(k) for r in rows)
    out["worst_s"] = min((r["s"] for r in ok),default=None)
    out["complete_T"] = out["T"] if len(t)==len(rows) else None
    return out


def paired(rows, refs, suffix):
    joint = [(a,b) for a,b in zip(rows,refs,strict=True)
             if a.get("T") is not None and b.get("T") is not None]
    results = {"n":len(joint)}
    for k in ("T","Tstar","L","s","U","k","D"):
        results["delta_"+k] = avg(a[k]-b[k] for a,b in joint if a[k] is not None and b[k] is not None)
    results["wins"] = sum(a["T"]>b["T"] for a,b in joint)
    return {k+"_vs_"+suffix:v for k,v in results.items()}


def aggregate(cfg,rows,pairs):
    observed = defaultdict(dict)
    alone = defaultdict(dict)
    grid = ("fold","label","d","metric")
    for r in rows:
        key = tuple(r[k] for k in grid)
        observed[key][r["mode"],r["target"],r["method"]] = r
    for r in pairs:
        key = tuple(r[k] for k in grid)
        alone[key][r["target"],r["source"]] = r
    require(len(observed)==len(alone)==48,"aggregate settings")
    tables,relations = [],[]
    for key,rr in observed.items():
        kk = dict(zip(grid,key))
        pp = alone[key]
        require(len(rr)==216 and len(pp)==144,"aggregate coverage")
        for scope in ("FULL12","TEN"):
            pop = [f"X{i:02}" for i in (range(12) if scope=="FULL12" else cfg["ten"])]
            for subset in ("ALL","gsm8k","math"):
                xs = [x for x in pop if subset=="ALL" or rr["LOO",x,"MEAN"]["dataset"]==subset]
                for mode,method in product(cfg["modes"],METHODS):
                    a = [rr[mode,x,method] for x in xs]
                    b = [rr[mode,x,"MEAN"] for x in xs]
                    info,base = summary(a),summary(b)
                    entry = dict(**kk,scope=scope,subset=subset,mode=mode,method=method,
                                 **info,**paired(a,b,"MEAN"))
                    if mode=="LOO":
                        entry.update(paired(a,[pp[x,x] for x in xs],"SELF"))
                    if method=="SHARED" and mode=="LOO":
                        entry["joint"] = "INCOMPLETE"
                        if info["valid"]==base["valid"]==len(xs):
                            passed = (info["T"]>max(0.,base["T"]) and
                                      info["both_pos"]>=base["both_pos"] and info["L"]<=base["L"])
                            entry["joint"] = "YES" if passed else "NO"
                    tables.append(entry)
            for rel in ("SELF","WITHIN","CROSS"):
                parts = [pp[i,j] for i,j in product(pop,repeat=2) if pp[i,j]["relation"]==rel]
                c = [r["cosine"] for r in parts if r["cosine"] is not None]
                relations.append(dict(**kk,scope=scope,relation=rel,**summary(parts),
                                      defined_cos=len(c),cosine=avg(c),
                                      aligned=sum(v>0 for v in c),conflict=sum(v<0 for v in c),
                                      orthogonal=sum(v==0 for v in c)))
    require((len(tables),len(relations))==(5184,288),"aggregate denominators")
    return tables,relations
