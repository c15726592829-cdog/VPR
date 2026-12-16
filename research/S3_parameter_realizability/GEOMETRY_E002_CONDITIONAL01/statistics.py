"""Aggregate by training replicate. Resampling never treats the fixed test grid as iid."""
from collections import defaultdict
from itertools import pairwise
import numpy as np
from .policy import ensure

FIELDS = ("success","shortfall","feasible","hit","cost","gap","fallback")
BASELINES = {"C1":"LEVEL_0.90","C2":"STATE","C3":"FIXED","C4":"STATIC"}


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["m"],row["case"],row["method"]].append(row)
    seeds,summary,hit = [],[],{}
    for (m,case,method),items in groups.items():
        key = dict(m=m,case=case,method=method)
        n = 60 if case=="C3" else 10
        ensure(len(items)==64*n and all(r["rep"]==i%64 for i,r in enumerate(items)),"pairing")
        fields = FIELDS+(("switch",) if case=="C4" else ())
        data = np.array([[r[f] for f in fields] for r in items]).reshape(n,64,len(fields))
        vals = data.mean(0)
        hit[m,case,method] = vals[:,fields.index("hit")]
        for r,a in enumerate(vals):
            seeds.append(dict(**key,rep=r,planned=n,**dict(zip(fields,a))))
        valid = [r["gap"] for r in items if r["feasible"]]
        summary.append(dict(**key,n=len(items),feasible_n=len(valid),
                            feasible_excess=np.mean(valid) if valid else None,
                            **dict(zip(fields,vals.mean(0)))))
    return seeds,summary,hit


def contrasts(cfg,hit):
    setup = cfg["bootstrap"]
    idx = np.random.default_rng(setup["seed"]).integers(0,64,(setup["count"],64),dtype=np.int64)
    rows = []
    for m in cfg["m"]:
        for case,ref in BASELINES.items():
            full = hit[m,case,"FULL"]
            comparators = [ref,"ADD","KERNEL","PAD"]+(["FLIP"] if case=="C4" else [])
            for other in comparators:
                vec = full-(.9 if other.startswith("LEVEL") else hit[m,case,other])
                lo,hi = np.quantile(vec[idx].mean(1),setup["quantiles"])
                primary = int(m==cfg["primary_m"] and other==ref)
                outcome = "POSITIVE" if lo>0 else "NEGATIVE" if hi<0 else "INCONCLUSIVE"
                rows.append(dict(m=m,case=case,comparison="FULL-"+other,primary=primary,
                                 estimate=vec.mean(),low=lo,high=hi,sign=outcome))
    return rows


def budget(records,oracles):
    groups = defaultdict(dict)
    optimal = {}
    for x in oracles:
        if x["case"]=="C3":
            optimal[x["i"],x["rho"],x["cap"]] = x["oracle"]
    for x in records:
        if x["case"]=="C3":
            groups[x["m"],x["method"]][x["i"],x["rho"],x["cap"],x["rep"]] = x
    settings,edges = [],[]
    rho = [740,850,950]
    changes = [((a,b),(u,b)) for a,u in pairwise(rho) for b in [0,1]]
    changes += [((a,0),(a,1)) for a in rho]
    for (m,method),mapping in groups.items():
        for floor in rho:
            for cap in [0,1]:
                part = [r for r in mapping.values() if r["rho"]==floor and r["cap"]==cap]
                ensure(len(part)==640,"budget grid")
                settings.append(dict(m=m,method=method,rho=floor,cap=cap,n=len(part),
                                     **{k:np.mean([r[k] for r in part]) for k in FIELDS}))
        for (a,b),(u,v) in changes:
            truth,changed,correct = [],[],[]
            for (q,h,c,r),x in mapping.items():
                if (h,c)==(a,b):
                    y = mapping[q,u,v,r]
                    truth.append(optimal[q,h,c]!=optimal[q,u,v])
                    changed.append(x["route"]!=y["route"])
                    correct.append(x["hit"]*y["hit"])
            joint = np.logical_and(truth,changed)
            edges.append(dict(m=m,method=method,rho0=a,cap0=b,rho1=u,cap1=v,n=len(truth),
                              oracle_switch=sum(truth),switch=sum(changed),both_switch=joint.sum(),
                              both_hit=sum(correct)))
    return settings,edges
