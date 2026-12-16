"""Same external metric for unseen-question and known-question predictions."""
from collections import defaultdict
import csv
import gzip
import io
from itertools import product
import numpy as np
from ..GEOMETRY_E002_GENERALIZATION01.core import normalize, split, sha
from ..GEOMETRY_E002_GENERALIZATION01.study import git
from .panel import geo_from, success
from .energy import covariance, near, must


def anchors(cfg):
    raw = git("show",cfg["base"]+":"+cfg["anchor"])
    must(sha(raw)==cfg["anchor_sha256"],"prior predictions")
    out = {}
    for r in csv.DictReader(io.StringIO(gzip.decompress(raw).decode())):
        if r["method"] in ("A_ONLY","B_ONLY") and r["mode"]=="LOO":
            out[int(r["fold"]),r["metric"],r["label"],int(r["d"]),r["target"],r["method"][0]] = r
    must(len(out)==1152,"anchor grid")
    return out


def train(source,names,domain,label,d,metric,f):
    C,idx = split(f)
    geo = geo_from([source[k] for k in sorted(source)],C,label,d,metric)
    good = {}
    for i in sorted(source):
        pools = success(source[i],label,idx,d)
        if min(len(c) for c,z in pools)>=2:
            good[i] = [geo.K@covariance(c,z) for c,z in pools]
    same = {i:x for i,x in good.items() if names[i]==domain}
    must(good and same,"empty source")
    return geo,good,same,np.mean(list(good.values()),0),np.mean(list(same.values()),0)


def outcome(geo,t,row,lab,b,d):
    if t is None:
        return dict(status="NO_PREDICTOR")
    g = covariance(*success(row,lab,np.arange(32),d)[b])
    v = normalize(t,geo)
    fit = t @ geo.F @ t
    inner = t @ geo.F @ (geo.K@g) if g is not None else None
    out = dict(fit=fit,inner=inner,J=2*inner-fit if g is not None else None)
    if v is None:
        return dict(**out,status="ZERO_DIRECTION")
    z,c,y = row["score"][b,:,:d],row["cost_tokens"][b],row[lab][b]
    scores = z @ v
    dp = (scores*y).mean()
    k = np.mean(scores**2)/2
    T = g@v if g is not None else None
    return dict(**out,status="OK" if g is not None else "NO_TARGET",T=T,
                U=np.mean((c.mean()-c)*scores),s=dp,L=max(-dp,0.),k=k,
                Tstar=T*np.sqrt(.01/k) if T is not None and k>1e-20 else None,
                C_dp=geo.g@v,C_kl=v@geo.F@v/2)


def summarize(cfg,rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("fold","metric","label","d","method"))].append(row)
    out = []
    for (f,metric,lab,d,method),items in groups.items():
        for scope in ("FULL12","TEN"):
            select = [q for q in items if scope=="FULL12" or int(q["target"][1:]) in cfg["ten"]]
            p = dict(fold=f,metric=metric,label=lab,d=d,method=method,scope=scope,
                     targets=len(select)//2,planned=len(select))
            for col in ("fit","inner","J","T","Tstar","s","L","k","U","delta_J","delta_T"):
                v = [r[col] for r in select if r.get(col) is not None]
                p["n_"+col] = len(v)
                p[col] = float(np.mean(v)) if v else None
            p["complete"] = int(p["planned"]==p["n_J"]==p["n_T"])
            for col in ("J","T","delta_J"):
                p["positive_"+col] = sum(r.get(col) is not None and r[col]>0 for r in select)
            out.append(p)
    return out


def predict(cfg,names,db,monitor):
    old,rows,worst = anchors(cfg),[],0.
    for f,metric,lab,d in product(cfg["folds"],["EQ","RIDGE"],cfg["labels"],cfg["dimensions"]):
        _,idx = split(f)
        for held in sorted(db):
            source = {x:q for x,q in db.items() if x!=held}
            geo,good,same,global_pred,domain = train(source,names,names[held],lab,d,metric,f)
            test = db[held]
            grads = success(test,lab,idx,d)
            for j,side in enumerate("AB"):
                ref = old.pop((f,metric,lab,d,held,side))
                z = covariance(*grads[j])
                local = geo.K@z if z is not None else None
                candidates = {"GLOBAL":global_pred[j],"DOMAIN":domain[j],"SELF":local,
                              "HALF":(local+global_pred[j])/2 if local is not None else None}
                for method in cfg["predictors"]:
                    r = outcome(geo,candidates[method],test,lab,1-j,d)
                    if method=="GLOBAL":
                        base = r.copy()
                        for col in ("T","U","L","s","k","Tstar","D"):
                            value = r.get(col) if col!="D" or "k" not in r else abs(r["k"]-.01)
                            prev = ref[col+"_"+"BA"[j]]
                            if prev:
                                worst = max(worst,near(value,float(prev),"GENERALIZATION01 "+col))
                            else:
                                must(value is None,"prior missing")
                    for k in ("J","T"):
                        matched = r.get(k) is not None and base.get(k) is not None
                        r["delta_"+k] = r[k]-base[k] if matched else None
                    rows.append(dict(fold=f,metric=metric,label=lab,d=d,target=held,
                        fit_batch=side,eval_batch="BA"[j],method=method,eligible=".".join(good),
                        domain=".".join(same),**r))
    table = summarize(cfg,rows)
    must(not old and len(rows)==4608 and len(table)==384,"prediction grid")
    monitor("prediction",len(rows))
    return {"predictions.csv.gz":rows,"prediction_summary.csv":table},worst
