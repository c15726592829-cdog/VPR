"""Independent E002 archive verifier. No imports from the execution code.

For the observed full-rank designs use Cholesky, least squares and bounded-variable
least squares. Replay every resampled A fit and B evaluation. No output writes.
"""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import lsq_linear

DIMS = (16, 32, 64)
KEYS = ("W3-W0", "W3", "L4-L3", "L5-L3")
START = time.process_time()


def test(value, tag):
    if not value:
        raise ValueError(tag)


def residual(a, b, tag):
    err = float(np.max(np.abs(a-b) / (1+np.abs(b))))
    test(err <= 1e-8, tag)
    return err


def matrix(table, label, batch, ix):
    r = np.array([[table[x, batch, int(i)] for i in selection] for x, selection in enumerate(ix)],
                 dtype=object)
    scores = np.array([v["score"] for v in r.ravel()])
    success = np.array([int(v[label]) for v in r.ravel()]).reshape(ix.shape)
    cost = np.array([v["cost_tokens"] for v in r.ravel()]).reshape(ix.shape)
    return scores, success, cost


def within(R,C):
    n = R.sum(axis=1)
    m = (R*C).sum(axis=1)/np.maximum(n,1)
    return R*(m[:,None]-C)


def predict(A, B, d):
    X, r, c = A
    Y, s, k = B
    X, Y = X[:,:d], Y[:,:d]
    w = within(r,c)
    f = r*(c[r==1].mean()-c)
    f -= f.mean(axis=1, keepdims=True)
    h = np.column_stack([f.ravel(), w.ravel(), (f-w).ravel()])
    L = np.linalg.cholesky((X.T@X)/len(X))
    u, v, j = np.linalg.solve(L, X.T@h/len(X)).T
    G = (X*r.reshape(-1,1)).reshape(12,-1,d).mean(axis=1)
    D = np.linalg.solve(L, G.T)
    row = D.mean(axis=1)
    eq = lambda x: x-row*(row@x)/(row@row)
    normal = np.linalg.norm(D,axis=0)
    D = D[:,normal>1e-10]/normal[normal>1e-10]
    prefix = v - D@np.linalg.lstsq(D,v,rcond=1e-10)[0]
    dual = lsq_linear(D, -v, bounds=(0., np.inf), method="bvls", tol=1e-13, max_iter=300)
    test(dual.success, "BVLS")
    cone = v + D@dual.x
    Z = np.column_stack([eq(u),v,eq(j),eq(v),prefix,cone])
    V = np.linalg.solve(L.T,Z)
    norms = np.sqrt(np.mean((X@V)**2,axis=0))
    test(np.min(norms)>1e-10,"Unexpected zero direction in this archive")
    V *= math.sqrt(.02)/norms
    T = (Y@V).reshape(12,-1,6)
    U = T-T.mean(axis=1,keepdims=True)
    rates = (T*s[:,:,None]).mean(axis=1)
    total = (s*(k[s==1].mean()-k)).ravel()@U.reshape(-1,6)/s.sum()
    wb = within(s,k).ravel()@T.reshape(-1,6)/s.sum()
    return dict(A_W=w.ravel()@(X@V)/r.sum(),W=wb,J=total-wb,conditional=total,
                L=np.where(rates<0,-rates,0).mean(axis=0),worst=rates.min(axis=0),
                dp=rates.mean(axis=0),all_cost= -k.ravel()@U.reshape(-1,6)/s.size,
                kl=0.5*np.mean(T**2,axis=(0,1)))


def indices(rep, g, nested):
    full = np.tile(np.arange(32),(12,1))
    if not nested:
        return [np.random.default_rng([20261214,1,rep,b]).integers(32,size=(12,32)) for b in (0,1)]
    if rep == -1:
        return full[:,:g],full
    ix = full.copy()
    for x in range(12):
        for p in range(2):
            ids = np.arange(p,32,2)
            np.random.default_rng([20261214,2,rep,x,p]).shuffle(ids)
            ix[x,p::2]=ids
    return np.sort(ix[:,:g],axis=1),full


def check_table(folder, data, nested):
    name = "nested" if nested else "bootstrap"
    high = 0.
    refs = {}
    sizes = [(-1,g) for g in (8,16,24,32)] + [(rep,g) for rep in range(100) for g in (8,16,24)]
    if not nested:
        sizes = [(rep,32) for rep in range(2000)]
    with gzip.open(folder/(name+".csv.gz"),"rt",encoding="utf8") as stream:
        norm = csv.DictReader(stream)
        for rep,g in sizes:
            test(time.process_time()-START < 3600, "independent CPU limit")
            a,b = indices(rep,g,nested)
            for label in ("V0","V1"):
                A = matrix(data,label,"A",a)
                B = matrix(data,label,"B",b)
                values = []
                for d in DIMS:
                    calc = predict(A,B,d)
                    records = [next(norm) for _ in range(6)]
                    for i,item in enumerate(records):
                        test((item["label"],int(item["d"]),int(item["rep"]),item["method"],item["status"],
                              int(item.get("G",32)),int(item["rank"]),int(item["A_success"]),int(item["B_success"])) ==
                             (label,d,rep,"D"+str(i),"OK",g,d,int(A[1].sum()),int(B[1].sum())), "key or support")
                    for field, target in calc.items():
                        high = max(high, residual(np.array([float(t[field]) for t in records]),target,
                                                   (name,rep,label,d,field)))
                    W, L = calc["W"],calc["L"]
                    values.append([W[3]-W[0], W[3], L[4]-L[3], L[5]-L[3]])
                if not nested:
                    refs[rep,label] = np.mean(values,axis=0)
        test(next(norm,None) is None, "unexpected extra rows")
    return {"cells":len(sizes)*36, "max_scaled_error":high}, refs


def percentile(vals, q):
    t = sorted(vals)
    i = (len(t)-1)*q
    return t[math.floor(i)]*(1-i%1)+t[math.ceil(i)]*(i%1)


def main(folder):
    ref = "930c2aba2fa638ab4b2daf4b25e5fb5892a029c0"
    path = "validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001/final/labeled_score_dataset.json"
    raw = subprocess.check_output(["git","show",ref+":"+path])
    test(hashlib.sha256(raw).hexdigest()=="d79e27565aaaeba1c1bcf30079703c3872c9d2e6b985590a753150bbe224ab6a","input")
    data={(int(x["prefix_id"][1:]),x["batch"],x["rollout_index"]):x for x in json.loads(raw)}
    res,refs=check_table(folder,data,False)
    nested,_=check_table(folder,data,True)
    high = 0.
    intervals = 0
    stored = json.loads((folder/"bootstrap_summary.json").read_bytes())["paired"]
    samples=defaultdict(list)
    with gzip.open(folder/"paired.csv.gz","rt",encoding="utf8") as stream:
        for record in csv.DictReader(stream):
            label = record["label"]
            point = refs.pop((int(record["rep"]),label))
            high = max(high,residual(np.array([float(record[k]) for k in KEYS]),point,"pairing"))
            for k,val in zip(KEYS,point,strict=True):
                samples[label,k].append(val)
    test(not refs and len(samples)==8, "paired coverage")
    for (label,k), values in samples.items():
        test(len(values)==stored[label][k]["valid"]==2000,"valid replicates")
        ci = [percentile(values,p) for p in (.00625,.99375)]
        high = max(high,residual(np.array(ci),np.array(stored[label][k]["interval"]),"endpoints"))
        intervals+=1
    print(json.dumps(dict(status="PASS",inputs_sha256=hashlib.sha256(raw).hexdigest(),
                          method="Cholesky + equality least squares + BVLS, independent order statistics",
                          bootstrap=res,nested=nested,paired_checks=16000,paired_interval_checks=intervals,
                          max_paired_scaled_error=high,cpu_seconds=time.process_time()-START),indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
