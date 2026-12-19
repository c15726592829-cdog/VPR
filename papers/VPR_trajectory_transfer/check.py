"""Second implementation of the point diagnostics and bootstrap. No generation."""
import math
import statistics
import sys
from pathlib import Path
import json
import numpy as np

def load(p):
    return json.loads(p.read_bytes())

folder=Path(sys.argv[1])/"validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/export"
test=load(folder/"test.json")
result=load(Path("diagnostic.json"))
pairs={}
for row in test:
    key=(row["ds"], row["id"])
    pairs.setdefault(key,{})[row["rep"],row["a"]]=row["v0"],row["v1"],row["out"]+row["input"]
assert len(pairs)==384 and all(len(d)==8 for d in pairs.values())

def reweight(items,b):
    # Exponential scores normalized using a shift, without vectorization.
    success=[v[2] for v in items if v[0]]
    p=1/len(items)
    if not success:
        return [p]*len(items)
    f=lambda c: math.exp((min(success)-c)/b)
    h=statistics.mean(f(c) for c in success)
    return [p*f(c)/h if v else p for v,_,c in items]

def effect(w,x):
    return [math.fsum((t-1/len(x))*a[j] for t,a in zip(w,x)) for j in range(3)]

def eq(a,b):
    assert np.max(np.abs(np.array(a)-np.array(b))) < 1e-9

err=[]
gen=np.random.Generator(np.random.PCG64(295331153913261361))
ix=np.hstack([gen.integers(192,size=(10000,192))+o for o in (0,192)])
for b in (32,64,128):
    all_rows=[]
    for q,t in sorted(pairs.items()):
        r0=[t[0,a] for a in range(4)]
        r1=[t[1,a] for a in range(4)]
        u,v=reweight(r0,b),reweight(r1,b)
        same=np.mean([effect(u,r0),effect(v,r1)],axis=0)
        cross=np.mean([effect(v,r0),effect(u,r1)],axis=0)
        # Pairwise vote transfers from successful slow actions to successful fast ones.
        assert abs(same[0])<1e-12 and same[2]<1e-10
        all_rows.append([same,cross,cross-same])
    for i,name in enumerate(("same","fresh","fresh_minus_same")):
        rows=np.array(all_rows)[:,i,:]
        reported=result["paired"][str(b)][name]
        eq(rows.mean(0),reported["mean"])
        for j in range(3):
            q=np.percentile(rows[:,j][ix].mean(axis=1),[2.5,97.5])
            eq(q,np.array(reported["ci95"])[:,j])
            err.append(float(np.max(np.abs(q-np.array(reported["ci95"])[:,j]))))
pooled=[]
for q,t in sorted(pairs.items()):
    per=[t[r,a] for a in range(4) for r in range(2)]
    w=reweight(per,64)
    proj=[.5*(w[i-i%2]+w[i-i%2+1]) for i in range(8)]
    pooled.append([effect(w,per),effect(proj,per)])
for val,k in zip(np.mean(pooled,axis=0),["ideal","action_only"]):
    eq(val,result["projection"][k]["mean"])
print("Cross-check passed for 384 question clusters, 3 strengths and 27 paired intervals.")
print("Largest absolute endpoint difference", max(err))
print("Eight-slot ideal and projected point estimates agree.")
