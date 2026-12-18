"""Post hoc only. Project archived warm policies onto unrestricted history tables.
No training, hyperparameter selection or new feedback.
"""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from .verify import predict, empirical_worlds, true_worlds, paths, enumerate_values, must


def project(p, grid, worlds):
    """Build Q* over successful and failed terminals, then match Q* action conditionals."""
    n = len(grid)
    success = np.zeros((n,10,2))
    total = np.zeros_like(success)
    depth = np.array([0,1,1,1,2,2,2,2,2,2])
    for h,v,m,y in worlds:
        for node,z in zip((0,1+h,4+2*h+v),paths(p,h,v),strict=True):
            total[:,node] += z[0]*m[:,None]
            success[:,node] += z[0]*m[:,None]*y
    cost = grid[:,1,None,None]*depth[None,:,None]/1000
    aggregate = lambda x: x.sum((1,2))
    wins = aggregate(success)
    start_fee = aggregate(total*cost)
    tilted = success*np.exp(-10*cost)
    tilted *= (wins/aggregate(tilted))[:,None,None]
    target = total-success+tilted
    must(np.max(abs(aggregate(target)-1)) < 1e-12 and np.max(abs(aggregate(tilted)-wins))<1e-12,"tilt")
    flow = np.zeros((n,10,3))
    flow[:,:,:2] = target
    flow[:,0,2] = aggregate(target[:,1:])
    for j in range(3):
        flow[:,1+j,2] = aggregate(target[:,4+2*j:6+2*j])
    tab = np.divide(flow,flow.sum(2,keepdims=True),out=p[0].copy(),where=flow.sum(2,keepdims=True)>0)
    actual = enumerate_values(tab[None],grid,worlds)[0][0]
    # KL(Q*||Q_tab) = KL(Q*||Q_base) - sum_s Q*(s) KL(tab||pi0).
    def entropy(m,q):
        use = m>0
        must(np.all(q[use]>0),"support")
        return np.where(use,m*np.log(np.divide(m,q,out=np.ones_like(m),where=use)),0)
    full = aggregate(entropy(tilted,success))
    explained = aggregate(entropy(flow,p[0]*flow.sum(2,keepdims=True)))
    residual = full-explained
    # Independent chain decomposition on actual terminal observations (stop action, R).
    new_s = np.zeros_like(success)
    new_t = np.zeros_like(success)
    for h,v,m,y in worlds:
        for node,z in zip((0,1+h,4+2*h+v),paths(tab[None],h,v),strict=True):
            new_t[:,node] += z[0]*m[:,None]
            new_s[:,node] += z[0]*m[:,None]*y
    direct = aggregate(entropy(tilted,new_s)+entropy(total-success,new_t-new_s))
    must(min(residual)>-1e-12 and max(abs(residual-direct))<1e-12, "KL identity")
    return dict(start_s=wins,start_c=start_fee,ideal_dc=aggregate(target*cost)-start_fee,
                projection_ds=actual[:,0]-wins,projection_dc=actual[:,1]-start_fee,
                kl_full=full,kl_actions=explained,kl_residual=residual,kl_check=np.abs(residual-direct))


def describe(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows = []
    from itertools import product
    grid = np.array(list(product([-10,-8,-6,-4,-2,2,4,6,8,10],[20,60,120],[1,2])))
    feedback = np.load(root/"feedback.npz",allow_pickle=False)["counts"]
    with np.load(root/"synthetic_actors.npz",allow_pickle=False) as archive:
        init = [archive["snapshot"+str(i)] for i in range(4)]
    for rep in range(64):
        p = predict([a[rep] for a in init],grid)[0]
        for law,worlds in [("fit",empirical_worlds(feedback[rep,0])),("known",true_worlds(grid,False))]:
            d = project(p,grid,list(worlds))
            for j,(i,l,b) in enumerate(grid):
                rows.append(dict(law=law,rep=rep,i=int(i),l=int(l),b=int(b),**{k:v[j] for k,v in d.items()}))
    summary = dict(scope="POST_HOC_DIAGNOSTIC_ONLY",reference="warm start on source grid")
    for law in ("fit","known"):
        group = [s for s in rows if s["law"]==law]
        summary[law] = {k:float(np.mean([s[k] for s in group])) for k in d}
        summary[law].update(n=len(group),residual_above_1e_10=sum(int(s["kl_residual"]>1e-10) for s in group),
                            max_error=float(max(s["kl_check"] for s in group)))
    with (dest/"projection.csv").open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (dest/"posthoc.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(summary))


if __name__=="__main__":
    describe(*map(Path,sys.argv[1:]))
