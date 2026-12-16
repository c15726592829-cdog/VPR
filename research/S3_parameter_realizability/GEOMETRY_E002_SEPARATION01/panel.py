"""Fixed-panel energy profiles, without direction normalization or sample substitution."""
from itertools import product

import numpy as np

from ..GEOMETRY_E002_GENERALIZATION01.core import geometry, split
from .energy import decomposition, covariance, pooled, near, must


def geo_from(source,idx,label,d,metric):
    z = np.vstack([r["score"][:,idx,:d].reshape(-1,d) for r in source])
    y = np.hstack([r[label][:,idx].ravel() for r in source])
    return geometry(z,y,metric)


def success(row,label,idx,d):
    parts = []
    for batch in range(2):
        ids = idx[row[label][batch,idx]>0]
        parts.append((row["cost_tokens"][batch,ids],row["score"][batch,ids,:d]))
    return parts


def both(parts,W):
    # W maps one gradient into coordinates whose dot products equal the desired inner product.
    a,b = (covariance(c,z)@W.T for c,z in parts)
    c = np.concatenate([c for c,z in parts])
    z = np.vstack([z for c,z in parts])
    pooled_mean,diag,fit = pooled(c,z@W.T,len(parts[0][0]))
    return a,b,pooled_mean,diag,fit


def component_rows(key,names,groups,stats,detail,matrix):
    result = []
    a,b,u,diag,energies = [np.array(xs) for xs in zip(*(stats[i] for i in names))]
    for typ in ("OBS","EXACT"):
        if typ=="OBS":
            cross = a @ b.T
            energy = np.sum(a*a+b*b,axis=1)*.5
        else:
            cross = u @ u.T
            np.fill_diagonal(cross,diag)
            energy = energies
        vals = decomposition(cross,energy,groups)
        near(vals["E"],vals["S"]+vals["G"]+vals["Q"]+vals["N"],"energy identity")
        near(vals["P"],vals["S"]-vals["H"]/(len(names)-1),"other identity")
        if typ=="OBS":
            near(vals["N"],np.square(a-b).sum()/(2*len(names)),"noise")
        symmetric = (cross+cross.T)/2
        row = dict(**key,allocation=typ)
        for i,x in enumerate(names):
            self_term = cross[i,i]
            s = symmetric[i].mean()
            sub = symmetric[i,groups==groups[i]].mean()
            detail.append(dict(**row,question=x,S=s,G=sub-s,Q=self_term-sub,H=self_term-s,
                D=self_term,N=energy[i]-self_term,E=energy[i],
                P=np.delete(symmetric[i],i).mean()))
            for j,y in enumerate(names):
                matrix.append(dict(**row,left=x,right=y,cross=cross[i,j]))
        result.append(dict(**row,status="OK",missing="",**vals))
    return result


def panel(cfg,names,db,monitor):
    rows,detail,matrix,support = [],[],[],[]
    settings = [(-1,"I")]+list(product(cfg["folds"],["EQ","RIDGE"]))
    for (f,metric),lab,d in product(settings,cfg["labels"],cfg["dimensions"]):
        key = dict(fold=f,metric=metric,label=lab,d=d)
        if f==-1:
            idx = np.arange(32)
            W = np.eye(d)
        else:
            C,idx = split(f)
            geo = geo_from([db[k] for k in sorted(db)],C,lab,d,metric)
            W = np.linalg.cholesky(geo.F).T @ geo.K
        stats = {}
        for x in sorted(db):
            pools = success(db[x],lab,idx,d)
            m,n = map(lambda p:len(p[0]),pools)
            support.append(dict(**key,question=x,nA=m,nB=n,available=int(min(m,n)>=2)))
            if min(m,n)>=2:
                stats[x] = both(pools,W)
        for scope,ids in (("FULL12",sorted(db)),("TEN",[f"X{k:02}" for k in cfg["ten"]])):
            base = dict(**key,scope=scope,n=len(ids))
            missing = [i for i in ids if i not in stats]
            if missing:
                rows.extend(dict(**base,allocation=typ,status="NOT_ESTIMABLE",missing=".".join(missing))
                            for typ in ("OBS","EXACT"))
            else:
                groups = np.array([names[x] for x in ids])
                rows.extend(component_rows(base,ids,groups,stats,detail,matrix))
    count = sum(r["n"] for r in rows if r["status"]=="OK")
    must(len(rows)==216 and len(detail)==count and len(support)==648,"energy grid")
    monitor("decompositions",len(rows))
    return {"components.csv":rows,"support.csv":support,"by_question.csv":detail,"cross.csv.gz":matrix}
