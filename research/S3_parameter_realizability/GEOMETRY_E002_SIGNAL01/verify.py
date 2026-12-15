"""Separate verifier for SIGNAL01. Uses frequency counts and normal equations.

No imports from SIGNAL01 analysis code. Run in a clean full repository.
"""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from collections import defaultdict
from fractions import Fraction

import numpy as np


START=time.process_time()
MAX=defaultdict(float)
BASE="3a556ae294f5110a604fc8b0ebca1496ccbf41e6"
FROZEN="8d5e1f455a83e9e99859af2d7e75432a63e96e9f"
EXEC="8f276d2fe6306cf0e80dc277925dad4a56337804"
STUDY="research/S3_parameter_realizability/GEOMETRY_E002_SIGNAL01"
DATA="930c2aba2fa638ab4b2daf4b25e5fb5892a029c0"
SHA="d79e27565aaaeba1c1bcf30079703c3872c9d2e6b985590a753150bbe224ab6a"


def must(condition, reason):
    if not condition:
        raise ValueError(reason)


def same(x, ref, key):
    x,y=np.array(x,float),np.array(ref,float)
    must(x.shape==y.shape,key+" shape")
    err=float(np.max(np.abs(x-y)/(1+np.abs(y)),initial=0))
    must(err<=1e-8, f"{key}: {err}")
    MAX[key]=max(MAX[key],err)


def blob(ref, path):
    return subprocess.check_output(["git","show",ref+":"+path])


def records(folder,filename):
    func=gzip.open if filename.endswith(".gz") else open
    with func(folder/filename,"rt",encoding="utf-8",newline="") as stream:
        yield from csv.DictReader(stream)


def read(folder,filename):
    return json.loads((folder/filename).read_bytes())


def prediction(pair,G,d):
    # Exact rational binomial weights. Equivalent one-coordinate variance
    # obtained using the order-two sample covariance kernel.
    probability=Fraction(1)
    N=Fraction(0)
    for a,r,p in pair:
        p=Fraction(p)
        weight=[Fraction(math.comb(G,m))*p**m*(1-p)**(G-m) for m in range(2,G+1)]
        probability*=sum(weight)**2
        for m,wt in enumerate(weight,2):
            A=d*(a*a+r*r)
            trace=Fraction(A-a*a,m)+Fraction(A+a*a,m*(m-1))
            N+=trace*wt/(4*sum(weight))
    a,b=pair[0][0],pair[1][0]
    return [float(probability),(a+b)**2/4,float(N),(a*a+b*b)/4,a*b/2]


def synthetic(folder,cfg):
    # Build the Sylvester array recursively. For each trial form a histogram of
    # successful atoms and compute covariances by weighted second moments.
    H=np.ones((1,1))
    for _ in range(7):
        H=np.block([[H,H],[H,-H]])
    x=H[:,1:65]
    table=read(folder,"synthetic_summary.json")
    must(len(table)==100,"synthetic plan")
    by={(r["case"],r["G"],r["d"]):r for r in table}
    valid=0
    with np.load(folder/"synthetic_trials.npz",allow_pickle=False) as raw:
        must(len(raw.files)==75,"archive arrays")
        for i,(case,pair) in enumerate(cfg["cases"].items()):
            cost=np.stack([128-a*x[:,0]+r*H[:,65] for a,r,p in pair])
            for G in (8,16,32,64,128):
                key=f"{case}_{G}"
                bins=[]
                for block in range(32):
                    rng=np.random.default_rng([20261215,i,G,block])
                    ids=rng.integers(128,size=(256,G))
                    passed=rng.uniform(size=(256,G)) < np.tile([u[2] for u in pair],128)[:,None]
                    indexed=ids+128*np.arange(256)[:,None]
                    bins.append(np.bincount(indexed[passed],minlength=256*128).reshape(64,2,2,128))
                h=np.concatenate(bins)
                m=h.sum(3)
                mask=(m>=2).all(axis=(1,2))
                valid+=4*int(mask.sum())
                must(np.array_equal(m,raw[key+"_m"]) and np.array_equal(mask,raw[key+"_valid"]),"counts")
                h=h[mask].astype(float)
                n=m[mask,...,None]
                beta=((h@x)*(h*cost).sum(3,keepdims=True)/n-(h*cost)@x)/(n-1)
                aa,bb=beta[:,0]/2,beta[:,1]/2
                saved=raw[key+"_values"]
                must(saved.shape==(len(aa),4,5),"trial order")
                for j,d in enumerate((8,16,32,64)):
                    a=aa[:,:,:d].sum(1)
                    b=bb[:,:,:d].sum(1)
                    ga=(a*a).sum(1)
                    gb=(b*b).sum(1)
                    S=(a*b).sum(1)
                    E=(ga+gb)/2
                    D=(aa[:,:,:d]*bb[:,:,:d]).sum((1,2))
                    same(saved[:,j],np.column_stack((ga,gb,S,E-S,D)),"trials")
                    r=by[case,G,d]
                    must(r["valid"]==len(a) and r["missing"]==2048-len(a),"valid trials")
                    same([r[k] for k in ("probability","S_truth","N_truth","diagonal_truth","off_truth")],
                         prediction(pair,G,d),"exact")
                    for f,y in dict(S=S,N=E-S,E=E,diagonal=D,off=S-D).items():
                        se=y.std(ddof=1)/math.sqrt(len(y))
                        same([r[f+"_mean"],r[f+"_se"],*r[f+"_ci"],*r[f+"_q"]],
                             [y.mean(),se,y.mean()-1.96*se,y.mean()+1.96*se,*np.percentile(y,[2.5,50,97.5])],"simulation")
                        flag="LOW_SUPPORT" if len(y)<100 else ("CHECK" if abs(y.mean()-r[f+"_truth"])>5*se else "OK")
                        must(r[f+"_flag"]==flag,"reference warning")
    return dict(replicate_cells=204800,valid=valid,summary_cells=len(by))


def read_arrays(cfg):
    raw=blob(DATA,cfg["path"])
    must(hashlib.sha256(raw).hexdigest()==SHA,"historical table")
    src=sorted(json.loads(raw),key=lambda r:(r["batch"],r["prefix_id"],r["rollout_index"]))
    def vector(k):
        return np.array([x[k] for x in src],float).reshape(2,12,32,-1)
    return vector("score"),vector("cost_tokens")[...,0],{lab:vector(lab)[...,0] for lab in ("V0","V1")}


def covariance(x,c,r):
    # Use one success as origin. Compute by subtracting the translation terms.
    out=np.zeros((2,12,64))
    for b in (0,1):
        for j in range(12):
            ix=r[b,j]>0
            m=ix.sum()
            if m<2:
                continue
            X,Y=x[b,j,ix],c[b,j,ix]
            dz=X-X[0]
            dc=Y-Y[0]
            out[b,j]=(dz.sum(0)*dc.sum()/m-dc@dz)/(m-1)
    return out


def solve(z,r,d,constrained):
    Z=z[...,:d].reshape(-1,d)
    F=Z.T@Z/len(Z)
    if not constrained:
        return np.linalg.solve(F,np.eye(d))
    g=r.reshape(-1)@Z/len(Z)
    L=np.block([[F,g[:,None]],[g[None,:],np.zeros((1,1))]])
    return np.linalg.solve(L,np.eye(d+1))[:d,:d]


def actual(folder,cfg):
    x,c,labels=read_arrays(cfg)
    obs=list(records(folder,"observed.csv"))
    swapped=list(records(folder,"exchanges.csv.gz"))
    must((len(obs),len(swapped))==(1314,18432),"denominators")
    groups=defaultdict(list)
    for row in obs+swapped:
        groups[(int(row["fold"]),int(row["G"]),int(row["rep"]),row["label"])].append(row)
    sup={(int(q["fold"]),int(q["G"]),int(q["rep"]),q["label"]):q for q in records(folder,"support.csv")}
    must(len(groups)==len(sup)==1050,"support coverage")
    pref={tuple(row[k] for k in ("fold","G","label","d","metric","scope","x")):row
          for row in records(folder,"prefix.csv")}
    original_prefixes=len(pref)
    valid=0
    normals={}
    summaries=defaultdict(list)
    for (f,G,rep,lab),items in groups.items():
        must(time.process_time()-START<3600,"verification budget")
        ref=np.where(np.arange(32)//8==f)[0]
        keep=np.where(np.arange(32)//8!=f)[0][:G]
        must(len(keep)==G and not set(ref)&set(keep),"split")
        masks=(np.zeros((12,32),int) if rep==-1 else
               np.random.default_rng([20261214,301,rep]).integers(2,size=(12,32)))
        idx=(np.stack([masks[:,keep],1-masks[:,keep]]),np.arange(12)[:,None],keep)
        R=labels[lab]
        z,y,r=x[idx],c[idx],R[idx]
        n=r.sum(2)
        sm=sup[f,G,rep,lab]
        same([[sm[f"{ab}{i:02}"] for i in range(12)] for ab in "AB"],n,"support")
        beta=covariance(z,y,r)
        usable=np.where(n.min(0)>=2)[0]
        names={("FULL12",tuple(range(12))),("TEN",tuple([*range(9),10]))}
        if rep==-1:
            names.add(("AVAILABLE",tuple(usable)))
        modes=["I"] if f==-1 else (["I","F","EQ"] if rep>=0 else ["I","F","EQ","EQ_LEFT","EQ_RIGHT","REUSE_A"])
        expect={(m,d,k) for m in modes for d in (16,32,64) for k,ids in names}
        for rec in items:
            d,tag,k=int(rec["d"]),rec["metric"],rec["scope"]
            expect.remove((tag,d,k))
            ids=list(dict(names)[k])
            must(rec["ids"]==".".join(map(str,ids)),"target")
            if rep>=0:
                summaries[f"{lab}/{k}/{tag}/{f}/{d}"].append(rec)
            if not ids or not set(ids)<=set(usable):
                must(rec["status"]=="NOT_ESTIMABLE" and not rec["S"],"missing treated as observed")
                continue
            must(rec["status"]=="OK","unexpected degeneracy")
            valid+=1
            mkey=(f,G,lab,d,tag)
            if mkey not in normals:
                if tag=="I":
                    normals[mkey]=np.eye(d)
                elif tag=="REUSE_A":
                    normals[mkey]=solve(z[0],r[0],d,True)
                else:
                    ix=ref[:4] if tag=="EQ_LEFT" else ref[4:] if tag=="EQ_RIGHT" else ref
                    normals[mkey]=solve(x[:,:,ix],R[:,:,ix],d,tag!="F")
            K=normals[mkey]
            a,b=beta[:,ids,:d]
            aa,bb=a.mean(0),b.mean(0)
            ea,eb=aa@K@aa,bb@K@bb
            D=(a@K@b.T)/len(ids)**2
            diag=np.trace(D)
            S=D.sum()
            E=(ea+eb)/2
            v=K@aa*math.sqrt(.02/ea)
            target=z[1,:,:,:d]@v
            rate=(target*r[1]).mean(1)
            all_cost=np.mean((y[1].mean(1,keepdims=True)-y[1])*target)
            data=dict(E_A=ea,E_B=eb,S=S,N=E-S,E=E,diagonal=diag,off=S-diag,ratio=S/E,
                cosine=S/math.sqrt(ea*eb),B_gain=bb@v,B_dp=rate.mean(),B_L=-np.minimum(rate,0).mean(),
                B_all=all_cost,B_kl=(target**2).mean()/2)
            same([rec[name] for name in data],list(data.values()),"real")
            if rep<0:
                for i,j in enumerate(ids):
                    pr=pref.pop((str(f),str(G),lab,str(d),tag,k,f"X{j:02}"))
                    same([pr[u] for u in ("nA","nB","source","target","self_term","B_gain","B_harm")],
                         [n[0,j],n[1,j],D[i].sum(),D[:,i].sum(),D[i,i],b[i]@v,max(-rate[j],0)],"prefix")
        must(not expect,"missing dimension")
    must(not pref,"unused prefixes")
    saved=read(folder,"exchange_summary.json")
    must(set(saved)==set(summaries),"exchange keys")
    for key,series in summaries.items():
        info=saved[key]
        must(len(series)==128,"masks")
        for name,tab in info.items():
            if not isinstance(tab,dict):
                continue
            arr=[float(r[name]) for r in series if r[name]]
            must(len(arr)==tab["valid"] and sum(a>0 for a in arr)==tab["positive"]
                 and sum(a<0 for a in arr)==tab["negative"],"signs")
            if arr:
                same([tab["mean"],*tab["q"]],[math.fsum(arr)/len(arr),*np.percentile(arr,[2.5,50,97.5])],"resplit")
    return dict(cells=len(obs)+len(swapped),valid=valid,prefixes=original_prefixes,summary_groups=len(summaries))


def main(folder):
    meta=read(folder,"provenance.json")
    cfg=json.loads(blob(FROZEN,STUDY+"/design.json"))
    must(meta["config"]==cfg and meta["execution_commit"]==EXEC and cfg["base"]==BASE,"lineage")
    results=dict(synthetic=synthetic(folder,cfg["synthetic"]),real=actual(folder,cfg))
    print(json.dumps(dict(status="PASS",method="histograms, rational references, translated covariances, KKT",
                     **results,max_scaled_errors=dict(MAX),cpu_seconds=time.process_time()-START),indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
