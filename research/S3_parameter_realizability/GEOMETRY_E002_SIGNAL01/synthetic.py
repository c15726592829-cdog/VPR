"""Exact reference moments and independently generated finite-support controls."""
from fractions import Fraction as Q
from itertools import product
from math import comb
import numpy as np
from .common import check, require, stats, write, dump


def signs():
    return np.array([[(-1)**((u & j).bit_count()) for j in range(1,66)]
                     for u in range(128)], dtype=float)


def variance(m, d, a, r):
    return (d*(a*a+r*r) - (m-2)*a*a/m)/(m-1)


def exhaustive():
    """Check the covariance trace for two scores and one spare independent sign."""
    states = list(product((-1,1),repeat=3))
    result = {}
    for m in (2,3,4):
        total, squares = 0, 0
        for seq in product(states, repeat=m):
            x,y,u = zip(*seq)
            cost = [128-2*i+4*j for i,j in zip(x,u)]
            def numerator(z):
                return sum(cost)*sum(z)-m*sum(c*s for c,s in zip(cost,z))
            s,t = numerator(x),numerator(y)
            total += s
            squares += s*s+t*t
        denom = m*(m-1)
        mean = Q(total, denom*8**m)
        trace = Q(squares, denom**2*8**m)-mean*mean
        require(mean==2 and trace==variance(Q(m),2,Q(2),Q(4)), "exact enumeration")
        result[m]=dict(outcomes=8**m,mean=str(mean),variance_trace=str(trace))
    return result


def truth(pair,G,d):
    prob,noise = 1.,0.
    for a,r,p in pair:
        weights = [comb(G,m)*p**m*(1-p)**(G-m) for m in range(2,G+1)]
        prob *= sum(weights)**2
        noise += sum(w*variance(m,d,a,r) for m,w in enumerate(weights,2))/sum(weights)/4
    a,b = [x[0] for x in pair]
    S = ((a+b)/2)**2
    return dict(valid_probability=prob,S=S,N=noise,E=S+noise,diagonal=(a*a+b*b)/4,
                off=a*b/2)


def simulate(q,idx,G,pair,universe):
    """One stream per case, G and block. Coordinates are nested."""
    B=q["block"]
    require(q["reps"]%B==0, "block")
    a,r,p = np.array(pair,float).T[:,:,None]
    for block in range(q["reps"]//B):
        rng=np.random.Generator(np.random.PCG64(
            np.random.SeedSequence([q["seed"],idx,G,block])))
        shape=(B,2,2,G)
        ids=rng.integers(0,128,size=shape,dtype=np.int64)
        ok=rng.random(shape)<p
        m=ok.sum(-1)
        cost=128-a*universe[ids,0]+r*universe[ids,64]
        mu=(ok*cost).sum(-1)/np.maximum(m,1)
        w=(mu[...,None]-cost)*ok/np.maximum(m[...,None]-1,1)
        beta=np.einsum('...i,...ij->...j',w,universe[ids,:64])
        va,vb=beta.mean(axis=2).transpose(1,0,2)
        values=np.stack([va*va,vb*vb,va*vb,.5*(va-vb)**2,
                         (beta[:,0]*beta[:,1]).sum(1)/4],axis=-1)
        yield m,np.cumsum(values,axis=1)[:,np.array(q["d"])-1]


def evaluate(cfg,out,monitor):
    q=cfg["synthetic"]
    z=signs()
    check(z.mean(0),0,"score mean")
    check(z.T@z/128,np.eye(65),"true F")
    exact=exhaustive()
    moments=[]
    for case,pair in q["cases"].items():
        for j,(a,r,p) in enumerate(pair):
            c=128-a*z[:,0]+r*z[:,64]
            b=-(c-c.mean())@z[:,:64]/128
            check(b,np.eye(64)[0]*a,"truth")
            check(np.var(c),a*a+r*r,"cost variance")
            moments.append(dict(case=case,x=j,p=p,mean=c.mean(),var=np.var(c),
                                gradient_first=b[0],other_norm=np.linalg.norm(b[1:])))
    dump(out/"exact.json",dict(states=128,score_dim=64,F="I",moments=moments,small=exact))
    summary=[]
    # Counts cover all trials. Values contain only valid trials in mask order.
    store={}
    for i,(case,pair) in enumerate(q["cases"].items()):
        for G in q["G"]:
            counts,results=zip(*simulate(q,i,G,pair,z))
            m=np.concatenate(counts)
            ok=m.min(axis=(1,2))>=2
            X=np.concatenate(results)
            require(np.isfinite(X).all(), "simulated values")
            key=f"{case}_{G}"
            store[key+"_m"]=m.astype(np.uint8)
            store[key+"_valid"]=ok
            store[key+"_values"]=X[ok]
            for k,d in enumerate(q["d"]):
                ref=truth(pair,G,d)
                ea,eb,S,N,diag=X[ok,k,:].T
                E=(ea+eb)/2
                err=check(E,S+N,"energy identity")
                n=len(S)
                record=dict(case=case,G=G,d=d,reps=len(ok),valid=n,missing=len(ok)-n,
                            probability=ref["valid_probability"],identity_error=err)
                for field,x in dict(S=S,N=N,E=E,diagonal=diag,off=S-diag).items():
                    s=stats(x)
                    record[field+"_truth"]=ref[field]
                    record[field+"_mean"]=s["mean"]
                    record[field+"_positive"]=s["positive"]
                    record[field+"_q"]=s["q"]
                    if n>1:
                        se=np.std(x,ddof=1)/np.sqrt(n)
                        record[field+"_se"]=se
                        record[field+"_ci"]=[s["mean"]-1.96*se,s["mean"]+1.96*se]
                    if n<q["min_valid"]:
                        flag="LOW_SUPPORT"
                    else:
                        lim=q["reference_se"]*se if se else 1e-8*(1+abs(ref[field]))
                        flag="CHECK" if abs(s["mean"]-ref[field])>lim else "OK"
                    record[field+"_flag"]=flag
                summary.append(record)
            monitor("synthetic",len(summary))
    with (out/"synthetic_trials.npz").open("xb") as f:
        np.savez_compressed(f,**store)
    dump(out/"synthetic_summary.json",summary)
    write(out/"synthetic_summary.csv",
          [{k:v for k,v in row.items() if not k.endswith(("_q","_ci"))} for row in summary])
    return summary
