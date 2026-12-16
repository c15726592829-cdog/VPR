"""Small bounded path-cost controls. Each simulated batch has fixed success count m."""
import numpy as np
from .energy import FIELDS, decomposition, near, must


def scenario(name):
    t = np.zeros((8,8))
    r = np.full(8,4.)
    if name in ("shared","mixed","unequal_noise"):
        t[:,0] = 2.
    if name in ("domain","mixed","unequal_noise"):
        t[:,1] = np.repeat([2.,-2.],4)
    if name in ("residual","mixed","unequal_noise"):
        t[:,2] = [2.,-2.]*4
    if name=="orthogonal":
        t = 2*np.eye(8)
    if name=="unequal_noise":
        r[-1] = 16.
    return t,r


def truth(t,r,m,duplicate):
    d = t.shape[1]
    cross = t@t.T
    a = np.diag(cross)
    V = a+r*r
    noise = (d*V-a)/m+(d*V+a)/(m*(m-1))
    if duplicate:
        cross = cross + np.diag(noise)
    return decomposition(cross,a+noise,np.arange(8)//4)


def simulate(cfg,monitor):
    q = cfg["synthetic"]
    rows,stats = [],[]
    for j,name in enumerate(q["cases"]):
        t,r = scenario(name)
        dup = name=="duplicated"
        for m in q["m"]:
            gen = np.random.default_rng(np.random.SeedSequence([q["seed"],j,m]))
            target,naive = truth(t,r,m,dup),truth(t,r,m,False)
            series = []
            for offset in range(0,q["reps"],q["block"]):
                x = 2*gen.integers(2,size=(q["block"],2,8,m,9),dtype=np.int8).astype(float)-1
                if dup:
                    x[:,1] = x[:,0]
                z = x[...,:8]
                c = 128.-np.einsum("biqmd,qd->biqm",z,t)+x[...,8]*r[:,None]
                a,b = np.einsum("biqm,biqmd->ibqd",c.mean(3,keepdims=True)-c,z)/(m-1)
                vals = decomposition(a@b.swapaxes(1,2),((a*a+b*b)/2).sum(2),np.arange(8)//4)
                near(vals["N"],np.square(a-b).sum(2).mean(1)/2,"noise identity")
                near(vals["P"],vals["S"]-vals["H"]/7,"off diagonal")
                matrix = np.column_stack([vals[k] for k in FIELDS])
                series.extend(matrix)
                rows.extend(dict(case=name,m=m,rep=offset+i,**dict(zip(FIELDS,line)))
                            for i,line in enumerate(matrix))
            for key,seq in zip(FIELDS,np.array(series).T):
                se = np.std(seq,ddof=1)/np.sqrt(len(seq))
                mu = target[key]
                bias = seq.mean()-mu
                lo,median,hi = np.quantile(seq,[.025,.5,.975])
                stats.append(dict(case=name,m=m,field=key,n=len(seq),truth=mu,
                    independent_reference=naive[key],estimate=seq.mean(),bias=bias,
                    rmse=np.sqrt(np.mean((seq-mu)**2)),se=se,q025=lo,median=median,q975=hi,
                    negative=int((seq<0).sum()),flag="CHECK" if abs(bias)>5*se+1e-8 else "OK"))
        monitor("control",len(rows))
    must(len(rows)==24576 and len(stats)==192,"synthetic grid")
    return rows,stats
