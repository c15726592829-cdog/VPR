"""Offline only. Enumerate hidden conditions and integrate all policy choices."""
from collections import defaultdict
from itertools import product
import numpy as np
from .actor import catalogue,forward,require


def oracle(i,l,b):
    gain = abs(i)*27/1000
    fee = l/1000
    fixed = [0.,.4*gain-fee]+([gain-2*fee] if b==2 else [])
    if b==1:
        ask = fixed[1]
    else:
        ask = .5*max(0.,gain-fee)+.5*max(.8*gain,gain-fee)-fee
    return dict(i=i,l=l,b=b,blind=.7,depth=.7+max(fixed),chosen=int(np.argmax(fixed)),
                opt=.7+max(0.,ask),ask_value=ask,adaptive_room=max(0.,ask)-max(fixed))


def evaluate(i,l,b,pi):
    # The only three histories before a possible second query are h1=-1,0,+1.
    success = .7*(pi[0,0]+pi[0,1])
    first = pi[0,2]
    second = 0.
    route_left = pi[0,0]
    for z,h in product((-1,1),(-1,0,1)):
        mass = first*(.25 if h==0 else (.225 if h==z else .025))
        pay = np.array([700+27*i*z,700-27*i*z])/1000
        row = pi[2+h]
        success += mass*(row[:2]@pay)
        route_left += mass*row[0]
        if b==2:
            after = pi[4+2*(h+1)+int(z>0)]
            second += mass*row[2]
            success += mass*row[2]*(after[:2]@pay)
            route_left += mass*row[2]*after[0]
    cost = l*(first+second)/1000
    return dict(success=success,first=first,second=second,queries=first+second,
                empty=pi[2,2],informative=(pi[1,2]+pi[3,2])/2,left=route_left,
                cost=cost,net=success-cost,shortfall=max(.70-success,0.),
                below=int(success<.70-1e-12))


def mask60(rows,values):
    """Reindex actual FULL rows at price 60, without encoding a second price constant."""
    index = {(i,b,t,u,v):n for n,(i,l,b,t,u,v) in enumerate(rows) if l==60}
    return values[[index[i,b,t,u,v] for i,l,b,t,u,v in rows]]


def evaluate_all(cfg,snapshots):
    grid = list(product(cfg["target"],cfg["prices"]+cfg["unseen_prices"],cfg["budgets"]))
    refs = [oracle(*cell) for cell in grid]
    rows,x,may,roots = catalogue(grid)
    ptable,results = [],[]
    for (train,r,k),theta in snapshots.items():
        for arm in ([train,"FLIP","MASK60"] if train=="FULL" else [train]):
            xx = x.copy()
            if arm=="FLIP":
                xx[:,4:6] *= -1
            pp,_ = forward(theta,xx,may)
            if arm=="MASK60":
                pp = mask60(rows,pp)
            require(np.isfinite(pp).all() and np.allclose(pp.sum(1),1,atol=1e-14,rtol=0)
                    and not pp[~may,2].any(),"probability")
            key = dict(arm=arm,rep=r,step=k)
            if arm==train:
                for (i,l,b,t,u,v),p in zip(rows,pp,strict=True):
                    ptable.append(dict(**key,i=i,l=l,b=b,t=t,h1=u,h2=v,L=p[0],R=p[1],ASK=p[2]))
            greedy = np.eye(3)[pp.argmax(1)]
            for mode,policy in [("sample",pp),("greedy",greedy)]:
                for root,(i,l,b),ref in zip(roots,grid,refs,strict=True):
                    vals = evaluate(i,l,b,policy[root:root+(4 if b==1 else 10)])
                    gap = ref["opt"]-vals["net"]
                    require(gap>=-1e-10 and vals["queries"]<=b+1e-12,"oracle or cap")
                    results.append(dict(**key,mode=mode,i=i,l=l,b=b,**vals,regret=gap,
                                        depth_delta=vals["net"]-ref["depth"]))
    return refs,ptable,results


def summarize(cfg,results):
    fields = "success first second queries empty informative left cost net shortfall below regret depth_delta".split()
    groups = defaultdict(list)
    for row in results:
        domain = "seen" if row["l"] in cfg["prices"] else "unseen"
        for subset in [domain,domain+"_B"+str(row["b"]),str(row["l"])+"_B"+str(row["b"])]:
            group = (row["arm"],row["step"],row["mode"],subset)
            groups[group].append([row["rep"]]+[row[f] for f in fields])
    sums,seeds,lookup = [],[],{}
    for (arm,step,mode,subset),g in groups.items():
        prefix = dict(arm=arm,step=step,mode=mode,subset=subset)
        block = np.array(g).reshape(16,-1,len(fields)+1)
        require((block[:,:,0]==np.arange(16)[:,None]).all(),"repetition order")
        means = block[:,:,1:].mean(1)
        sums.append(dict(**prefix,n=len(g),**dict(zip(fields,means.mean(0)))))
        if subset in ("seen","seen_B2","unseen","unseen_B2"):
            for r,v in enumerate(means):
                seeds.append(dict(**prefix,rep=r,n=len(g)//16,**dict(zip(fields,v))))
            lookup[arm,step,mode,subset] = dict(zip(fields,means.T))
    ids = np.random.default_rng(20261218).integers(0,16,(8000,16),dtype=np.int64)
    contrasts = []
    for step,mode,domain in product([0,128,512],["sample","greedy"],["seen","unseen"]):
        for n,other in enumerate(["NULL","LINEAR","DEPTH","MASK60","BLIND","FLIP","OPT"],1):
            subset = domain+"_B2" if other=="DEPTH" else domain
            a = lookup["FULL",step,mode,subset]
            if other=="DEPTH":
                diff = a["depth_delta"]
            elif other=="BLIND":
                diff = a["net"]-.7
            elif other=="OPT":
                diff = -a["regret"]
            else:
                diff = a["net"]-lookup[other,step,mode,subset]["net"]
            low,high = np.quantile(diff[ids].mean(1),[.00625,.99375])
            primary = n<=4 and step==512 and mode=="sample" and domain=="seen"
            sign = "POSITIVE" if low>0 else "NEGATIVE" if high<0 else "INCONCLUSIVE"
            contrasts.append(dict(step=step,mode=mode,subset=subset,other=other,
                                  primary=int(primary),estimate=diff.mean(),low=low,high=high,sign=sign))
    return seeds,sums,contrasts
