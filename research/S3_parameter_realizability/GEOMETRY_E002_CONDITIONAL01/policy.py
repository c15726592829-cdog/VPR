"""Fitted outcome models and a constrained planner. No evaluator or simulator imports."""
from itertools import product

import numpy as np

UNIT = 100_000_000
ACTIONS = "DLRVH"
COST = np.array([1,2,2,3,5])
TOOLS = np.array([0,0,0,1,0])


def ensure(condition, reason):
    if not condition:
        raise ValueError(reason)


def quantize(y):
    ensure(np.isfinite(y).all(), "non-finite score")
    return np.rint(np.rint(np.clip(y,0,1)*1e12)/10000).astype(np.int64)


def context(items):
    return np.asarray(list(product(items,[-1,1])),float)


def features(x):
    i,s = x.T
    return {"1":np.ones(len(x)), "x":i/10, "s":s, "xs":i*s/10}


def gram(x,y,length):
    gap = (x[:,0,None]-y[None,:,0])/(10*length)
    return np.exp(-gap**2/2)*(x[:,1,None]==y[None,:,1])


def learn(train, rates, columns, length, ridge):
    """Fit once on source counts. No access to target inputs until prediction."""
    ensure(rates.shape==(len(train),5) and np.all((rates>=0)&(rates<=1)), "training rates")
    basis = features(train)
    models = {}
    for name,cols in columns.items():
        A = np.stack([basis[k] for k in cols],axis=1)
        weights,_,rank,_ = np.linalg.lstsq(A,rates,rcond=None)
        ensure(rank==len(cols),"source rank")
        models[name] = (tuple(cols),weights)
    avg = rates.mean(0)
    kernel = gram(train,train,length)
    alpha = np.linalg.solve(kernel+ridge*np.eye(len(kernel)),rates-avg)

    def predict(query):
        f = features(query)
        predictions = {name:quantize(np.stack([f[k] for k in cols],axis=1)@weights)
                       for name,(cols,weights) in models.items()}
        predictions["KERNEL"] = quantize(avg+gram(query,train,length)@alpha)
        return predictions
    return predict


def plans(states,budget,blind=False):
    ensure(states in (1,2) and budget in (0,1),"design support")
    return np.array([a for a in product(range(5),repeat=states)
                     if all(TOOLS[t]<=budget for t in a) and (not blind or len(set(a))==1)])


def choose(values,rho,cap,blind=False):
    """Integer comparisons for batched predictions of shape (replicate, states, actions)."""
    reps,k,d = values.shape
    ensure(d==5 and values.dtype.kind=="i" and values.min()>=0 and values.max()<=UNIT,"invalid probability")
    choices = plans(k,cap,blind)
    cost = COST[choices].sum(1)
    totals = sum(values[:,j,choices[:,j]] for j in range(k))
    good = totals>=rho*(UNIT//1000)*k
    # One unit of cost outranks every possible difference in total forecast.
    ranks = np.where(good,(10-cost)*(k*UNIT+1)+totals,-1)
    winners = choices[ranks.argmax(1)].copy()
    fallback = ~good.any(1)
    winners[fallback] = 4
    pred = values[np.arange(reps)[:,None],np.arange(k),winners].sum(1)
    return winners,fallback,pred


def decide(forecasts,method,rho,cap,margin):
    r,k,_ = forecasts["FULL"].shape
    if method in ("LEFT","SAFE"):
        return np.full((r,k),1 if method=="LEFT" else 4),np.zeros(r,bool),[None]*r
    if method=="FIXED":
        return choose(forecasts["FULL"],800,0)
    if method=="PAD":
        return choose(forecasts["FULL"],rho+margin,cap)
    if method=="FLIP":
        ensure(k==2,"flip needs two states")
        return choose(forecasts["FULL"][:,::-1],rho,cap)
    return choose(forecasts[method],rho,cap,blind=method=="STATIC")
