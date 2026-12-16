"""Finite environment, exploration feedback, exact deterministic and blind reference costs."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from itertools import combinations, product
import numpy as np
from .policy import ACTIONS,COST,TOOLS,UNIT,context,ensure,plans


@dataclass(frozen=True)
class Case:
    group: str
    i: int
    states: tuple
    rho: int
    cap: int

    @property
    def key(self):
        return dict(case=self.group,i=self.i,rho=self.rho,cap=self.cap)


def cases(config):
    for group,c in config["conditions"].items():
        for i,rho,cap in product(config["target"],c["floors"],c["budgets"]):
            states = {"sign(i)":(int(np.sign(i)),),"positive":(1,),"uniform":(-1,1)}[c["state"]]
            yield Case(group,i,states,rho,cap)


def truth(features,coefs):
    i,s = features.astype(np.int64).T
    values = np.column_stack([np.ones_like(i),i,s,i*s])@np.asarray(coefs).T
    ensure(np.all((values>=0)&(values<=1000)), "support")
    return values


def sample(cfg):
    # Only terminal source outcomes enter the estimators. One common nested sample per seed.
    source = context(cfg["source"])
    rate = truth(source,cfg["truth_coefficients_i_s_is"])
    counts = {m:[] for m in cfg["m"]}
    audit,hashes = [],[]
    for r in range(cfg["seeds"]):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([cfg["seed"],r])))
        draw = rng.integers(0,1000,(10,2,5,256),dtype=np.int32)
        hashes.append(hashlib.sha256(draw.astype("<i4").tobytes()).hexdigest())
        observed = draw.reshape(20,5,256)<rate[...,None]
        for m in cfg["m"]:
            tally = observed[:,:,:m].sum(2)
            counts[m].append(tally)
            for (i,s),row in zip(source.astype(int),tally,strict=True):
                audit.append(dict(rep=r,m=m,i=i,s=s,**dict(zip(ACTIONS,row))))
    return counts,audit,hashes


def blind_mix(probs,rho,cap):
    # With one linear success constraint an extreme point uses at most two actions.
    avg = [Fraction(int(col.sum()),len(col)) for col in probs.T]
    ids = [a for a in range(5) if TOOLS[a]<=cap]
    options = [Fraction(int(COST[a])) for a in ids if avg[a]>=rho]
    for a,b in combinations(ids,2):
        if avg[a]==avg[b]:
            continue
        w = (rho-avg[b])/(avg[a]-avg[b])
        if 0<=w<=1:
            options.append(w*int(COST[a])+(1-w)*int(COST[b]))
    return min(options)


def code(plan):
    return "".join(ACTIONS[a] for a in plan)


def oracle(c,p):
    k = len(c.states)
    all_plans = plans(k,c.cap)
    success = p[np.arange(k),all_plans].sum(1)
    cost = COST[all_plans].sum(1)
    ok = success>=k*c.rho
    best = int(min(cost[ok]))
    winners = np.flatnonzero(ok&(cost==best))
    first = winners[np.argmax(success[winners])]
    blind = all_plans.max(1)==all_plans.min(1)
    return dict(**c.key,states=",".join(map(str,c.states)),allowed=len(all_plans),
                oracle=code(all_plans[first]),ties=".".join(code(all_plans[t]) for t in winners),
                min_cost=best/k,p1000=success[first]/k,blind_cost=min(cost[ok&blind])/k,
                blind_mix_cost=str(blind_mix(p,c.rho,c.cap)) if k==2 else "")


def score(c,values,minimum,method,m,decision):
    chosen,fallback,pred = decision
    k = len(c.states)
    ensure(np.all(TOOLS[chosen]<=c.cap),"tool violation")
    totals = values[np.arange(k),chosen].sum(1)
    costs = COST[chosen].sum(1)
    for r,(route,raw,price,fail,expected) in enumerate(zip(chosen,totals,costs,fallback,pred,strict=True)):
        ok = int(raw>=c.rho*k)
        real = price/k
        ensure(not ok or real>=minimum,"better than oracle")
        yield dict(**c.key,m=m,method=method,rep=r,route=code(route),fallback=int(fail),
                   forecast_sum=None if expected is None else int(expected),
                   success=raw/(1000*k),shortfall=max(0,k*c.rho-raw)/(1000*k),
                   feasible=ok,hit=int(ok and real==minimum),cost=real,gap=real-minimum,
                   switch=int(len(set(route))>1) if k==2 else None)
