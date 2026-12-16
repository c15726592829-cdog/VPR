"""Fixed-panel components and exact conditional averaging of success splits."""
from itertools import combinations
from math import comb
import numpy as np

FIELDS = ("S","G","Q","H","D","N","E","P")


def must(x, msg):
    if not x:
        raise ValueError(msg)


def near(x,y,msg):
    a,b = np.asarray(x,float),np.asarray(y,float)
    err = np.max(np.abs(a-b)/(1+np.abs(b)))
    must(err<=1e-8,(msg,float(err)))
    return float(err)


def covariance(c,z):
    return (c.mean()-c) @ z/(len(c)-1) if len(c)>1 else None


def decomposition(C, fit, labels):
    """C: cross products of unnormalized signals. fit: mean squared length per task."""
    n = len(labels)
    same = labels[:,None]==labels[None,:]
    same_weights = same/same.sum(1)[:,None]
    self_terms = np.diagonal(C,axis1=-2,axis2=-1)
    total = self_terms.mean(-1)
    shared = C.mean((-1,-2))
    group = (C*same_weights).sum((-1,-2))/n
    E = fit.mean(-1)
    other = (C*(1.-np.eye(n))).sum((-1,-2))/(n*(n-1))
    return dict(S=shared,G=group-shared,Q=total-group,H=total-shared,
                D=total,N=E-total,E=E,P=other)


def pair_moments(c,z):
    """Average inner products for two ordered edges sharing 2, 1, 0 endpoints."""
    n = len(c)
    must(n>=4,"need four pooled successes")
    i,j = np.triu_indices(n,1)
    h = (c[j]-c[i])[:,None]*(z[i]-z[j])/2.
    total = h.sum(0)
    squared = (h*h).sum()
    incident = np.zeros_like(z,dtype=float)
    np.add.at(incident,i,h)
    np.add.at(incident,j,h)
    overlap = np.square(incident).sum()-2*squared
    disjoint = total@total-squared-overlap
    return total/len(i), squared/len(i), overlap/(len(i)*2*(n-2)), disjoint/(len(i)*comb(n-2,2))


def fit_energy(k,same,one,none):
    must(k>=2,"insufficient support")
    return (same+2*(k-2)*one+comb(k-2,2)*none)/comb(k,2)


def pooled(c,z,nA):
    nB = len(c)-nA
    mean,same,one,none = pair_moments(c,z)
    fit = (fit_energy(nA,same,one,none)+fit_energy(nB,same,one,none))/2.
    return mean,none,fit


def examples():
    c = np.array([2.,3.,9.,4.,5.,18.,8.,2.])
    z = np.array([[2,0],[1,1],[0,3],[0,0],[-2,1],[2,-1],[1,4],[3,1]],float)
    result = []
    for n,m in ((4,2),(5,2),(6,3),(8,3),(8,4)):
        expected = pooled(c[:n],z[:n],m)
        records = []
        for take in combinations(range(n),m):
            b = sorted(set(range(n))-set(take))
            a = list(take)
            u,v = covariance(c[a],z[a]),covariance(c[b],z[b])
            records.append([*u,*v,u@v,(u@u+v@v)/2])
        goal = [*expected[0],*expected[0],*expected[1:]]
        empirical = np.mean(records,0)
        err = near(empirical,goal,"enumeration")
        result.append(dict(n=n,m=m,splits=len(records),enumerated=empirical,formula=goal,error=err))
    return result
