"""A small FP64 categorical policy. No rewards, transition law or oracle here."""
from itertools import product
import numpy as np


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def histories(b):
    return [(0,0,0)]+[(1,u,0) for u in (-1,0,1)]+(
        [(2,u,v) for u,v in product((-1,0,1),(-1,1))] if b==2 else [])


def catalogue(grid):
    rows = [(i,l,b,t,u,v) for i,l,b in grid for t,u,v in histories(b)]
    i,l,b,t,u,v = np.array(rows).T
    x = np.column_stack([i/10,(l-70)/50,b*2-3,t-1,u,v])
    return rows,x,t<b,np.flatnonzero(t==0)


def initialize(seed,linear=False):
    gen = np.random.default_rng([20261216,seed,0])
    sizes = [6,3] if linear else [6,32,3]
    theta = []
    for a,b in zip(sizes,sizes[1:]):
        scale = np.sqrt(6/(a+b))
        theta.extend([gen.uniform(-scale,scale,(a,b)),np.zeros(b)])
    return theta


def forward(theta,x,may_ask,eps=0.):
    h = x if len(theta)==2 else np.tanh(x@theta[0]+theta[1])
    logits = h@theta[-2]+theta[-1]
    logits[~may_ask,2] = -np.inf
    exp = np.exp(logits-logits.max(1,keepdims=True))
    pi = exp/exp.sum(1,keepdims=True)
    behavior = (1-eps)*pi+eps/(2+may_ask[:,None])
    behavior[~may_ask,2] = 0.
    return behavior,(h,pi)


def gradient(theta,x,cache,policy,eps,weighted):
    """weighted[s,a] = total terminal advantages at (s,a) divided by trajectory count."""
    h,pi = cache
    w = weighted*np.divide((1-eps)*pi,policy,out=np.zeros_like(pi),where=policy>0)
    dz = w-pi*w.sum(1,keepdims=True)
    result = [h.T@dz,dz.sum(0)]
    if len(theta)>2:
        dh = (dz@theta[2].T)*(1-h*h)
        result = [x.T@dh,dh.sum(0)]+result
    return result


def ascent(theta,grad,moments,k):
    for p,g,(a,v) in zip(theta,grad,moments,strict=True):
        a *= .9
        a += .1*g
        v *= .999
        v += .001*g*g
        p += .012*(a/(1-.9**k))/(np.sqrt(v/(1-.999**k))+1e-8)
