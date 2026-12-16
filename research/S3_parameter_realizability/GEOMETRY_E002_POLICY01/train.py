"""On-policy interaction. Only observed decisions contribute to the update."""
from itertools import product
import hashlib
import numpy as np
from .actor import initialize,catalogue,forward,gradient,ascent,require


def sample(policy,state,rnd):
    p = policy[state]
    # With a masked last action never take it even at a one-ulp cumulative deficit.
    return np.where(rnd<p[:,0],0,np.where((rnd<p[:,0]+p[:,1])|(p[:,2]==0),1,2))


def trajectory(policy,roots,world,random,null):
    i,price,cap = world
    z = np.where(random[:,0]<.5,-1,1)
    hint = np.where(random[:,1]<.5,0,np.where(random[:,1]<.95,z,-z))
    indices,owners = [],[]
    t = np.zeros(len(i),dtype=int)
    a = np.full(len(i),-1,dtype=int)
    active = np.arange(len(i))
    state = roots
    for depth in range(3):
        action = sample(policy,state,random[active,2+depth])
        owners.append(active)
        indices.append(3*state+action)
        a[active] = action
        active = active[action==2]
        if active.size==0:
            break
        t[active] += 1
        if depth==0:
            state = roots[active]+2+hint[active]
        elif depth==1:
            state = roots[active]+4+2*(hint[active]+1)+(z[active]>0)
    require((t<=cap).all() and np.all((a==0)|(a==1)),"nonterminal or over cap")
    threshold = .70 if null else (700+27*i*(1-2*a)*z)/1000
    y = (random[:,5]<threshold).astype(int)
    utility = y-price*t/1000
    return utility,y,t,a,np.concatenate(indices),np.concatenate(owners)


def center(returns):
    x = returns.reshape(-1,12)
    return ((12*x-x.sum(1,keepdims=True))/11).ravel()


def fingerprint(theta):
    return hashlib.sha256(b"".join(a.astype("<f8").tobytes() for a in theta)).hexdigest()


def fit(arm,r,source,prices,budgets):
    grid = list(product(source,prices,budgets))
    rows,x,may,base = catalogue(grid)
    roots = np.repeat(base,12)
    world = np.repeat(grid,12,axis=0).T
    theta = initialize(r,arm=="LINEAR")
    moments = [(np.zeros_like(p),np.zeros_like(p)) for p in theta]
    generator = np.random.default_rng([20261216,r,1])
    digest = hashlib.sha256()
    snapshots = {0:[p.copy() for p in theta]}
    records = []
    for step in range(1,513):
        eps = .30-(step-1)*.26/511
        policy,cache = forward(theta,x,may,eps)
        draw = generator.random((60,12,6))
        digest.update(draw.astype("<f8").tobytes())
        u,y,t,a,index,owner = trajectory(policy,roots,world,draw.reshape(-1,6),arm=="NULL")
        weights = np.bincount(index,weights=center(u)[owner],minlength=3*len(rows)).reshape(-1,3)/720
        gradients = gradient(theta,x,cache,policy,eps,weights)
        ascent(theta,gradients,moments,step)
        require(all(np.isfinite(w).all() for w in theta),"parameters")
        records.append(dict(arm=arm,rep=r,step=step,eps=eps,n=len(u),wins=y.sum(),L=(a==0).sum(),
                            R=(a==1).sum(),first=(t>0).sum(),second=(t==2).sum(),asks=t.sum(),
                            cost_units=world[1]@t,net=u.mean()))
        if step in (128,512):
            snapshots[step] = [p.copy() for p in theta]
    identity = dict(arm=arm,rep=r,draw=digest.hexdigest(),
                    **{f"parameters_{k}":fingerprint(p) for k,p in snapshots.items()})
    return snapshots,records,identity
