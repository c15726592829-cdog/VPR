"""Fixed-prefix weighted geometry with A-only fits and independent B evaluation."""
from dataclasses import dataclass

import numpy as np

from research.S3_parameter_realizability.T001.geometry import project


MODES = {"free":("free",False),"mixture_equal":("equal",False),"mixture_one_sided":("nondecreasing",False),
         "prefix_equal":("equal",True),"prefix_one_sided":("nondecreasing",True)}
RCOND = 1e-10
TOL = 1e-10


@dataclass(frozen=True)
class FixedMoments:
    q: np.ndarray
    prefix: np.ndarray
    z: np.ndarray
    reward: np.ndarray
    cost: np.ndarray
    p_prefix: np.ndarray
    p: float
    mu: float | None
    f: np.ndarray | None
    fc: np.ndarray | None
    uncentered_energy: float | None
    between_prefix_energy: float | None
    V: float | None
    F: np.ndarray
    b: np.ndarray | None
    g: np.ndarray
    g_prefix: np.ndarray
    score_means: np.ndarray
    score_component_se: np.ndarray
    prefix_success_cost: tuple
    prefix_success_variance: tuple


def fixed_moments(prefix, score, reward, cost, *, group_count=12, center_score=False):
    prefix = np.asarray(prefix)
    z = np.asarray(score, dtype=np.float64)
    r, c = np.asarray(reward, dtype=np.float64), np.asarray(cost, dtype=np.float64)
    if (prefix.ndim != 1 or not np.issubdtype(prefix.dtype,np.integer) or set(prefix) != set(range(group_count))
            or z.ndim != 2 or len(z) != len(prefix) or r.shape != prefix.shape or c.shape != prefix.shape
            or not np.isfinite(z).all() or not np.isin(r,[0,1]).all() or not np.isfinite(c).all()):
        raise ValueError("Invalid or incomplete fixed-prefix sample")
    groups = tuple(np.flatnonzero(prefix == i) for i in range(group_count))
    n = np.array([len(ids) for ids in groups])
    q = 1.0/(group_count*n[prefix])
    means = np.stack([z[ids].mean(axis=0) for ids in groups])
    se = np.stack([z[ids].std(axis=0,ddof=1)/np.sqrt(len(ids)) if len(ids)>1
                   else np.full(z.shape[1],np.nan) for ids in groups])
    z_metric = z-means[prefix] if center_score else z
    p_prefix = np.array([r[ids].mean() for ids in groups])
    success = [c[ids][r[ids]==1] for ids in groups]
    cost_mean = tuple(float(x.mean()) if len(x) else None for x in success)
    cost_var = tuple(float(x.var()) if len(x) else None for x in success)
    p = float(q @ r)
    mu = float(q @ (r*c)/p) if p > 0. else None
    F = (z_metric.T*q) @ z_metric
    g_prefix = np.stack([z_metric[ids].T @ r[ids]/len(ids) for ids in groups])
    g = g_prefix.mean(axis=0)
    if mu is None:
        f=fc=V=uncentered=between=b=None
    else:
        f = r*(mu-c)
        group_f = np.array([f[ids].mean() for ids in groups])
        fc = f-group_f[prefix]
        V = float(q @ (fc*fc))
        uncentered, between = float(q @ (f*f)), float(np.mean(group_f*group_f))
        b = z_metric.T @ (q*fc)
    return FixedMoments(q,prefix,z_metric,r,c,p_prefix,p,mu,f,fc,uncentered,between,V,F,b,g,g_prefix,
                        means,se,cost_mean,cost_var)


def spectrum(moments, d):
    observed=np.sqrt(moments.q)[:,None]*moments.z[:,:d]
    s=np.linalg.svd(observed,compute_uv=False) if d else np.array([])
    values=s*s
    if len(values)<d:
        values=np.pad(values,(0,d-len(values)))
    keep=s>RCOND*s[0] if len(s) else np.zeros(0,dtype=bool)
    mass=float(values.sum())
    norm=float(values @ values)
    return {"spectrum":values.tolist(),"rank":int(keep.sum()),"effective_rank":mass*mass/norm if norm>0 else None,
            "resolved_condition_number":float((s[0]/s[keep][-1])**2) if keep.any() else None,
            "full_condition_number":float((s[0]/s[-1])**2) if len(s)==d and keep.all() and d else None}


def fit(a, d, mode, *, trace_multiplier=0.):
    kind, stratified = MODES[mode]
    if type(d) is not int or not 0 < d <= a.z.shape[1]:
        raise ValueError("Not an available strict prefix subspace")
    if a.p == 0.:
        return {"status":"UNESTIMABLE_ZERO_SUCCESS","solution":None,"chi":None}
    g=a.g_prefix[:,:d].T if stratified else a.g[:d]
    damping=trace_multiplier*float(np.trace(a.F[:d,:d]))/d
    try:
        result=project(a.q,a.z[:,:d],a.fc,g,kind=kind,damping=damping,rcond=RCOND,tol=TOL,rank_diagnostics=True)
    except (ArithmeticError,np.linalg.LinAlgError) as e:
        return {"status":"NUMERIC_FAILURE","reason":type(e).__name__,"solution":None,"chi":None}
    if not np.isfinite(result.direction).all():
        return {"status":"NONFINITE_DIRECTION","solution":None,"chi":None}
    chi = result.V_safe/a.V if a.V>0. and not trace_multiplier else None
    if not result.rank:
        state="ZERO_RESOLVED_RANK"
    elif not a.V:
        state="ZERO_TARGET_ENERGY"
    else:
        state="ZERO_DIRECTION" if not np.any(result.direction) else "ESTIMATED"
    return {"status":state,"solution":result,"chi":chi,"damping":damping,
            "empirical_undamped_energies_defined":trace_multiplier==0.}


def evaluate(b, direction):
    v=np.asarray(direction,dtype=np.float64)
    if v.ndim != 1 or len(v)>b.z.shape[1] or not np.isfinite(v).all():
        raise ValueError("Invalid fitted direction")
    d=len(v)
    tangent=b.z[:,:d]@v
    local=[]
    for i in range(len(b.p_prefix)):
        indices=b.prefix==i
        score=tangent[indices]
        px=b.p_prefix[i]
        mu=b.prefix_success_cost[i]
        if mu is None:
            improvement=None
        else:
            response=b.reward[indices]*(mu-b.cost[indices])
            improvement=float(score@(response-response.mean())/len(score)/px)
        local.append({"prefix_index":i,"p":float(px),"cost_improvement_derivative":improvement,
                      "correctness_derivative":float(b.g_prefix[i,:d]@v),
                      "local_KL_quadratic":float(score@score)/(2*len(score))})
    cost_gradients=[row["cost_improvement_derivative"] for row in local]
    return {"p":b.p,"correctness_derivative":float(b.g[:d]@v),
            "cost_improvement_derivative":float(b.b[:d]@v/b.p) if b.p>0 else None,
            "local_KL_quadratic":float(v @ b.F[:d,:d] @ v)/2.,
            "prefix":local,"equal_question_cost_improvement_derivative":float(np.mean(cost_gradients))
            if all(grad is not None for grad in cost_gradients) else None,
            "status":"EVALUATED" if b.p>0 else "UNESTIMABLE_CONDITIONAL_COST"}


def retained_span_error(m, small, large):
    def basis(d):
        u,s,_=np.linalg.svd(np.sqrt(m.q)[:,None]*m.z[:,:d],full_matrices=False)
        return u[:,s>RCOND*s[0]]
    u_small,u_large=basis(small),basis(large)
    return float(np.linalg.norm(u_small-u_large@(u_large.T@u_small),ord=2)) if u_small.size else 0.


def stratified_bootstrap_indices(G, rng, *, groups=12, device=None):
    """Preserve coordinate nesting using shared draws within fixed added-ID blocks."""
    if G not in (32,64,128):
        raise ValueError("Unregistered largest G")
    blocks = [(0,32),(32,64),(64,128)]
    if device is None:
        return np.concatenate([rng.integers(lo,hi,size=(groups,hi-lo)) for lo,hi in blocks if hi<=G],axis=1)
    device=np.asarray(device)
    if device.shape!=(groups,G):
        raise ValueError("Missing fixed-prefix by device strata")
    chosen=np.empty((groups,G),dtype=int)
    for lo,hi in blocks:
        if hi>G:
            break
        for x,row in enumerate(device[:,lo:hi]):
            for label in np.unique(row):
                cell=np.flatnonzero(row==label)+lo
                chosen[x,cell]=rng.choice(cell,size=len(cell),replace=True)
    return chosen
