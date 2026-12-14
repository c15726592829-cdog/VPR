"""E002-TRANSFER01. All original fits use A exclusively. FP64 throughout."""
import numpy as np

EPS = 1e-10
K = np.sqrt(0.02)
DIMS = (16, 32, 64)
LAB = ("V0", "V1")
MODES = ("D3", "D1")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(actual, reference, key):
    err = np.max(np.abs(np.asarray(actual) - reference) / (1 + np.abs(reference)), initial=0.)
    require(err <= 1e-8, f"{key}: {err}")
    return float(err)


def cosine(a, b):
    x, y = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.clip(a @ b / (x*y), -1., 1.)) if min(x, y) > EPS else None


def load_grid(rows):
    db = {(r["prefix_id"], r["batch"], r["rollout_index"]): r for r in rows}
    require(len(db) == len(rows) == 768, "duplicate or missing row")
    fields = ["cost_tokens", "V0", "V1", "score", "device_sha256"]
    def grid(name):
        return np.asarray([[[db[f"X{i:02}", b, j][name] for j in range(32)]
                            for i in range(12)] for b in ("A", "B")])
    c, v0, v1, z, dev = map(grid, fields)
    require(z.shape == (2,12,32,64) and np.isfinite(z).all(), "score")
    require(np.isfinite(c).all() and np.all((c >= 1) & (c <= 1024)), "cost")
    require(np.isin([v0,v1], [0,1]).all(), "labels")
    slots, code = np.unique(dev.reshape(-1), return_inverse=True)
    code = code.reshape(2,12,32)
    require(len(slots)==2 and (code[0]==code[1]).all() and (code.sum(2)==16).all(), "pair identity")
    return z.astype(float), c.astype(float), np.array([v0,v1],float), code[0]


def swap_mask(rep):
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([20261214,301,rep]))).integers(0,2,(12,32),dtype=np.int64)


def swap(values, mask):
    cond = mask.astype(bool).reshape(mask.shape + (1,)*(values.ndim-3))
    return np.stack([np.where(cond, values[1-b], values[b]) for b in (0,1)])


def response(c, r):
    n = r.sum(axis=1)
    mu = (c*r).sum(axis=1)/np.maximum(n,1)
    return (mu[:,None]-c)*r


def whitening(z):
    x = z.reshape(-1,z.shape[-1])
    _, s, vt = np.linalg.svd(x / np.sqrt(len(x)), full_matrices=False)
    keep = s > EPS*s[0]
    return vt[keep].T/s[keep]


def permutation(c, r, t, device):
    n = r.sum()
    require(n>0, "no B successes")
    w = response(c,r)
    answer = {}
    for group in (False, True):
        avg, var, fixed, free, empty = 0., 0., 0, 0, 0
        for i in range(len(r)):
            for j in range(2 if group else 1):
                mask = (r[i]==1) & ((device[i]==j) if group else True)
                a, x = w[i,mask], t[i,mask]
                size = len(x)
                if not size:
                    empty += 1
                    continue
                avg += a.sum()*x.mean()/n
                if size==1:
                    fixed += 1
                else:
                    free += 1
                    var += ((a-a.mean())**2).sum()*((x-x.mean())**2).sum() / ((size-1)*n*n)
        sd = np.sqrt(var)
        obs = (w*t).sum()/n
        answer["prefix_device" if group else "prefix"] = dict(
            observed=obs, mean=avg, sd=sd, standardized=(obs-avg)/sd if sd else None,
            no_success=empty, singleton=fixed, at_least_two=free)
    return answer


def fit(z, c, r, h, mode, full=False):
    """z, c and r each have A/B as axis zero. h uses only z[0]."""
    require(mode in MODES, "invalid mode")
    n = r.sum(axis=2)
    p = r.mean(axis=(1,2))
    rec = dict(rank=h.shape[1], M_A=int(n[0].sum()), M_B=int(n[1].sum()),
               zero_A=int(sum(n[0]==0)), zero_B=int(sum(n[1]==0)),
               single_A=int(sum(n[0]==1)), single_B=int(sum(n[1]==1)))
    if p[0]==0 or p[1]==0:
        return dict(rec,status="ZERO_SUCCESS"), None
    w = np.stack([response(cc,rr) for cc,rr in zip(c,r)])
    raw = np.einsum("sxg,sxgd->sxd",w,z) / n.sum(axis=1)[:,None,None]
    hu = raw @ h
    g = (z[0]*r[0,:,:,None]).mean((0,1)) @ h
    constrained = mode=="D3" and np.linalg.norm(g)>EPS
    if constrained:
        unit = g/np.linalg.norm(g)
        u = hu - (hu @ unit)[:,:,None]*unit
    else:
        u = hu
    a,b = u.sum(axis=1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if p[0]*na <= EPS:
        return dict(rec,status="ZERO_DIRECTION"), None
    v = K*(h@a)/na
    t = z @ v
    W = (w*t).sum(axis=(1,2))/n.sum(axis=1)
    rate = (t*r).mean(axis=2)
    T = (u[0]@u[1].T)*(K/na)
    diag = np.trace(T)
    offdiag = T.sum()-diag
    sup = (n[0,:,None]>=2) & (n[1,None,:]>=2)
    nd = int(np.trace(sup))
    no = int(sup.sum())-nd
    angle = cosine(a,b)
    errs = [check(W[0], K*na, "A identity"), check(W[1],T.sum(),"B identity"),
            check(T.sum(0), (w[1]*t[1]).sum(axis=1)/n[1].sum(), "column totals"),
            check(.5*np.mean(t[0]**2),.01,"A KL"),
            check(W[0]-W[1],K*(na-nb)+(K*nb-W[1]),"gap")]
    if angle is not None:
        errs.append(check(W[1], K*nb*angle,"cosine identity"))
    if constrained:
        errs.append(check(rate[0].mean(),0.,"equality"))
    require(K*nb-W[1] >= -1e-8, "negative angle loss")
    row = dict(rec,status="OK", constrained=int(constrained), A_W=W[0], B_W=W[1],
               gap=W[0]-W[1], B_bound=K*nb, norm_gap=K*(na-nb), angle_loss=K*nb-W[1],
               raw_cos=cosine(*raw.sum(1)), free_cos=cosine(*hu.sum(1)), cosine=angle,
               diagonal=diag, off_diagonal=offdiag, n_diag=nd, n_off=no,
               supported_diag_mean=diag/nd if nd else None,
               supported_off_mean=offdiag/no if no else None,
               B_dp=rate[1].mean(), B_L=np.maximum(-rate[1],0).mean(),
               B_kl=.5*np.mean(t[1]**2), err=max(errs))
    detail = dict(T=T, t=t[1], v=v, counts=n.astype(int), loss=rate[1]) if full else None
    return row, detail
