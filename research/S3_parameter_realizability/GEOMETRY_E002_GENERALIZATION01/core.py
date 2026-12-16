"""Geometry of source-only signal extraction. FP64, with no model dependency."""
from dataclasses import dataclass
import hashlib
import numpy as np

EPS = 1e-10
DELTA = .01
METHODS = ("A_ONLY","B_ONLY","MEAN","UNIT","REPEAT","SHARED")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def norm(a, F):
    return float(np.sqrt(max(float(a @ F @ a), 0.)))


def unit(a, F):
    size = norm(a,F)
    return a/size if size > EPS else None


def cos(a,b,F):
    if a is None or b is None:
        return None
    u, v = unit(a,F), unit(b,F)
    if u is None or v is None:
        return None
    return float(np.clip(u @ F @ v,-1.,1.))


def positive(r):
    return r if r is not None and r > EPS else 0.


def common_mean(values):
    xs = list(values)
    return float(np.mean(xs)) if xs and all(x is not None for x in xs) else None


@dataclass(frozen=True)
class Data:
    z: np.ndarray  # two batches, 32 rows, d coordinates
    c: np.ndarray
    r: np.ndarray


def targets(names, x, mode):
    require(mode in ("LOO","SAME","OTHER"),"unknown split")
    return tuple(k for k in sorted(names) if k!=x and
                 (mode=="LOO" or (names[k]==names[x])==(mode=="SAME")))


def split(f):
    require(f in range(4),"fold")
    C = np.arange(f*8,f*8+8)
    keep = np.setdiff1d(np.arange(32),C)
    return C,keep


def signals(q, idx):
    out = []
    for j in range(2):
        pos = idx[q.r[j,idx] == 1]
        a = None
        if len(pos) >= 2:
            c = q.c[j,pos]
            a = (c.mean()-c) @ q.z[j,pos]/(len(pos)-1)
        out.append((len(pos),a))
    return out


@dataclass
class Geometry:
    F: np.ndarray
    K: np.ndarray
    g: np.ndarray
    cond: float
    active: int


def geometry(Z,Y,metric):
    require(metric in ("EQ","RIDGE"), "metric")
    d = Z.shape[1]
    F = Z.T @ Z / len(Y)
    g = Z.T @ Y / len(Y)
    ev, U = np.linalg.eigh(F)
    require(ev[0] > EPS*ev[-1] and ev[0]>0, "raw rank")
    lam = ev if metric=="EQ" else ev+.25*ev.mean()
    H = U/np.sqrt(lam)
    h = H.T @ g
    active = int(np.linalg.norm(h)>EPS)
    if active:
        a = h / np.linalg.norm(h)
        H = H - np.outer(H @ a, a)
    return Geometry(F,H@H.T,g,float(ev[-1]/ev[0]),active)


def normalize(raw, geo):
    if raw is None:
        return None
    v = unit(raw,geo.F)
    if v is None:
        return None
    v = np.sqrt(2*DELTA)*v
    require(abs(v @ geo.F @ v/2 - DELTA) <= 1e-8, "raw Fisher scale")
    require(not geo.active or abs(geo.g @ v)<=1e-8, "equality")
    return v


def extract(P, geo):
    """P contains projected batch gradients for eligible training questions only."""
    F = geo.F
    mids = {i:(u+w)/2 for i,(u,w) in P.items()}
    r = {i:cos(u,w,F) for i,(u,w) in P.items()}
    J = [i for i in P if r[i] is not None]
    details = {}
    for i,(u,w) in P.items():
        h = None
        if i in J and len(J)>1:
            h = common_mean(c for j in J if j!=i for c in
                            (cos(u,P[j][1],F),cos(w,P[j][0],F)))
        m = unit(mids[i],F)
        w0 = float(m is not None)
        wr = w0*positive(r[i])
        details[i] = dict(r=r[i],h=h,UNIT=w0,REPEAT=wr,SHARED=wr*positive(h))
    directions = {}
    for method in METHODS:
        v = None
        if not P:
            state = "NO_SUPPORT"
        else:
            if method in METHODS[:3]:
                raw = np.mean([dict(A_ONLY=p[0],B_ONLY=p[1],MEAN=mids[i])[method]
                               for i,p in P.items()],axis=0)
            else:
                chosen = {i:x[method] for i,x in details.items() if x[method]>0}
                raw = (sum(wi*unit(mids[i],F) for i,wi in chosen.items()) / sum(chosen.values())
                       if chosen else None)
            v = normalize(raw,geo)
            state = "OK" if v is not None else ("NO_WEIGHT" if raw is None else "ZERO_DIRECTION")
        directions[method] = state,v
    return directions,details


@dataclass
class Fit:
    geo: Geometry
    projected: dict
    details: dict
    directions: dict
    train_digest: str


def fit(source, fold, metric):
    """The caller passes an isolated mapping. Never receive a held-out Data object here."""
    C, keep = split(fold)
    ids = sorted(source)
    z = np.vstack([source[i].z[:,C].reshape(16,-1) for i in ids])
    y = np.concatenate([source[i].r[:,C].ravel() for i in ids])
    geo = geometry(z,y,metric)
    details, P = {}, {}
    for i in ids:
        (m,a),(n,b) = signals(source[i],keep)
        details[i] = dict(nA=m,nB=n,eligible=int(min(m,n)>=2))
        if a is not None and b is not None:
            P[i] = geo.K@a,geo.K@b
    directions, extra = extract(P,geo)
    for i,row in details.items():
        row.update(extra.get(i,dict(r=None,h=None,UNIT=None,REPEAT=None,SHARED=None)))
    data = b"".join(x.astype("<f8").tobytes() for i in ids for x in
                    (source[i].z,source[i].c,source[i].r))
    return Fit(geo,P,details,directions,sha(data))


def test_readings(q, v, batch, grad):
    t = q.z[batch] @ v
    dp = float(q.r[batch] @ t / 32)
    c = q.c[batch]
    U = float((c.mean()-c) @ t/32)
    k = float(t @ t/64)
    T = float(grad @ v) if grad is not None else None
    return dict(T=T,U=U,s=dp,L=max(-dp,0.),k=k,D=abs(k-DELTA),
                Tstar=T*np.sqrt(DELTA/k) if T is not None and k>1e-20 else None)


def readings(q, vs, grads):
    info = dict(eval_nA=grads[0][0],eval_nB=grads[1][0])
    if any(v is None for v in vs):
        return dict(info,sign="NO_DIRECTION")
    a,b = [test_readings(q,v,j,grads[j][1]) for j,v in enumerate(vs)]
    for k in a:
        info[k+"_A"],info[k+"_B"] = a[k],b[k]
        info[k] = common_mean([a[k],b[k]])
    if info["T"] is None:
        label = "NOT_ESTIMABLE"
    elif min(a["T"],b["T"])>0:
        label = "BOTH_POS"
    elif max(a["T"],b["T"])<0:
        label = "BOTH_NEG"
    elif a["T"]*b["T"]==0:
        label = "ZERO"
    else:
        label = "MIXED"
    return dict(info,sign=label)


def pairwise(ft, held, q, grads, names):
    K,F = ft.geo.K,ft.geo.F
    a,b = [K @ x if x is not None else None for _,x in grads]
    for i in sorted(names):
        if i==held:
            pair = [normalize(x,ft.geo) for x in (b,a)]
            sim = cos(a,b,F)
            flag = "SELF"
            eligible = a is not None and b is not None
        else:
            eligible = i in ft.projected
            if eligible:
                u,w = ft.projected[i]
                v = normalize((u+w)/2,ft.geo)
                pair = [v,v]
                sim = common_mean([cos(u,b,F),cos(w,a,F)])
            else:
                pair,sim = [None,None],None
            flag = "WITHIN" if names[i]==names[held] else "CROSS"
        state = "NO_SUPPORT" if not eligible else (
            "OK" if all(v is not None for v in pair) else "ZERO_DIRECTION")
        yield dict(source=i,relation=flag,state=state,cosine=sim,**readings(q,pair,grads))
