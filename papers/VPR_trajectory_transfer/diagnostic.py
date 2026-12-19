"""Post-hoc paper diagnostics. NumPy only. No generation, training or text access.
Run python diagnostic.py ROOT_OF_FIXED_REPOSITORY > diagnostic.json.
"""
from pathlib import Path
import hashlib, json, sys
import numpy as np

REV = "936ceb785fe4f50500037e64d0b748d989629181"
DIR = Path("validation/RQ03_S3_GEOMETRY_E002_LLMVAR01")
SEED = 295331153913261361
STRATA = ("gsm8k", "math")
NBOOT = 10000
METRICS = ("V0", "V1", "all_tokens")
ROOT = Path(sys.argv[1])
manifest = json.loads((ROOT / DIR / "artifact_manifest.json").read_bytes())["files"]


def load(name):
    p = DIR / "export" / (name + ".json")
    b = (ROOT / p).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(b).hexdigest() == manifest[p.as_posix()]["sha256"]
    return json.loads(b)


def table(phase):
    src = load(phase)
    keyed = {(r["ds"],r["id"],r["rep"],r["a"]):
             (r["v0"],r["v1"],r["input"]+r["out"]) for r in src}
    n = 64 if phase == "fit" else 192
    assert len(src) == len(keyed) == n*16
    keys = [sorted({r["id"] for r in src if r["ds"] == d}) for d in STRATA]
    assert all(len(x) == n for x in keys)
    return np.array([[[[keyed[d,q,h,a] for a in range(4)] for h in (0,1)]
                     for q in qs] for d, qs in zip(STRATA,keys)], dtype=float)


def weights(t, rate, score=0):
    ok, c = t[...,score], t[...,2]
    u = ok * np.exp(-rate*c)
    z = u.sum(-1,keepdims=True)
    w = ((1-ok) + ok.sum(-1,keepdims=True)*u/np.where(z>0,z,1)) / t.shape[-2]
    assert np.allclose(w.sum(-1),1)
    assert np.allclose((w*ok).sum(-1),ok.mean(-1))
    return w


def interval(f, x):
    y = x.reshape(-1,3)
    return dict(mean=y.mean(0).tolist(), ci95=np.quantile(f@y,[.025,.975],axis=0).tolist(),
                strata=x.mean(1).tolist())


def boot(n):
    gen = np.random.Generator(np.random.PCG64(SEED))
    f = np.zeros((NBOOT,2*n))
    for j in range(2):
        ix = gen.integers(n,size=(NBOOT,n))+n*j
        np.add.at(f, (np.arange(NBOOT)[:,None], ix), 1)
    return f/(2*n)


def swaps(t, f, rate):
    w = weights(t, rate)
    base = t.mean((2,3))
    own = (w[...,None]*t).sum(3).mean(2)
    other = (w[...,None]*t[:,:,::-1]).sum(3).mean(2)
    diff = .5*((w[:,:,0]-w[:,:,1])[...,None]*(t[:,:,0]-t[:,:,1])).sum(2)
    assert np.allclose(diff,own-other)
    k = (t[...,0].sum(-1)>=2)
    moved = np.any(abs(w-.25)>1e-12,axis=-1)
    assert not (moved & ~k).any()
    return dict(same=interval(f,own-base), fresh=interval(f,other-base),
                fresh_minus_same=interval(f,other-own),
                first_to_second=interval(f, (w[:,:,0,:,None]*t[:,:,1]).sum(2)-t[:,:,1].mean(2)),
                second_to_first=interval(f, (w[:,:,1,:,None]*t[:,:,0]).sum(2)-t[:,:,0].mean(2)),
                eligible=int(k.sum()), nonuniform=int(moved.sum()), units=int(moved.size))


def projection(t, f):
    # For each question, empirical law over eight action-by-replica slots.
    x = t.reshape(2,t.shape[1],8,3)
    mass = weights(x, 1/64).reshape(t.shape[:-1])
    pi = mass.sum(2)
    conditional = t.mean(2)
    prior = t.mean((2,3))
    ideal = (t*mass[...,None]).sum((2,3))
    routed = (conditional*pi[...,None]).sum(2)
    # The covariance identity computed without differentiating.
    success = t[...,0]
    p = success.mean((2,3))
    expw = np.exp(-t[...,2]/64)
    z = (success*expw).sum((2,3))/np.maximum(1,success.sum((2,3)))
    w = expw/np.where(z>0,z,1)[...,None,None]
    delta = routed-prior
    rhs = ((success*(w-1))[...,None]*conditional[:,:,None,:,:]).mean((2,3))
    err = abs(rhs-delta).max()
    assert err<1e-9
    assert np.allclose(ideal[:,:,0],p)
    assert np.all(ideal[:,:,2] <= prior[:,:,2]+1e-9)
    # KL forward projection onto a dataset-only router (same empirical data).
    bar = pi.mean(1,keepdims=True)
    within = (mass*np.log(mass/(pi[:,:,None,:]/2))).sum((2,3))
    between = (pi*np.log(pi/bar)).sum(2)
    total = (mass*np.log(mass/(bar[:,:,None,:]/2))).sum((2,3))
    assert np.allclose(within+between,total)
    grouped = (conditional*bar[...,None]).sum(2)
    # The pooled test-set router is descriptive. Do not treat it as locked in a bootstrap.
    return dict(baseline=prior.mean((0,1)).tolist(), ideal=interval(f,ideal-prior),
                action_only=interval(f,delta), dataset_only_descriptive=(grouped-prior).mean((0,1)).tolist(),
                kl_nats=[float(z.mean()) for z in (within,between,total)],
                max_identity_error=float(err), unsupported=int((p==0).sum()),
                question_s_down=int((delta[...,0]<-1e-12).sum()),
                question_s_up=int((delta[...,0]>1e-12).sum()))


def locked(test, fit, f):
    p = load('policies')
    # Validate exact links to the frozen empirical projection on the fit set.
    fit_q = weights(fit.reshape(2,-1,8,3),1/64).reshape(fit.shape[:-1]).sum(2).mean(1)
    assert np.allclose(fit_q, [p[d]['weights']['projected'] for d in STRATA])
    cond = test.mean(2)
    results = {}
    for name in p[STRATA[0]]["weights"]:
        q = np.array([p[d]["weights"][name] for d in STRATA])
        results[name] = (q[:,None,:,None]*cond).sum(2)
    assert np.allclose(results["prior"], test.mean((2,3)))
    check = json.loads((ROOT / DIR / "results.json").read_bytes())
    for method, x in results.items():
        for idx,v in enumerate(('v0','v1')):
            item = check['expected'][v]['policies'][method]['all']
            assert abs(item['success']-x.mean((0,1))[idx])<1e-10
            assert abs(item['cost']-x.mean((0,1))[2])<1e-9
    return dict(means={k:x.mean((0,1)).tolist() for k,x in results.items()},
        projected_minus_prior=interval(f,results["projected"]-results["prior"]),
        kl_minus_prior=interval(f,results["KL"]-results["prior"]),
        kl_minus_standard=interval(f,results["KL"]-results["standard"]))


def main():
    fit, test = table("fit"), table("test")
    f = boot(192)
    out = dict(status="POST_HOC_DIAGNOSTICS",rev=REV,columns=METRICS, stratum_order=STRATA,seed=SEED,
               B=NBOOT, projection=projection(test,f), locked=locked(test,fit,f),
               paired={str(b):swaps(test,f,1/b) for b in (32,64,128)})
    assert np.allclose(weights(test,0),.25)
    print(json.dumps(out,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2))


if __name__ == "__main__":
    main()
