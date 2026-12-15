"""Independent audit for STABILITY01. No import of production or prior analyses."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"

import csv
from collections import defaultdict, Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

FREEZE = "26e872f4887b798fe1c05d4c39124a3694220b46"
EXEC = "bd5a4aade8a30d96b7f098ae40a022d821f24f1a"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_STABILITY01"
ARMS = ("EQ", "RIDGE", "CUT", "DIAG")
TEN = [0,1,2,3,4,5,6,7,8,10]
FLAGS = ("H1", "T_improves", "T_positive", "L_ok", "H2")
DIFFS = ("D", "T", "L", "T_star", "L_star", "W", "B_all")
STATS = ("B_kl", *DIFFS, *("diff_"+k for k in DIFFS))
ERRORS = defaultdict(float)


def must(ok, label):
    if not ok:
        raise ValueError(str(label))


def eq(x, y, tag):
    a, b = np.asarray(x, float), np.asarray(y, float)
    must(a.shape == b.shape, tag)
    err = float(np.max(abs(a-b)/(1+abs(b))))
    must(err <= 1e-8, (tag, err))
    ERRORS[tag] = max(ERRORS[tag], err)


def indexes(root, name, cols):
    path = root/name
    with (gzip.open(path,"rt",encoding="utf8") if name.endswith(".gz") else path.open(encoding="utf8")) as fp:
        out = {}
        for r in csv.DictReader(fp):
            k = tuple(int(r[c]) if c in ("fold","rep","d") else r[c] for c in cols.split())
            must(k not in out, ("duplicate", k))
            out[k] = r
    return out


def blob(sha, path, digest=None):
    b = subprocess.check_output(["git","show",sha+":"+path])
    if digest:
        must(hashlib.sha256(b).hexdigest() == digest, path)
    return b


def source(root):
    prov = json.loads((root/"provenance.json").read_bytes())
    cfg = json.loads(blob(FREEZE,SRC+"/design.json",prov["design_sha256"]))
    blob(FREEZE,SRC+"/PROTOCOL.md",prov["protocol_sha256"])
    must(prov["execution_commit"] == EXEC and prov["protocol_commit"] == FREEZE and cfg == prov["config"],
         "protocol or execution")
    data = json.loads(blob(cfg["input"],cfg["path"],cfg["sha256"]))
    raw = blob(cfg["base"],cfg["prior"]+"/masks.csv",cfg["prior_hashes"]["masks.csv"])
    swaps = [np.array(list(map(int,format(int(r["swap_hex"],16),"0384b")))).reshape(12,32)
             for r in csv.DictReader(io.StringIO(raw.decode()))]
    ordered = sorted(data,key=lambda r:(r["prefix_id"],r["rollout_index"],r["batch"]))
    must([(r["prefix_id"],r["rollout_index"],r["batch"]) for r in ordered] ==
         [(f"X{i:02}",j,b) for i in range(12) for j in range(32) for b in "AB"], "G32 grid")
    must(len(swaps)==512 and sum(r["cost_tokens"] for r in data)==277653, "input counts")
    grid = np.array([r["score"]+[r["cost_tokens"],r["V0"],r["V1"]] for r in ordered]).reshape(12,32,2,67)
    dev = np.array([r["device_sha256"] for r in ordered]).reshape(12,32,2)
    must((dev[:,:,0]==dev[:,:,1]).all(), "devices")
    return grid,dev[:,:,0],swaps


def maps(ref, lab, d):
    """Invert a saddle system with explicit forbidden basis vectors. SVD on the design itself."""
    X = ref[..., :d].reshape(-1,d)
    N = len(X)
    g = (ref[...,lab].ravel() @ X)/N
    F = (X.T/N) @ X
    _, s, axes = np.linalg.svd(X,full_matrices=False)
    drop = axes[(s**2/N) < np.trace(F)/(4*d)]
    for name in ARMS:
        M = F.copy()
        if name == "RIDGE":
            M.flat[::d+1] += np.trace(F)/(4*d)
        if name == "DIAG":
            M[~np.eye(d,dtype=bool)] *= .75
        if name == "CUT" and len(drop):
            Nmat = np.vstack((g,drop))
            vals = s[:d-len(drop)]**2/N
        else:
            Nmat = g[None,:]
            vals = np.linalg.svd(M,compute_uv=False)
        # All observed constraints active. A failure here cannot silently relax the constraint.
        rows = len(Nmat)
        must(np.linalg.matrix_rank(Nmat)==rows,"equality independent")
        sysmat = np.block([[M,Nmat.T],[Nmat,np.zeros((rows,rows))]])
        P = np.linalg.inv(sysmat)[:d,:d]
        eq(Nmat@P,np.zeros((rows,d)),"KKT constraints")
        yield name, (P,X,g,drop,len(vals),vals[0]/vals[-1])


def sample(data):
    """Pairwise-difference identity for the unbiased within-success covariance."""
    n = data[:,:,-1].sum(axis=1).astype(int)
    out = np.zeros((12,64))
    for i in range(12):
        if n[i] < 2:
            continue
        r = data[i,data[i,:,-1]==1]
        j,k = np.triu_indices(n[i],k=1)
        out[i] = (r[k,64]-r[j,64]) @ (r[j,:64]-r[k,:64]) / (n[i]*(n[i]-1))
    return n, out


def independent(m, a, b, test, ref):
    P,X,g,weak,rank,cond = m
    raw = P@a
    v = raw*np.sqrt(.02*len(X))/np.linalg.norm(X@raw)
    t = test[...,:len(v)]@v
    cost, y = test[...,64], test[...,65]
    dp = np.einsum("ij,ij->i",t,y)/24
    neg = -np.minimum(dp,0)
    fall = ((cost.mean(1)[:,None]-cost)*t).mean(1)
    wk = np.array([(c[h==1].mean()-c[h==1]) @ u[h==1] if h.sum() else 0.
                   for c,h,u in zip(cost,y,t)])/y.sum()
    kl = np.einsum("ij,ij->i", t, t)/48
    k = float(kl.mean())
    T, L = float(b@v), float(neg.mean())
    Z = np.vstack([a,b])
    en = Z @ P @ Z.T
    E = np.trace(en)*.5
    aux = dict(weak_share=float((weak@v)@(weak@v)/(v@v)), rank=rank, condition=cond,
               C_kl=np.mean((X@v)**2)*.5,C_dp=g@v,active=1, E=E,S=en[1,0],ratio=en[1,0]/E,
               T=T,L=L,B_kl=k,D=abs(k-.01),multiplier=k*100,drift=k-.01,excess=max(0,k-.01),
               W=wk.sum(),B_all=fall.mean(),B_dp=dp.mean(),B_worst=dp.min(),
               T_star=T*.1/np.sqrt(k),L_star=L*.1/np.sqrt(k))
    if ref is not None:
        aux["cos_EQ"] = (X@ref)@(X@v)/(len(X)*.02)
    eq(aux["C_kl"],.01,"matched scale")
    eq(aux["C_dp"],0.,"equality")
    return v,aux,(dp,neg,fall,wk,kl)


def indicators(r, base):
    h1 = int(r["D"] < base["D"])
    up = int(r["T"] > base["T"])
    pos = int(r["T"] > 0.)
    safe = int(r["L"] <= base["L"])
    return dict(zip(FLAGS,(h1,up,pos,safe,h1*up*pos*safe)))


def quantiles(x):
    sorted_values = sorted(x)
    result = []
    for level in (1,20,39):
        at, part = divmod(level*(len(x)-1),40)
        result.append((sorted_values[at]*(40-part)+sorted_values[min(at+1,len(x)-1)]*part)/40)
    return result


def reduce_group(key, rows):
    valid = [r for r in rows if r["status"]=="OK"]
    entry = dict(zip(("fold","label","d","arm"),key))
    entry.update(planned=len(rows), valid=len(valid), paired=len(valid))
    for name in FLAGS:
        entry[name] = sum(int(r[name]) for r in valid)
    for name in STATS:
        x = [float(r[name]) for r in valid]
        entry[name+"_n"] = len(x)
        entry[name+"_negative"] = sum(a<0 for a in x)
        entry[name+"_positive"] = sum(a>0 for a in x)
        entry[name+"_zero"] = x.count(0.)
        for suffix, v in zip(("_lo","_median","_hi"),quantiles(x)):
            entry[name+suffix] = v
    return entry


def controls(root):
    items = json.loads((root/"control.json").read_bytes())
    must(len(items)==8 and len({(r["arm"],r["case"]) for r in items})==8, "matrix grid")
    for item in items:
        arm = item["arm"]
        x,y = dict(CUT=(1,0), DIAG=(1,5), EQ=(1,5), RIDGE=(100/117,20/21))[arm]
        t = (.02/(x*x+.04*y*y))**.5
        k = .5*t*t*(x*x+(.04 if item["case"] else 1.)*y*y)
        eq(item["v"],[x*t,y*t,0.],"control vector")
        eq([item[m] for m in ("C_kl","B_kl","D","T")],[.01,k,abs(k-.01),t*(x+.2*y)],"control")


def audit(root, dest):
    ERRORS.clear()
    grid, dev, swaps = source(root)
    controls(root)
    groupcols = "fold rep label d scope block arm"
    actual = indexes(root,"observed.csv",groupcols)
    extra = indexes(root,"exchanges.csv.gz",groupcols)
    must((len(actual),len(extra)) == (576,24576) and not actual.keys() & extra.keys(),"grid sizes")
    actual.update(extra)
    supp = indexes(root,"support.csv","fold rep label")
    prefix = indexes(root,"prefix.csv",groupcols+" x")
    halves = indexes(root,"left_right.csv","fold label d scope arm")
    groups = indexes(root,"exchange_summary.csv","fold label d arm")
    count, ties = Counter(), []
    raw_groups, clean_groups = defaultdict(list), defaultdict(list)
    summary_keys = ("fold","label","d","arm")
    for f in range(4):
        ix = np.where(np.arange(32)//8!=f)[0]
        ref = grid[:,8*f:8*f+8]
        for js in (ix, range(8*f,8*f+4),range(8*f+4,8*f+8)):
            must(np.all((dev[:,js]==dev[:,:1]).sum(1)==len(js)//2),"device balance")
        banks = {(blk,lab,d,m):info for blk,part in (("C",ref),("LEFT",ref[:,:4]),("RIGHT",ref[:,4:]))
                 for lab,j in (("V0",65),("V1",66)) for d in (16,32,64) for m,info in maps(part,j,d)}
        for rep in range(-1,128):
            flip = swaps[rep][:,ix] if rep >= 0 else np.zeros((12,24),int)
            batch = [grid[np.arange(12)[:,None],ix[None,:],p] for p in (flip,1-flip)]
            for lab, col in (("V0",65),("V1",66)):
                A,B = [v[...,list(range(65))+[col]] for v in batch]
                na,ua = sample(A)
                nb,ub = sample(B)
                saved = supp.pop((f,rep,lab))
                must(all(int(saved[b+f"{i:02}"])==n[i] for b,n in (("A",na),("B",nb))
                         for i in range(12)), "counts")
                count["support"] += 1
                for d in (16,32,64):
                    for scope, ids in (("FULL12",range(12)),("TEN",TEN)):
                        missing = ".".join(str(i) for i in ids if min(na[i],nb[i])<2)
                        directions = {}
                        for blk in (["C"] if rep>=0 else ["C","LEFT","RIGHT"]):
                            for arm in ARMS:
                                key = (f,rep,lab,d,scope,blk,arm)
                                r = actual.pop(key)
                                count["cells"] += 1
                                must(r["unsupported"]==missing and r["status"]==(
                                    "NOT_ESTIMABLE" if missing else "OK"), "support rule")
                                edited = r.copy()
                                if scope=="TEN" and rep>=0:
                                    group = (f,lab,d,arm)
                                    raw_groups[group].append(r)
                                    clean_groups[group].append(edited)
                                if missing:
                                    must(all(not t for k,t in r.items() if k not in
                                             groupcols.split()+["unsupported","status"]), "missing value")
                                    count[scope+"_missing"] += 1
                                    continue
                                count["valid"] += 1
                                info = banks[blk,lab,d,arm]
                                a,b = ua[ids,:d].mean(0),ub[ids,:d].mean(0)
                                v,diag,parts = independent(info,a,b,B,directions.get((blk,"EQ")))
                                directions[blk,arm] = v
                                if arm=="EQ":
                                    base = diag.copy()
                                    must(not r["cos_EQ"], "reference self comparison")
                                for name in DIFFS:
                                    diag["diff_"+name] = diag[name]-base[name]
                                eq([r[k] for k in diag],list(diag.values()),"paired readouts")
                                flags = indicators(diag,base)
                                must(indicators({k:float(r[k]) for k in DIFFS},
                                    {k:float(rr[k]) for k in DIFFS} if arm!="EQ" else
                                    {k:float(r[k]) for k in DIFFS})=={k:int(r[k]) for k in FLAGS},
                                    "raw comparison bookkeeping")
                                if arm=="EQ":
                                    rr = r
                                if arm=="CUT" and info[-2]==d:
                                    # F, g and the retained subspace exactly coincide, irrespective of roundoff.
                                    eq(v,directions[blk,"EQ"],"algebraic tie")
                                    must(flags["H1"]==flags["H2"]==flags["T_improves"]==0
                                         and flags["L_ok"]==1,"algebraic flags")
                                    ties.append({**dict(zip(groupcols.split(),key)),
                                        **{k:int(r[k]) for k in FLAGS},
                                        **{"exact_"+k:i for k,i in flags.items()},
                                        **{k:float(r[k]) for k in ("diff_D","diff_T","diff_L")}})
                                    edited.update(flags)
                                    for k in DIFFS:
                                        edited[k] = rr[k]
                                        edited["diff_"+k] = 0.
                                else:
                                    must(flags=={k:int(r[k]) for k in FLAGS},("independent signs",key))
                                if rep < 0:
                                    dp,harm,fall,wk,kl = parts
                                    for x in range(12):
                                        rec = prefix.pop(key+(f"X{x:02}",))
                                        must(int(rec["in_objective"]) == (x in ids) and int(rec["nA"])==na[x]
                                             and int(rec["nB"])==nb[x],"prefix support")
                                        if nb[x]>=2:
                                            eq(rec["T"],ub[x,:d]@v,"individual T")
                                        else:
                                            must(not rec["T"],"undefined T")
                                        eq([rec[k] for k in ("dp","harm","all_gain","W_part","kl")],
                                           [dp[x],harm[x],fall[x],wk[x],kl[x]],"individual risks")
                                        count["prefix"] += 1
                        if rep < 0:
                            for arm in ARMS:
                                h = halves.pop((f,lab,d,scope,arm))["cos_LR"]
                                if missing:
                                    must(not h,"missing rotation")
                                else:
                                    left,right = (directions[t,arm] for t in ("LEFT","RIGHT"))
                                    Z = B[...,:d].reshape(-1,d)
                                    FB = Z.T@Z/len(Z)
                                    eq(h,left@FB@right/np.sqrt((left@FB@left)*(right@FB@right)), "half cosine")
                                count["left_right"] += 1
    corrected = []
    for key in sorted(raw_groups):
        values = reduce_group(key,raw_groups[key])
        old = groups.pop(key)
        must(set(values)==set(old) and all(str(values[k])==old[k] for k in summary_keys),"aggregate keys")
        numeric = [k for k in values if k not in summary_keys]
        eq([old[k] for k in numeric],[values[k] for k in numeric],"allocation summary")
        corrected.append(reduce_group(key,clean_groups[key]))
    must(not any([groups,supp,actual,prefix,halves]) and len(corrected)==96, "unused records")
    count["exchange_groups"] = len(corrected)
    status = json.loads((root/"execution_status.json").read_bytes())
    must(status["real"]["planned"]==count["cells"] and status["real"]["status"]["TEN"]["OK"]==count["valid"]
         and all(status[k]==0 for k in ("gpu_jobs","model_forward","generated_tokens","backprop","training","updates")),
         "run metadata")
    for name, rows in (("algebraic_ties.csv",ties),("audited_exchange_summary.csv",corrected)):
        with (dest/name).open("x",encoding="utf8",newline="") as fp:
            writer = csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    report = dict(status="PASS_WITH_EXPLICIT_TIE_CORRECTION", protocol=FREEZE, execution=EXEC,
                  matrix_controls=8, verified=dict(count), max_scaled_error=dict(ERRORS),
                  algebraic_ties=len(ties), max_tie_abs_diff={k:max(abs(t[k]) for t in ties)
                  for k in ("diff_D","diff_L","diff_T")},
                  raw_flags_changed={k:sum(t[k]!=t["exact_"+k] for t in ties) for k in FLAGS},
                  tie_scope=sorted({(r["scope"],r["d"],r["fold"],r["block"],r["arm"]) for r in ties}),
                  external_science_review="PENDING")
    (dest/"independent_verification.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",
                                                       encoding="utf8",newline="\n")
    return report


if __name__ == "__main__":
    dest = Path(sys.argv[2])
    dest.mkdir(parents=True,exist_ok=False)
    print(json.dumps(audit(Path(sys.argv[1]),dest),indent=2))
    print("CPU seconds",time.process_time())
