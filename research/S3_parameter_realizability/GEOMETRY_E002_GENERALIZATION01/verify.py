"""Second implementation, reading Git blobs, no production imports or fitted values."""
import os
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS","OMP_THREAD_LIMIT"):
    os.environ[var] = "1"

from collections import defaultdict,Counter
import csv
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

FREEZE = "2281644654934331f38573dc385ef4eeaf75929c"
EXEC = "50c0ab59884fc44a5f944eb4d6977e193fa501d8"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_GENERALIZATION01"
ARMS = ["A_ONLY","B_ONLY","MEAN","UNIT","REPEAT","SHARED"]
NAMES = [f"X{i:02d}" for i in range(12)]
SMALL = NAMES[:9]+["X10"]
ERR = defaultdict(float)
COUNT = Counter()


def must(test, msg):
    if not test:
        raise ValueError(str(msg))


def check(old,new,tag):
    must(set(old)==set(new),(tag,set(old)^set(new)))
    a,b = [],[]
    for k,x in new.items():
        if isinstance(x,str) or x is None:
            must(old[k]==("" if x is None else x),(tag,k,old[k],x))
        else:
            a.append(float(old[k]))
            b.append(x)
    if b:
        y = np.asarray(b,dtype=float)
        err = np.max(abs(np.array(a)-y)/(1+abs(y)))
        must(err <= 1e-8,(tag,err))
        ERR[tag] = max(float(err),ERR[tag])
    COUNT[tag] += 1


def blob(commit, path, digest):
    v = subprocess.check_output(["git","show",commit+":"+path])
    must(hashlib.sha256(v).hexdigest()==digest,path)
    return json.loads(v) if path.endswith(".json") else v


def dataset(folder):
    prov = json.loads((folder/"provenance.json").read_bytes())
    must((prov["protocol_commit"],prov["execution_commit"])==(FREEZE,EXEC),"version")
    cfg = blob(FREEZE,SRC+"/design.json",prov["design_sha256"])
    must(cfg==prov["config"],"design")
    blob(FREEZE,SRC+"/PROTOCOL.md",prov["protocol_sha256"])
    data = blob(cfg["input"],cfg["path"],cfg["sha256"])
    p = blob(cfg["input"],cfg["manifest"],cfg["manifest_sha256"])["prefixes"]
    must(len(p)==len(set(v["question_text_sha256"] for v in p))==12,"unique questions")
    names = {r["prefix_id"]:r["dataset"] for r in p}
    ids = [(v["prefix_id"],v["batch"],v["rollout_index"]) for v in data]
    must(sorted(ids)==list(product(NAMES,"AB",range(32))),"G32 path coverage")
    raw = np.array([r["score"]+[r["cost_tokens"],r["V0"],r["V1"]] for _,r in sorted(zip(ids,data))])
    must(raw.shape==(768,67) and np.isfinite(raw).all(),"source values")
    return names,dict(zip(NAMES,raw.reshape(12,2,32,67)))


def read(root,name,fields):
    path = root/(name+".csv")
    with (path.open(encoding="utf8") if path.exists() else gzip.open(str(path)+".gz","rt",encoding="utf8")) as f:
        out = {}
        for r in csv.DictReader(f):
            key = tuple(r.pop(k) for k in fields.split())
            must(key not in out,("duplicate",key))
            out[key] = r
    return out


def signals(q,j,d,idx):
    # Pairwise covariance identity within each success set. No mean-centering code in common.
    result = []
    for batch in q:
        sub = batch[idx]
        keep = sub[sub[:,j]>0]
        n = len(keep)
        v = None
        if n>=2:
            lo,hi = np.tril_indices(n,k=-1)
            v = (keep[hi,64]-keep[lo,64]) @ (keep[lo,:d]-keep[hi,:d])/(n*(n-1))
        result.append((n,v))
    return result


def unit(u):
    if u is None or np.linalg.norm(u)<=1e-10:
        return None
    return u/np.linalg.norm(u)


def avg(x):
    return float(sum(x)/len(x)) if x else None


def dot(a,b):
    return None if a is None or b is None else float(a@b)


def fit(train,C,signals_by_src,d,j,metric):
    # Explicit equality via augmented equations. Work in whitened Fisher coordinates.
    obs = np.vstack([mat[:,C,:].reshape(-1,67) for mat in train.values()])
    X = obs[:,:d]
    scale = len(X)
    g = (obs[:,j] @ X)/scale
    _,sv,axes = np.linalg.svd(X/np.sqrt(scale),full_matrices=False)
    W = sv[:,None]*axes
    F = W.T@W
    A = F.copy()
    if metric=="RIDGE":
        A.flat[::d+1] += (X*X).mean()*.25
    system = np.block([[A,g[:,None]],[g[None,:],np.zeros((1,1))]])
    operator = np.linalg.solve(system,np.eye(d+1))[:d,:d]
    P = W@operator
    must(np.max(abs(operator@g))<1e-8 and sv[-1]**2>sv[0]**2*1e-10,"rank or equality")
    pos,neg,info = [],[],{}
    for i in train:
        (na,a),(nb,b) = signals_by_src[i]
        info[i] = dict(nA=na,nB=nb,eligible=int(min(na,nb)>=2),r=None,h=None,
                       UNIT=None,REPEAT=None,SHARED=None)
        if min(na,nb)>=2:
            pos.append(P@a)
            neg.append(P@b)
    active = [i for i in train if info[i]["eligible"]]
    U,V = np.array(pos),np.array(neg)
    # No raw degeneracies in this archive. A change in that fact must not pass silently.
    must(len(active)>=2 and min(np.linalg.norm(a) for a in [*U,*V,*(U+V)])>2e-10,"training support")
    cross = np.stack([unit(x) for x in U])@np.stack([unit(x) for x in V]).T
    ri = cross.diagonal()
    hi = ((cross+cross.T).sum(0)-2*ri)/(2*(len(ri)-1))
    rep = np.where(ri>1e-10,ri,0.)
    both = rep*np.where(hi>1e-10,hi,0.)
    for k,i in enumerate(active):
        info[i].update(UNIT=1.,r=ri[k],h=hi[k],REPEAT=rep[k],SHARED=both[k])
    indiv = np.stack([unit(x) for x in U+V])
    vecs = [U.mean(0),V.mean(0),(U+V).mean(0)*.5,indiv.mean(0)]
    vecs += [w@indiv/w.sum() if w.sum()>0 else None for w in (rep,both)]
    def scale_v(q):
        return None if unit(q) is None else np.linalg.solve(W,unit(q)*np.sqrt(.02))
    return (dict(zip(ARMS,[scale_v(q) for q in vecs])),info,P,scale_v,F,g,
            (sv[0]/sv[-1])**2,dict(zip(active,zip(U,V))))


def evaluation(raw,Y,grads,vec):
    out = dict(eval_nA=grads[0][0],eval_nB=grads[1][0])
    if any(x is None for x in vec):
        return dict(out,sign="NO_DIRECTION")
    for suffix,rows,v,(_,a) in zip(("_A","_B"),raw,vec,grads):
        c = rows[:,64]
        t = rows[:,:len(v)]@v
        dp = np.mean(t*rows[:,Y])
        k = np.mean(t**2)*.5
        score = dot(v,a)
        values = dict(T=score,U=-np.mean(c*(t-t.mean())),s=dp,L=max(0,-dp),k=k,D=abs(.01-k),
                      Tstar=None if score is None else score*.1/np.sqrt(k))
        out.update({name+suffix:x for name,x in values.items()})
    for name in values:
        l,r = out[name+"_A"],out[name+"_B"]
        out[name] = None if l is None or r is None else .5*(l+r)
    if out["T"] is None:
        out["sign"] = "NOT_ESTIMABLE"
    else:
        l,r = out["T_A"],out["T_B"]
        out["sign"] = ("ZERO" if l==0 or r==0 else "MIXED" if (l<0)!=(r<0) else
                       "BOTH_NEG" if l<0 else "BOTH_POS")
    return out


def shape(record, expected):
    # Empty numeric fields must be blank when the direction or target is unavailable.
    return {key:expected.get(key) for key in record} if set(expected)<=set(record) else expected


def stats(records):
    good = [a for a in records if a.get("T") is not None]
    issued = [a for a in records if a["state"]=="OK"]
    cnt = Counter(a["sign"] for a in records)
    st = Counter(a["state"] for a in records)
    v = dict(planned=len(records),directions=len(issued),valid=len(good),
             both_neg=cnt["BOTH_NEG"],both_pos=cnt["BOTH_POS"],mixed=cnt["MIXED"],zero=cnt["ZERO"],
             missing_target=cnt["NOT_ESTIMABLE"],worst_s=min([r["s"] for r in issued],default=None))
    for state in ("NO_SUPPORT","NO_WEIGHT","ZERO_DIRECTION"):
        v[state] = st[state]
    for k in ["T","T_A","T_B","Tstar","k","D","U","s","L"]:
        v[k] = avg([x[k] for x in records if x.get(k) is not None])
    v["complete_T"] = v["T"] if len(good)==len(records) else None
    return v


def deltas(method,reference,suffix):
    ix = [i for i,a in enumerate(method) if a.get("T") is not None and reference[i].get("T") is not None]
    z = {"n":len(ix),"wins":sum(method[i]["T"]>reference[i]["T"] for i in ix)}
    for k in ("T","Tstar","U","s","L","k","D"):
        z["delta_"+k] = avg([method[i][k]-reference[i][k] for i in ix])
    return {name+"_vs_"+suffix:x for name,x in z.items()}


def summaries(rows,pairs,domains,saved,relations,setting):
    for name,scope in (("TEN",SMALL),("FULL12",NAMES)):
        for rel in ("SELF","CROSS","WITHIN"):
            entries = [pairs[x,y] for x,y in product(scope,repeat=2) if pairs[x,y]["relation"]==rel]
            c = [a["cosine"] for a in entries if a["cosine"] is not None]
            r = dict(**stats(entries),defined_cos=len(c),cosine=avg(c),aligned=sum(y>0 for y in c),
                     conflict=sum(y<0 for y in c),orthogonal=c.count(0.))
            check(relations.pop(setting+(name,rel)),r,"relations")
        for subset,mode,arm in product(("ALL","gsm8k","math"),("SAME","OTHER","LOO"),ARMS):
            questions = [x for x in scope if subset in ("ALL",domains[x])]
            proposed = [rows[mode,x,arm] for x in questions]
            baseline = [rows[mode,x,"MEAN"] for x in questions]
            new,ref = stats(proposed),stats(baseline)
            new.update(deltas(proposed,baseline,"MEAN"))
            if mode=="LOO":
                new.update(deltas(proposed,[pairs[x,x] for x in questions],"SELF"))
                if arm=="SHARED":
                    if new["complete_T"] is None or ref["complete_T"] is None:
                        new["joint"] = "INCOMPLETE"
                    else:
                        ok = new["T"]>0 and new["delta_T_vs_MEAN"]>0 and new["both_pos"]>=ref["both_pos"]
                        new["joint"] = "YES" if ok and new["L"]<=ref["L"] else "NO"
            old = saved.pop(setting+(name,subset,mode,arm))
            check(old,shape(old,new),"summary")


def controls(folder):
    records = json.loads((folder/"controls.json").read_bytes())
    expected = {"strong_opposition":[-1,-1,-1,1,1,1],"reversed_target":[1,1,1,-1,-1,-1],
                "mutual_opposition":[0]*6,"batch_flip":[1,-1,1,0,1,0]}
    for row in records:
        case = row["case"]
        for method,s in zip(ARMS,expected.pop(case)):
            state = "OK" if s else ("NO_WEIGHT" if method=="SHARED" else "ZERO_DIRECTION")
            must(state==row["states"][method],"analytic null")
            x = row["values"][method]
            must((x is None if not s else abs(x-s/np.sqrt(50))<1e-12),"analytic sign")
        for i,r in row["weights"].items():
            h = (0. if case=="batch_flip" else -1. if case=="mutual_opposition" or i=="3" else 1/3)
            mu = -1. if case=="batch_flip" and i=="1" else 1.
            must(abs(h-r["h"])<1e-12 and abs(mu-r["r"])<1e-12 and r["UNIT"]==1. and
                 abs(r["REPEAT"]-max(mu,0))<1e-12 and abs(r["SHARED"]-max(mu,0)*max(h,0))<1e-12,
                 "analytic weights")
    must(not expected,"all controls")


def audit(root):
    COUNT.clear()
    ERR.clear()
    domains,db = dataset(root)
    controls(root)
    keys = "fold label d metric "
    splits = read(root,"splits",keys+"mode target")
    weights = read(root,"source_weights",keys+"mode target source")
    readings = read(root,"holdouts",keys+"mode target method")
    pairs = read(root,"question_pairs",keys+"target source")
    table = read(root,"summary",keys+"scope subset mode method")
    rel = read(root,"relations",keys+"scope relation")
    support = Counter()
    for f,label,d,metric in product(range(4),("V0","V1"),(16,32,64),("EQ","RIDGE")):
        sk = (str(f),label,str(d),metric)
        col = 65 if label=="V0" else 66
        C = np.where(np.arange(32)//8==f)[0]
        keep = np.where(np.arange(32)//8!=f)[0]
        train_signals = {i:signals(x,col,d,keep) for i,x in db.items()}
        hold,pm,domain_check = {},{},{}
        for target in NAMES:
            ds = domains[target]
            test = db[target]
            grads = signals(test,col,d,np.arange(32))
            for mode in ("LOO","SAME","OTHER"):
                kk = sk+(mode,target)
                group = splits.pop(kk)
                ids = group["sources"].split(".")
                expected = set(NAMES)-{target}
                if mode=="SAME":
                    expected &= {x for x in NAMES if domains[x]==ds}
                if mode=="OTHER":
                    expected &= {x for x in NAMES if domains[x]!=ds}
                must(ids==sorted(expected) and target not in ids, ("holdout",kk))
                train = {x:db[x] for x in ids}
                fingerprint = hashlib.sha256()
                for x in ids:
                    for vals in (db[x][...,:d],db[x][...,64],db[x][...,col]):
                        fingerprint.update(vals.astype("<f8").tobytes())
                vecs,info,P,scale,F,g,cond,B = fit(train,C,{x:train_signals[x] for x in ids},d,col,metric)
                check(group,dict(dataset=ds,sources=".".join(ids),train_sha256=fingerprint.hexdigest(),
                      planned=len(ids),eligible=len(B),F_rows=len(ids)*16,signal_rows=len(ids)*48,
                      eval_rows=64,condition=cond,active=1),"splits")
                for i,r in info.items():
                    check(weights.pop(kk+(i,)),dict(dataset=ds,**r),"source_weights")
                for method,v in vecs.items():
                    record = readings.pop(kk+(method,))
                    saved_hash = record.pop("direction_sha256")
                    must((not saved_hash and v is None) or (v is not None and len(saved_hash)==64
                         and len(bytes.fromhex(saved_hash))==32),"direction tag")
                    if mode=="OTHER":
                        key = (ds,method)
                        if key in domain_check:
                            must(domain_check[key]==saved_hash,"transfer source id")
                            COUNT["other_identity"] += 1
                        domain_check[key] = saved_hash
                    state = "OK" if v is not None else "NO_WEIGHT"
                    must(v is not None or (method in ("SHARED","REPEAT") and
                         not any(x[method] for x in info.values())),"reason for abstention")
                    row = dict(dataset=ds,state=state,**evaluation(test,col,grads,[v,v]))
                    if v is not None:
                        row.update(C_kl=v@F@v/2,C_dp=g@v)
                        must(abs(row["C_kl"]-.01)<1e-8 and abs(row["C_dp"])<1e-8,"C gates")
                    check(record,shape(record,row),"holdouts")
                    hold[mode,target,method] = row
                    support[row["sign"]] += 1
                if mode!="LOO":
                    continue
                a,b = [P@x if x is not None else None for _,x in grads]
                for src in NAMES:
                    if src==target:
                        kind = "SELF"
                        vs = [scale(b),scale(a)]
                        similarity = dot(unit(a),unit(b))
                    else:
                        kind = "WITHIN" if domains[src]==ds else "CROSS"
                        vs = [None,None]
                        similarity = None
                        if src in B:
                            u,w = B[src]
                            vs = [scale(u+w)]*2
                            if a is not None and b is not None:
                                similarity = (unit(u)@unit(b)+unit(w)@unit(a))/2
                    state = "OK" if all(x is not None for x in vs) else "NO_SUPPORT"
                    row = dict(relation=kind,state=state,cosine=similarity,**evaluation(test,col,grads,vs))
                    old = pairs.pop(sk+(target,src))
                    check(old,shape(old,row),"question_pairs")
                    pm[target,src] = row
        summaries(hold,pm,domains,table,rel,sk)
    must(not any((splits,weights,readings,pairs,table,rel)),"unused rows")
    stated = json.loads((root/"execution_status.json").read_bytes())
    must(stated["real"]["valid_T"]==10368-support["NOT_ESTIMABLE"]-support["NO_DIRECTION"] and
         stated["real"]["status"]["NO_WEIGHT"]==support["NO_DIRECTION"],"output coverage")
    must(all(stated[k]==0 for k in ("gpu_jobs","model_forward","generated_tokens","backprop",
                                    "training","updates")),"compute boundary")
    return dict(status="PASS",freeze=FREEZE,execution=EXEC,analytic_cases=4,counts=dict(COUNT),
                signs=dict(support),tolerance=1e-8,max_scaled_error=dict(ERR),
                scientific_review="PENDING")


if __name__=="__main__":
    dest = Path(sys.argv[2])
    obj = audit(Path(sys.argv[1]))
    with dest.open("x",encoding="utf8",newline="\n") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(obj,indent=2))
    print("CPU seconds",time.process_time())
