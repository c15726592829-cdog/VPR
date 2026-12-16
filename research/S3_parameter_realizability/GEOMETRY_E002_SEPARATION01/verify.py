"""Recompute from immutable inputs with separate linear algebra, moments and losses.

Run from repository root. No imports from the experiment or its dependencies.
"""
import csv
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

BASE = "5eac820618fe5fb52d7c52664f6d78718663fb17"
FREEZE = "1d0bc4ab8f8772c1f4b749af79dbfffdb29be176"
EXEC = "a6fbd86f5e359eb57f9fafe301e2020813f1166a"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_SEPARATION01/"
FIELDS = "SGQHDNEP"
errors = defaultdict(float)
counts = Counter()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def compare(section, obtained, expected):
    diff = np.abs(np.asarray(obtained, float)-expected)/(1+np.abs(expected))
    worst = float(np.max(diff))
    check(worst <= 1.e-8, (section, worst))
    errors[section] = max(errors[section], worst)
    counts[section] += int(diff.size)


def match(section, row, **columns):
    for k,x in columns.items():
        if x is None or isinstance(x,str):
            check(row[k] == ("" if x is None else x), (section,k,row[k],x))
        else:
            compare(section,row[k],x)


def blob(commit, path):
    return subprocess.check_output(["git","show",commit+":"+path])


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_rows(b):
    return list(csv.DictReader(io.StringIO(b.decode())))


def index(rows, keys, num):
    d = {tuple(r[k] for k in keys.split()):r for r in rows}
    check(len(d)==len(rows)==num, keys)
    return d


def source(folder):
    p = json.loads((folder/"provenance.json").read_bytes())
    raw = blob(FREEZE,SRC+"design.json")
    cfg = json.loads(raw)
    check((cfg["base"],p["execution_commit"],p["protocol_commit"])==(BASE,EXEC,FREEZE),"commits")
    check(p["config"]==cfg and p["design_sha256"]==digest(raw) and
          p["protocol_sha256"]==digest(blob(FREEZE,SRC+"PROTOCOL.md")),"protocol")
    for k in ["prior","anchor","manifest","path"]:
        b = blob(BASE,cfg[k])
        check(digest(b)==cfg["sha256" if k=="path" else k+"_sha256"],k)
        if k in ("manifest","path"):
            check(b==blob(cfg["input"],cfg[k]),k)
    meta = json.loads(blob(BASE,cfg["manifest"]))["prefixes"]
    ids = [f"X{i:02}" for i in range(12)]
    for col in ("question_id_sha256","question_text_sha256","prompt_history_sha256"):
        check(len({r[col] for r in meta})==len(meta)==12,col)
    check({r["prefix_id"]:r["dataset"] for r in meta}==
          {x:"gsm8k" if j<6 else "math" for j,x in enumerate(ids)},"group")
    db = json.loads(blob(BASE,cfg["path"]))
    db.sort(key=lambda r:(r["prefix_id"],r["batch"],r["rollout_index"]))
    devices = defaultdict(set)
    for r,(x,side,i) in zip(db,product(ids,"AB",range(32)),strict=True):
        check((x,side,i)==(r["prefix_id"],r["batch"],r["rollout_index"]),"order")
        check(r["dataset"]==("gsm8k" if x<"X06" else "math") and 1<=r["cost_tokens"]<=1024,"path")
        check(len(r["score"])==64 and np.isfinite(r["score"]).all(),"score")
        check((r["V0_version"],r["V1_version"])==("V0","CAL01-V1.0"),"version")
        check(all(r[k]==int(r[k+"_status"]=="correct") for k in ("V0","V1")),"label")
        devices[x,i].add(r["device_sha256"])
    check(all(len(v)==1 for v in devices.values()),"paired")
    for j in range(12):
        check(len({r["gold_identity_sha256"] for r in db[j*64:j*64+64]})==1,"gold")
        for b in range(8):
            start = 64*j+8*b
            check(sorted(Counter(r["device_sha256"] for r in db[start:start+8]).values())==[4,4],"balance")
    check(sum(r["cost_tokens"] for r in db)==277653 and sum(r["V0"]!=r["V1"] for r in db)==135,"totals")
    inputs = np.array([[r["cost_tokens"],r["V0"],r["V1"],*r["score"]] for r in db],float)
    anchor = [r for r in read_rows(gzip.decompress(blob(BASE,cfg["anchor"])))
              if r["method"] in ("A_ONLY","B_ONLY") and r["mode"]=="LOO"]
    return cfg,inputs.reshape(12,2,32,67),index(anchor,"fold metric label d target method",1152)


def gradient(rows):
    if len(rows)<2:
        return None
    return -np.cov(rows,rowvar=False)[0,1:]


def enumeration(items):
    c = [2,3,9,4,5,18,8,2]
    z = [[2,0],[1,1],[0,3],[0,0],[-2,1],[2,-1],[1,4],[3,1]]
    x = np.column_stack((c,z))
    for rec,(n,k) in zip(items,[(4,2),(5,2),(6,3),(8,3),(8,4)],strict=True):
        results = []
        for sub in combinations(range(n),k):
            m = np.isin(np.arange(n),sub)
            a,b = gradient(x[:n][m]),gradient(x[:n][~m])
            results.append([*a,*b,a@b,.5*(a@a+b@b)])
        check((n,k,len(results))==(rec["n"],rec["m"],rec["splits"]),"sizes")
        for key in ["enumerated","formula"]:
            compare("enumeration",rec[key],np.mean(results,0))
    return sum(r["splits"] for r in items)


def components(a,b):
    # Compute squared deviations directly, without constructing the pair matrix.
    dot = lambda x,y:(x*y).sum(-1)
    A,B = a.mean(1),b.mean(1)
    ca,cb = [np.repeat(x.reshape(-1,2,4,8).mean(2),4,axis=1) for x in (a,b)]
    s = dot(A,B)
    g = dot(ca-A[:,None],cb-B[:,None]).mean(1)
    q = dot(a-ca,b-cb).mean(1)
    n = dot(a-b,a-b).mean(1)/2
    d = dot(a,b).mean(1)
    p = dot((8*A[:,None]-a)/7,b).mean(1)
    e = (dot(a,a)+dot(b,b)).mean(1)/2
    return np.stack([s,g,q,g+q,d,n,e,p],axis=1)


def controls(table):
    trials = table["trials.csv.gz"]
    stats = index(table["simulation.csv"],"case m field",192)
    cases = ["null","shared","domain","residual","mixed","orthogonal","unequal_noise","duplicated"]
    seq = iter(trials)
    check(len(trials)==24576,"simulation count")
    for j,case in enumerate(cases):
        s,g,q = [(0,0,0),(4,0,0),(0,4,0),(0,0,4),(4,4,4),(.5,.5,3),(4,4,4),(0,0,0)][j]
        for m in (4,16,32):
            D = s+g+q
            n = 8*(D+16+30*(j==6))/(m-1) - D*(m-2)/(m*(m-1))
            truth = np.array([s,g,q,g+q,D,n,D+n,s-(g+q)/7])
            actual = truth if j!=7 else n*np.array([1/8,1/8,6/8,7/8,1,0,1,0])
            rng = np.random.Generator(np.random.PCG64([20261216,j,m]))
            readings = []
            saved = []
            for rep in range(0,1024,32):
                x = (2.*rng.integers(0,2,(32,2,8,m,9),dtype="i1")-1.)
                z = x[...,:8]
                r = 4+12*((np.arange(8)==7)&(j==6))
                c = r[:,None]*x[...,8]
                if j in (1,4,6):
                    c -= 2*z[...,0]
                if j in (2,4,6):
                    c -= np.array([2]*4+[-2]*4)[:,None]*z[...,1]
                if j in (3,4,6):
                    c -= np.array([2,-2]*4)[:,None]*z[...,2]
                if j==5:
                    c -= 2*np.diagonal(z,axis1=2,axis2=4).swapaxes(-1,-2)
                vectors = -np.sum((z-z.mean(-2,keepdims=True))*c[...,None],axis=-2)/(m-1)
                readings.extend(components(vectors[:,0],vectors[:,0 if j==7 else 1]))
                for i in range(32):
                    row = next(seq)
                    check((case,m,i+rep)==(row["case"],int(row["m"]),int(row["rep"])),"rep")
                    saved.append([row[k] for k in FIELDS])
            compare("trials",saved,np.array(readings))
            for j0,values in enumerate(np.array(readings).T):
                row = stats[case,str(m),FIELDS[j0]]
                lo,mid,hi = np.percentile(values,[2.5,50,97.5])
                mu = actual[j0]
                se = np.std(values,ddof=1)/32
                match("MC",row,n=1024,truth=mu,independent_reference=truth[j0],
                      estimate=values.mean(),bias=values.mean()-mu,rmse=np.linalg.norm(values-mu)/32,
                      se=se,q025=lo,median=mid,q975=hi,
                      flag="CHECK" if abs(values.mean()-mu)>5*se+1e-8 else "OK")
                # Values within floating point cancellation of zero can change strict sign.
                lo = np.count_nonzero(values < -1e-10)
                hi = np.count_nonzero(values < 1e-10)
                check(lo<=int(row["negative"])<=hi,"negative count tolerance")
                check(int(row["negative"])==sum(float(x[j0])<0 for x in saved),"negative count raw")

TEN = (*range(9),10)
TARGETS = {"FULL12":tuple(range(12)), "TEN":TEN}


def design(raw,f,lab,d,metric,exclude=None):
    i = int(lab[1])+1
    keep = np.arange(32)//8 != f
    use = np.arange(12)!=exclude if exclude is not None else np.ones(12,bool)
    if metric=="I":
        F = W = K = np.eye(d)
        g = np.zeros(d)
    else:
        C = raw[use][:,:,~keep,:].reshape(-1,67)
        A = C[:,3:3+d]/np.sqrt(len(C))
        _,eig,axes = np.linalg.svd(A,full_matrices=False)
        check(eig[-1]>1e-5*eig[0],"rank")
        W = eig[:,None]*axes
        F = W.T@W
        g = np.mean(C[:,i,None]*C[:,3:3+d],axis=0)
        M = F+(.25*np.trace(F)/d if metric=="RIDGE" else 0.)*np.eye(d)
        if g@np.linalg.solve(M,g)>1e-20:
            saddle = np.block([[M,g[:,None]],[g[None,:],np.zeros((1,1))]])
            K = np.linalg.inv(saddle)[:d,:d]
        else:
            K = np.linalg.inv(M)
    pool = [[side[keep & (side[:,i]>0)][:,[0,*range(3,3+d)]] for side in q] for q in raw]
    return W,K,g,pool


def exact(pool,W):
    # For each pair, use the complete sample excluding the pair as the other estimator.
    # This gives disjoint products directly. Average edges incident to just one endpoint
    # via the sufficient statistics of the complement.
    x = np.concatenate(pool)
    n = len(x)
    c,z = x[:,0],x[:,1:]@W.T
    i,j = np.triu_indices(n,1)
    h = (c[i]-c[j])[:,None]*(z[j]-z[i])*.5
    c0 = (c.sum()-c[i]-c[j])[:,None]
    z0 = z.sum(0)-z[i]-z[j]
    cz = c[:,None]*z
    cz0 = cz.sum(0)-cz[i]-cz[j]
    k = n-2
    other = (z0*c0/k-cz0)/(k-1)
    partial = sum(c0*z[a]-cz0-k*cz[a]+c[a,None]*z0 for a in (i,j))/(4*k)
    same,one,none = [(h*y).sum(1).mean() for y in (h,partial,other)]
    def second(m):
        return none + 4*(one-none)/m + 2*(same-2*one+none)/(m*(m-1))
    return W@gradient(x), none, np.mean([second(len(s)) for s in pool])


def panels(data,table):
    k = "fold metric label d"
    st = index(table["support.csv"],k+" question",648)
    parts = index(table["components.csv"],k+" scope allocation",216)
    per = index(table["by_question.csv"],k+" scope allocation question",1080)
    mat = index(table["cross.csv.gz"],k+" scope allocation left right",10800)
    failed = 0
    configs = [(-1,"I"),*product(range(4),("EQ","RIDGE"))]
    for (f,metric),lab,d in product(configs,("V0","V1"),(16,32,64)):
        key = (str(f),metric,lab,str(d))
        W,K,_,pools = design(data,f,lab,d,metric)
        a,b,u,diag,energies = {},{},{},{},{}
        for i,pool in enumerate(pools):
            m,n = map(len,pool)
            match("support",st.pop((*key,f"X{i:02}")),nA=m,nB=n,available=int(min(m,n)>1))
            if min(m,n)>1:
                a[i],b[i] = (W@(K@gradient(rows)) for rows in pool)
                u[i],diag[i],energies[i] = exact(pool,W@K)
        for (name,ids),kind in product(TARGETS.items(),("OBS","EXACT")):
            how = key+(name,kind)
            rec = parts.pop(how)
            missing = ".".join(f"X{i:02}" for i in ids if i not in a)
            match("components",rec,n=len(ids),missing=missing)
            if missing:
                failed += 1
                match("components",rec,status="NOT_ESTIMABLE",**dict.fromkeys(FIELDS))
                continue
            check(rec["status"]=="OK","component status")
            sums = []
            def pair(i,j):
                if kind=="OBS":
                    return a[i]@b[j]
                return diag[i] if i==j else u[i]@u[j]
            for i in ids:
                same = [j for j in ids if j//6==i//6]
                e = energies[i] if kind=="EXACT" else (a[i]@a[i]+b[i]@b[i])/2
                for j in ids:
                    match("pair",mat.pop((*how,f"X{i:02}",f"X{j:02}")),cross=pair(i,j))
                v = {j:.5*(pair(i,j)+pair(j,i)) for j in ids}
                s = np.mean(list(v.values()))
                group = np.mean([v[j] for j in same])
                P = np.mean([v[j] for j in ids if j!=i])
                vals = [s,group-s,v[i]-group,v[i]-s,v[i],e-v[i],e,P]
                match("question",per.pop((*how,f"X{i:02}")),**dict(zip(FIELDS,vals)))
                sums.append(vals)
            match("components",rec,**dict(zip(FIELDS,np.mean(sums,0))))
    check(not any([per,st,parts,mat]),"extra panel rows")
    return failed


def predict(data,table,anchors):
    key = "fold metric label d"
    records = index(table["predictions.csv.gz"],key+" target fit_batch method",4608)
    summary = index(table["prediction_summary.csv"],key+" method scope",384)
    aggregate = defaultdict(list)
    statuses = Counter()
    tasks = lambda ids:".".join(f"X{i:02}" for i in ids)
    for f,metric,lab,d,x in product(range(4),("EQ","RIDGE"),("V0","V1"),(16,32,64),range(12)):
        W,K,g,pools = design(data,f,lab,d,metric,x)
        setting = (str(f),metric,lab,str(d))
        active = [i for i in range(12) if i!=x and min(map(len,pools[i]))>=2]
        domain = [i for i in active if i//6==x//6]
        for b,side in enumerate("AB"):
            target = data[x,1-b]
            cost,y,z = target[:,0],target[:,1+int(lab[1])],target[:,3:3+d]
            q = gradient(np.column_stack([cost,z])[y>0])
            pooled = lambda ids:K@np.mean([gradient(pools[i][b]) for i in ids],axis=0)
            glob = pooled(active)
            local = K@gradient(pools[x][b]) if len(pools[x][b])>=2 else None
            half = None if local is None else .5*(glob+local)
            old = anchors.pop((*setting,f"X{x:02}",side+"_ONLY"))
            for method,t in [("GLOBAL",glob),("DOMAIN",pooled(domain)),("SELF",local),("HALF",half)]:
                rec = records.pop((*setting,f"X{x:02}",side,method))
                match("source",rec,eligible=tasks(active),domain=tasks(domain),eval_batch="BA"[b])
                values = dict.fromkeys("fit inner J T U s L k Tstar C_kl C_dp".split())
                status = "NO_PREDICTOR"
                if t is not None:
                    a = W@t
                    size = np.linalg.norm(a)
                    values.update(fit=size**2)
                    if q is not None:
                        h = W@(K@q)
                        values.update(inner=a@h,J=h@h-(a-h)@(a-h))
                    status = "ZERO_DIRECTION"
                    if size>1e-10:
                        v = t*np.sqrt(.02)/size
                        p = z@v
                        k = p@p/64
                        T = q@v if q is not None else None
                        s = y@p/32
                        U = -np.cov(cost,p,ddof=0)[0,1]
                        values.update(T=T,s=s,k=k,U=U,L=max(-s,0.),C_dp=v@g,
                                      C_kl=np.linalg.norm(W@v)**2/2,
                                      Tstar=None if T is None or k<=1e-20 else T*np.sqrt(.01/k))
                        status = "NO_TARGET" if q is None else "OK"
                if method=="GLOBAL":
                    base = values.copy()
                    for key in ["T","U","s","k","Tstar","L","D"]:
                        ref = abs(values["k"]-.01) if key=="D" else values[key]
                        match("prior",old,**{key+"_"+"BA"[b]:ref})
                for key in ("J","T"):
                    values["delta_"+key] = (values[key]-base[key] if values[key] is not None
                                             and base[key] is not None else None)
                statuses[status] += 1
                match("prediction",rec,status=status,**values)
                for scope,ids in TARGETS.items():
                    if x in ids:
                        aggregate[(*setting,method,scope)].append(values)
    for key,rows in aggregate.items():
        stats = {}
        for field in "fit inner J T Tstar s L k U delta_J delta_T".split():
            available = [r[field] for r in rows if r[field] is not None]
            stats[field] = np.mean(available) if available else None
            stats["n_"+field] = len(available)
            if field in ("J","T","delta_J"):
                stats["positive_"+field] = sum(x>0 for x in available)
        match("prediction_summary",summary.pop(key),targets=len(rows)//2,planned=len(rows),
              complete=int(len(rows)==stats["n_J"]==stats["n_T"]),**stats)
    check(not any([anchors,records,summary]),"extra predictions")
    return statuses


def verify(folder):
    cfg,raw,prior = source(folder)
    files = ("trials.csv.gz","simulation.csv","components.csv","support.csv","by_question.csv",
             "cross.csv.gz","predictions.csv.gz","prediction_summary.csv")
    table = {path:read_rows(gzip.decompress((folder/path).read_bytes()) if path.endswith(".gz")
                           else (folder/path).read_bytes()) for path in files}
    count = enumeration(json.loads((folder/"enumeration.json").read_bytes()))
    controls(table)
    failed = panels(raw,table)
    status = predict(raw,table,prior)
    totals = {name:len(rows) for name,rows in table.items()}
    run = json.loads((folder/"execution_status.json").read_bytes())
    check(run["run"]==cfg["run"] and run["status"]=="EXECUTED_PENDING_REVIEW","run")
    result = run["results"]
    check(totals==result["records"] and status==Counter(result["predictions"]),"denominators")
    check(failed==result["component_missing"] and 1152==result["prior_records"],"totals")
    check(result["simulation_flags"]==sum(r["flag"]=="CHECK" for r in table["simulation.csv"]),"flags")
    check(all(run[k]==0 for k in ("gpu_jobs","model_forward","generated_tokens","backprop","training","updates")),"scope")
    return dict(status="PASS",scope="Independent CPU reimplementation on the same archived observations",
                review="PENDING",base=BASE,freeze=FREEZE,execution=EXEC,run=cfg["run"],
                input_rows=768,score_components=49152,prediction_anchors=1152,enumerated_splits=count,
                checked_rows=totals,unavailable_components=failed,prediction_status=status,
                tolerance=1e-8,scaled_max_error=dict(errors),numeric_checks=dict(counts))


if __name__=="__main__":
    report = json.dumps(verify(Path(sys.argv[1])),indent=2,allow_nan=False)
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as file:
        file.write(report+"\n")
    print(report)
    print("CPU seconds",time.process_time())
