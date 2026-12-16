"""Independent CPU audit. No study imports. Use only frozen inputs and terminal counts."""
from collections import defaultdict
import csv
import gzip
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

EXEC = "f07c475c9be9d26eedbcf76dd1315ca0f81f3dd6"
BASE = "c9ffa42551a0032e8aaba392101bdaaea002b411"
FREEZE = "6d5ae0b434d5893334126731ca4b0a962f7aefb2"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/"
ACTIONS = "DLRVH"
COST = dict(zip(ACTIONS,[1,2,2,3,5]))
SEEDS = range(64)
SOURCE = [*range(-10,0,2),*range(2,11,2)]
TARGET = list(range(-9,10,2))
MS = (4,32,256)
ARMS = "LEFT SAFE STATE STATIC ADD FULL KERNEL PAD FIXED".split()
MODELS = "STATE STATIC ADD FULL KERNEL".split()
checked = defaultdict(int)
maximum = defaultdict(float)


def require(x,message):
    if not x:
        raise ValueError(message)


def check(section,row,**expected):
    for k,t in expected.items():
        if isinstance(t,(float,np.floating)):
            err = abs(float(row[k])-t)/(1+abs(t))
            require(err<=1e-8,(section,k,err))
            maximum[section] = max(maximum[section],float(err))
        else:
            require(row[k]==("" if t is None else str(t)),(section,k,t,row[k]))
        checked[section] += 1


def rows(folder,name):
    path = folder/name
    with (gzip.open(path,"rt",encoding="utf8") if name.endswith(".gz") else path.open(encoding="utf8")) as file:
        yield from csv.DictReader(file)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def provenance(folder):
    def git(*args):
        return subprocess.check_output(["git",*args])
    doc = json.loads((folder/"provenance.json").read_bytes())
    require((BASE,FREEZE)==tuple(git("rev-parse",EXEC+"^^",EXEC+"^").decode().split()),"ancestry")
    require((doc["protocol"],doc["execution"])==(FREEZE,EXEC),"source identity")
    for fname in ("PROTOCOL.md","RESEARCH_DIRECTION.md","design.json"):
        content = git("show",FREEZE+":"+SRC+fname)
        require(doc["sha256"][fname]==sha(content) and git("show",EXEC+":"+SRC+fname)==content,fname)
    require(json.loads(content)==doc["config"],"config")


def rate(i,s):
    return dict(D=670+3*i+90*s,L=790+16*i*s,R=790-16*i*s,V=965,H=990)


def predictions(folder):
    """Use orthogonality on the balanced factorial grid and two separate kernel blocks."""
    draw_hashes = json.loads((folder/"draw_hashes.json").read_bytes())
    require(len(set(draw_hashes))==len(draw_hashes)==64,"seed hash")
    train = list(product(SOURCE,(-1,1)))
    test = list(product(TARGET,(-1,1)))
    ref = np.array([list(rate(*q).values()) for q in train])
    truth = np.array([list(rate(*q).values()) for q in test])/1000
    def basis(points):
        return np.array([[1,i,s,i*s] for i,s in points],float)
    X,Z = basis(train),basis(test)
    terms = {"STATE":[0,2],"STATIC":[0,1],"ADD":[0,1,2],"FULL":[0,1,2,3]}
    kernel = lambda a:np.exp(-np.subtract.outer(a,SOURCE)**2/32.)
    smooth = kernel(TARGET)@np.linalg.inv(kernel(SOURCE)+np.eye(10)*.05)
    obs = iter(rows(folder,"source_counts.csv.gz"))
    storage = {}
    for r in SEEDS:
        gen = np.random.default_rng([20261216,r])
        draws = gen.integers(1000,size=25600,dtype=np.int32)
        require(sha(draws.astype("<i4").tobytes())==draw_hashes[r],"draw bytes")
        cumulative = np.cumsum(draws.reshape(20,5,256)<ref[:,:,None],axis=2)
        for m in MS:
            y = cumulative[:,:,m-1]
            for (i,s),t in zip(train,y,strict=True):
                check("source",next(obs),rep=r,m=m,i=i,s=s,**dict(zip(ACTIONS,t)))
            coeff = (X.T@y)/(np.diag(X.T@X)[:,None]*m)
            fit = {key:Z[:,a]@coeff[a] for key,a in terms.items()}
            avg = y.mean(0)/m
            values = np.empty_like(truth)
            for ix in [0,1]:
                values[ix::2] = smooth@(y[ix::2]/m-avg)+avg
            fit["KERNEL"] = values
            for key,v in fit.items():
                storage[m,r,key] = np.round(np.round(v.clip(0,1)*10**12)*.0001).astype(int)
    require(next(obs,None) is None,"source size")
    pred = iter(rows(folder,"forecasts.csv.gz"))
    cal = iter(rows(folder,"prediction_error.csv"))
    for m in MS:
        for r in SEEDS:
            for j,(i,s) in enumerate(test):
                for a,label in enumerate(ACTIONS):
                    check("predictions",next(pred),m=m,rep=r,i=i,s=s,action=label,
                          **{k:storage[m,r,k][j,a] for k in MODELS})
        for k in MODELS:
            err = np.stack([storage[m,r,k] for r in SEEDS])*1e-8-truth
            check("error",next(cal),method=k,m=m,n=6400,mae=np.mean(abs(err)),
                  rmse=np.linalg.norm(err.ravel())/80,bias=np.mean(err))
    require(next(pred,None) is None and next(cal,None) is None,"forecast size")
    return {(m,r,k,i,s):dict(zip(ACTIONS,map(int,arr[j])))
            for (m,r,k),arr in storage.items() for j,(i,s) in enumerate(test)}


def grid():
    for c,i in product(["C1","C2","C3","C4"],TARGET):
        floors = {"C1":[795],"C2":[800],"C3":[740,850,950],"C4":[800]}[c]
        states = {"C1":[1 if i>0 else -1],"C2":[1],"C3":[1],"C4":[-1,1]}[c]
        for rho,b in product(floors,[0,1] if c=="C3" else [0]):
            yield c,i,rho,b,states


def menu(folder):
    it = iter(rows(folder,"oracle.csv"))
    all_options = {}
    for c,i,h,b,states in grid():
        opts = []
        for acts in product(ACTIONS,repeat=len(states)):
            if not b and "V" in acts:
                continue
            val = sum(rate(i,s)[a] for s,a in zip(states,acts))
            opts.append(("".join(acts),sum(COST[a] for a in acts),val))
        k = len(states)
        eligible = [t for t in opts if t[2]>=h*k]
        opt,price,p = min(eligible,key=lambda u:(u[1],-u[2]))
        blind = min(t[1] for t in eligible if len(set(t[0]))==1)
        ties = ".".join(t[0] for t in eligible if t[1]==price)
        # C4: L or R has 790 at cost 2. H has 990 at 5. At cost 1, D is
        # at most 697, below the extended lower hull segment at p=723 1/3.
        check("oracle",next(it),case=c,i=i,rho=h,cap=b,states=",".join(map(str,states)),
              allowed=len(opts),oracle=opt,ties=ties,min_cost=price/k,p1000=p/k,
              blind_cost=blind/k,blind_mix_cost="43/20" if k==2 else None)
        all_options[c,i,h,b] = (opts,price,opt)
    require(next(it,None) is None and len(all_options)==90,"oracle grid")
    return all_options


def choose(pred,options,arm,m,r,i,h,b,states):
    k = len(states)
    if arm in ("LEFT","SAFE"):
        return ("L" if arm=="LEFT" else "H")*k,0,None
    key = arm if arm in MODELS else "FULL"
    probs = [pred[m,r,key,i,-s if arm=="FLIP" else s] for s in states]
    cand = []
    threshold = (800 if arm=="FIXED" else h+20*(arm=="PAD"))*100000*k
    for path,cost,_ in options:
        if arm=="STATIC" and len(set(path))!=1:
            continue
        if arm=="FIXED" and "V" in path:
            continue
        forecast = sum(v[a] for v,a in zip(probs,path))
        if forecast>=threshold:
            cand.append((path,cost,forecast))
    if not cand:
        return "H"*k,1,sum(v["H"] for v in probs)
    plan,_,value = min(cand,key=lambda q:(q[1],-q[2]))
    return plan,0,value

FIELDS = "success shortfall feasible hit cost gap fallback".split()


def recalc(folder,pred,menus):
    obs = iter(rows(folder,"decisions.csv.gz"))
    groups = defaultdict(list)
    changes,cell = {},defaultdict(list)
    for m in MS:
        for c,i,h,b,states in grid():
            options,minimum,_ = menus[c,i,h,b]
            ref = {seq:(price,p) for seq,price,p in options}
            k = len(states)
            for arm in ARMS+(["FLIP"] if c=="C4" else []):
                for r in SEEDS:
                    seq,fall,value = choose(pred,options,arm,m,r,i,h,b,states)
                    price,rate_sum = ref[seq]
                    ok = int(rate_sum>=k*h)
                    exact = int(ok and price==minimum)
                    switch = int(seq[0]!=seq[-1]) if k==2 else None
                    values = [rate_sum/(k*1000),max(0,h*k-rate_sum)/(k*1000),ok,exact,price/k,
                              (price-minimum)/k,fall]
                    check("decisions",next(obs),m=m,case=c,i=i,rho=h,cap=b,method=arm,rep=r,route=seq,
                          forecast_sum=value,switch=switch,**dict(zip(FIELDS,values)))
                    groups[m,c,arm,r].append(values if k==1 else values+[switch])
                    if c=="C3":
                        changes[m,arm,i,r,h,b] = (seq,exact)
                        cell[m,arm,h,b].append(values)
    require(next(obs,None) is None and len(groups)==7104,"decision count")
    return groups,changes,cell


def summaries(folder,groups):
    seed = iter(rows(folder,"seed_summary.csv.gz"))
    table = iter(rows(folder,"summary.csv"))
    scores = {}
    for m,c in product(MS,["C1","C2","C3","C4"]):
        for arm in ARMS+(["FLIP"] if c=="C4" else []):
            pooled = []
            series = []
            for r in SEEDS:
                part = groups[m,c,arm,r]
                data = np.mean(part,axis=0)
                fields = dict(zip(FIELDS+["switch"],data))
                fields.setdefault("switch",None)
                check("seeds",next(seed),m=m,case=c,method=arm,rep=r,planned=len(part),**fields)
                series.append(data[3])
                pooled.extend(part)
            scores[m,c,arm] = np.array(series)
            fields = dict(zip(FIELDS+["switch"],np.mean(pooled,axis=0)))
            fields.setdefault("switch",None)
            valid = [x[5] for x in pooled if x[2]]
            check("summary",next(table),m=m,case=c,method=arm,n=len(pooled),feasible_n=len(valid),
                  feasible_excess=sum(valid)/len(valid) if valid else None,**fields)
    require(next(table,None) is None and next(seed,None) is None,"summaries")
    return scores


def compare(folder,scores):
    ids = np.random.Generator(np.random.PCG64(20261217)).integers(64,size=(2000,64),dtype=np.int64)
    weights = np.array([np.bincount(idx,minlength=64) for idx in ids])/64
    refs = dict(C1="LEVEL_0.90",C2="STATE",C3="FIXED",C4="STATIC")
    rows_in = iter(rows(folder,"comparisons.csv"))
    for m,c in product(MS,refs):
        for arm in [refs[c],"ADD","KERNEL","PAD"]+(["FLIP"] if c=="C4" else []):
            effect = scores[m,c,"FULL"]-(.9 if arm.startswith("LEVEL") else scores[m,c,arm])
            samples = np.sort(weights@effect)
            lo = samples[49]*.025+samples[50]*.975
            hi = samples[1949]*.975+samples[1950]*.025
            result = "POSITIVE" if lo>0 else "NEGATIVE" if hi<0 else "INCONCLUSIVE"
            check("bootstrap",next(rows_in),m=m,case=c,comparison="FULL-"+arm,
                  primary=int(m==256 and arm==refs[c]),estimate=np.mean(effect),low=lo,high=hi,sign=result)
    require(next(rows_in,None) is None,"bootstrap size")


def budgets(folder,menus,changes,cell):
    for row in rows(folder,"budget_grid.csv"):
        key = int(row["m"]),row["method"],int(row["rho"]),int(row["cap"])
        vals = cell.pop(key)
        check("budgets",row,n=len(vals),**dict(zip(FIELDS,np.mean(vals,axis=0))))
    require(not cell,"budgets")
    expected = {(m,a,h,b,u,v) for m,a,h,b,u,v in product(MS,ARMS,[740,850,950],[0,1],[740,850,950],[0,1])
                if (h==u and v==b+1) or (b==v and (h,u) in [(740,850),(850,950)])}
    for row in rows(folder,"budget_switches.csv"):
        m,arm = int(row["m"]),row["method"]
        h,b,u,v = (int(row[k]) for k in ("rho0","cap0","rho1","cap1"))
        expected.remove((m,arm,h,b,u,v))
        vals = []
        for q,r in product(TARGET,SEEDS):
            left,one = changes[m,arm,q,r,h,b]
            right,two = changes[m,arm,q,r,u,v]
            optimal = menus["C3",q,h,b][2]!=menus["C3",q,u,v][2]
            vals.append([optimal,left!=right,optimal and left!=right,one and two])
        check("edges",row,n=len(vals),**dict(zip(["oracle_switch","switch","both_switch","both_hit"],
                                                 np.array(vals,dtype=int).sum(0))))
    require(not expected,"edges")


def audit(folder):
    provenance(folder)
    pred = predictions(folder)
    menus = menu(folder)
    groups,changes,cell = recalc(folder,pred,menus)
    compare(folder,summaries(folder,groups))
    budgets(folder,menus,changes,cell)
    state = json.loads((folder/"execution_status.json").read_bytes())
    planned = [3840,90,19200,15,157440,7104,111,51,162,189]
    tables = "source_counts.csv.gz oracle.csv forecasts.csv.gz prediction_error.csv decisions.csv.gz seed_summary.csv.gz summary.csv comparisons.csv budget_grid.csv budget_switches.csv"
    require(state["rows"]==dict(zip(tables.split(),planned)) and state["synthetic_outcomes"]==1638400,"rows")
    require(state["run"]=="e002-conditional01-001" and state["status"]=="EXECUTED_PENDING_REVIEW","status")
    require(all(state[k]==0 for k in ("gpu_jobs","llm_forward","llm_backprop","new_llm_tokens","llm_updates")),"scope")
    return dict(status="PASS",scientific_review="PENDING",scope="synthetic-only CPU reimplementation",
                protocol=FREEZE,execution=EXEC,repetitions=64,source_outcomes=1638400,rows=state["rows"],
                fields_checked=dict(checked),total_fields=sum(checked.values()),tolerance=1e-8,
                max_scaled_difference=dict(maximum))


if __name__=="__main__":
    result = json.dumps(audit(Path(sys.argv[1])),indent=2,allow_nan=False)
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as f:
        f.write(result+"\n")
    print(result)
    print("CPU seconds",time.process_time())
