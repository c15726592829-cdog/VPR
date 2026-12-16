"""Audit POLICY01 without importing its execution modules. Rebuild posterior values and exact optima."""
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

for lib in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[lib] = "1"
import numpy as np

BASE = "c023e86f9ac1cf1c56b2fef0d89533a99642ba3d"
FREEZE = "aab49fc0d2b849fa36ab158673d73886fd7ba1a2"
EXEC = "4ed8f6bf90ee97dc8029b8aed23ec5d9cd2986a3"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_POLICY01/"
ARMS = ("FULL","LINEAR","NULL")
MODES = ("sample","greedy")
STEPS = (0,128,512)
SEEN = (20,60,120)
PRICES = SEEN+(40,90)
K = list(range(16))
CELLS = list(product(range(-9,10,2),PRICES,(1,2)))
H = {-1:.25,0:.5,1:.25}
FIELDS = "success first second queries empty informative left cost net shortfall below regret depth_delta".split()
errors = defaultdict(float)
checked = defaultdict(int)


def must(ok,tag):
    if not ok:
        raise ValueError(tag)


def check(section,row,**cols):
    for k,val in cols.items():
        if isinstance(val,(float,np.floating)):
            err = abs(float(row[k])-val)/(1+abs(val))
            must(err<=1e-8,(section,k,float(row[k]),val))
            errors[section] = max(errors[section],float(err))
        else:
            must(row[k]==str(val),(section,k,row[k],val))
        checked[section] += 1


def records(root,file):
    f = root/file
    with (gzip.open(f,"rt",encoding="utf8") if file.endswith(".gz") else f.open(encoding="utf8")) as inp:
        yield from csv.DictReader(inp)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sources(root):
    run = json.loads((root/"provenance.json").read_bytes())
    git = lambda *args:subprocess.check_output(["git",*args])
    must((run["execution"],run["freeze"])==(EXEC,FREEZE),"commits")
    must(git("rev-parse",EXEC+"^^",EXEC+"^").decode().split()==[BASE,FREEZE],"lineage")
    for name in ("PROTOCOL.md","design.json"):
        data = git("show",FREEZE+":"+SRC+name)
        must(digest(data)==run["sha256"][SRC+name] and git("show",EXEC+":"+SRC+name)==data,name)
    must(json.loads(data)==run["config"],"design")


def start_weights(arm,r):
    rng = np.random.default_rng([20261216,r,0])
    theta = []
    for m,n in ([(6,3)] if arm=="LINEAR" else [(6,32),(32,3)]):
        scale = np.sqrt(6./(m+n))
        theta.extend([rng.uniform(-scale,scale,size=(m,n)),np.zeros(n)])
    return theta


def initial(theta,inputs,may):
    hidden = inputs if len(theta)==2 else np.tanh(inputs@theta[0])
    probs = np.exp(hidden@theta[-2])
    probs[...,2] *= may
    return probs/probs.sum(-1,keepdims=True)


def first_step(draw,theta,arm):
    src = list(product([-10,-8,-6,-4,-2,2,4,6,8,10],SEEN,[1,2]))
    i,l,b = np.array(src).repeat(12,axis=0).T
    z = np.where(draw[:,0]>=.5,1,-1)
    clue = np.select([draw[:,1]>=.95,draw[:,1]>=.5],[-z,z],default=0)
    act = np.full(720,2)
    depth = np.zeros_like(act)
    for t in range(3):
        mask = act==2
        depth[mask] = t
        x = np.stack([i/10,(l-70)/50,2*b-3,np.full(720,t-1),clue*(t>0),z*(t==2)],1)[mask]
        allowed = b[mask]>t
        p = .7*initial(theta,x,allowed)+.3/(2+allowed[:,None])
        act[mask] = (np.cumsum(p[:,:2],axis=1)<=draw[mask,2+t,None]).sum(1)
    must(not (act==2).any(),"initial terminal")
    y = draw[:,5] < (.70 if arm=="NULL" else .70+.027*z*i*(1-2*act))
    return dict(n=720,L=int((act==0).sum()),R=int(act.sum()),wins=int(y.sum()),asks=int(depth.sum()),
                first=int((depth>=1).sum()),second=int((depth==2).sum()),cost_units=int(depth@l))


def trace(root):
    hashes,init,draw0 = [],{},{}
    for r in K:
        generator = np.random.default_rng([20261216,r,1])
        h = hashlib.sha256()
        for block in range(8):
            values = generator.random((64,720,6))
            h.update(values.astype("<f8").tobytes())
            if block==0:
                draw0[r] = values[0].copy()
        hashes.append(h.hexdigest())
    tr = records(root,"training.csv.gz")
    rc = records(root,"receipts.csv")
    probes = 0
    for arm,r in product(ARMS,K):
        init[arm,r] = theta = start_weights(arm,r)
        f = digest(b"".join(x.astype("<f8").tobytes() for x in theta))
        check("receipt",next(rc),arm=arm,rep=r,draw=hashes[r],parameters_0=f)
        for k in range(1,513):
            row = next(tr)
            if k==1:
                check("first_step",row,**first_step(draw0[r],theta,arm))
            a,d,c,y = (int(row[name]) for name in ("first","second","cost_units","wins"))
            must(0<=d<=360 and d<=a<=720 and 20*(a+d)<=c<=120*(a+d) and 0<=y<=720,"counts")
            check("training",row,arm=arm,rep=r,step=k,n=720,R=720-int(row["L"]),asks=a+d,
                  net=(1000*y-c)/720000,eps=.04+.26*(512-k)/511)
            probes += a+d
    must(next(tr,None) is None and next(rc,None) is None,"training rows")
    return init,probes


def read_policies(root,theta):
    policy = {}
    rows = records(root,"policies.csv.gz")
    for arm,r,step in product(ARMS,K,STEPS):
        inputs,may,probs = [],[],[]
        for i,l,b in CELLS:
            tree = {}
            for t in range(b+1):
                for h in ([0] if t==0 else H):
                    for v in ([-1,1] if t==2 else [0]):
                        row = next(rows)
                        check("history",row,arm=arm,rep=r,step=step,i=i,l=l,b=b,t=t,h1=h,h2=v)
                        p = tuple(float(row[k]) for k in ("L","R","ASK"))
                        must(min(p)>=0 and max(p)<=1 and abs(sum(p)-1)<1e-13,"simplex")
                        must(t<b or p[2]==0,"cap")
                        tree[t,h,v] = p
                        if step==0:
                            inputs.append([i/10,(l-70)/50,b*2-3,t-1,h,v])
                            may.append(t<b)
                            probs.append(p)
            policy[arm,r,step,i,l,b] = tree
        if not step:
            err = np.max(abs(np.asarray(probs)-initial(theta[arm,r],np.array(inputs),np.array(may))))
            must(err<1e-12,"initial probabilities")
            errors["initial"] = max(errors["initial"],float(err))
    must(next(rows,None) is None,"policy count")
    return policy


def optima(root):
    # Use probabilities in units of 1/10000. Enumerate three independent
    # post-observation choices. After two probes the sign is known exactly.
    ref = {}
    for (i,l,b),row in zip(CELLS,records(root,"oracle.csv"),strict=True):
        vals = {0:7000}
        options = []
        for act in product(range(2 if b==1 else 3),repeat=3):
            value = 0
            for u,a in zip(H,act):
                after = 7000+270*abs(i)-10*l if a==2 else 7000+216*i*u*(1-2*a)
                value += int(4*H[u])*after
            options.append(value//4-10*l)
            if (2 in act)==(min(act)==2):
                depth = 2 if 2 in act else 1
                vals[depth] = max(value//4-10*l,vals.get(depth,0))
        optimal = max(7000,max(options))
        fixed = max(vals.values())
        check("oracle",row,i=i,l=l,b=b,blind=.7,depth=fixed/10000,chosen=max(vals,key=vals.get),
              opt=optimal/10000,ask_value=(max(options)-7000)/10000,adaptive_room=(optimal-fixed)/10000)
        ref[i,l,b] = (fixed/10000,optimal/10000)
    return ref

def expected(tree,i,l,b,mode,flip,ref):
    def action(t=0,u=0,v=0):
        p = tree[t,-u if flip else u,-v if flip else v]
        if mode=="sample":
            return p
        return tuple(float(j==p.index(max(p))) for j in range(3))
    left,_,a = action()
    gain,second = 0.,0.
    for u,mass in H.items():
        ll,rr,n = action(1,u)
        expected_sign = .8*u
        response = (ll-rr)*expected_sign
        lpost = ll
        if b==2:
            for v in (-1,1):
                conditional = (1+v*expected_sign)*.5
                ll2,rr2,_ = action(2,u,v)
                response += n*conditional*(ll2-rr2)*v
                lpost += n*conditional*ll2
        gain += mass*response*a
        left += mass*a*lpost
        second += mass*n*a
    win = .7+.027*i*gain
    cost = (a+second)*l/1000
    net = win-cost
    return [win,a,second,a+second,action(1)[2],.5*(action(1,-1)[2]+action(1,1)[2]),left,cost,net,
            max(0.,.7-win),int(win<.7-1e-12),ref[1]-net,net-ref[0]]


def scores(root,policy,refs):
    it = records(root,"evaluations.csv.gz")
    group = defaultdict(list)
    for base,r,k in product(ARMS,K,STEPS):
        for arm in (["FULL","FLIP","MASK60"] if base=="FULL" else [base]):
            for mode,(i,l,b) in product(MODES,CELLS):
                p = policy[base,r,k,i,60 if arm=="MASK60" else l,b]
                vals = expected(p,i,l,b,mode,arm=="FLIP",refs[i,l,b])
                check("evaluation",next(it),arm=arm,rep=r,step=k,mode=mode,i=i,l=l,b=b,**dict(zip(FIELDS,vals)))
                domain = "seen" if l in SEEN else "unseen"
                for subset in [domain,domain+"_B"+str(b),str(l)+"_B"+str(b)]:
                    group[arm,k,mode,subset,r].append(vals)
    must(next(it,None) is None and len(group)==7680,"evaluation denominator")
    per = records(root,"seed_summary.csv.gz")
    lookup = {}
    total = 0
    for row in records(root,"summary.csv"):
        total += 1
        key = (row["arm"],int(row["step"]),row["mode"],row["subset"])
        scores = [np.array(group.pop((*key,r))) for r in K]
        avg = np.stack([s.mean(0) for s in scores])
        lookup[key] = dict(zip(FIELDS,avg.T))
        if key[3] in ("seen","seen_B2","unseen","unseen_B2"):
            for r in K:
                check("per_seed",next(per),arm=key[0],step=key[1],mode=key[2],subset=key[3],rep=r,
                      n=len(scores[r]),**dict(zip(FIELDS,avg[r])))
        check("summary",row,n=sum(len(s) for s in scores),**dict(zip(FIELDS,np.vstack(scores).mean(0))))
    must(not group and total==480 and next(per,None) is None,"missing groups")
    return lookup


def comparisons(root,view):
    rng = np.random.Generator(np.random.PCG64(20261218))
    multiplicity = np.array([np.bincount(ids,minlength=16) for ids in rng.integers(16,size=(8000,16))])
    combos = product(STEPS,MODES,["seen","unseen"],["NULL","LINEAR","DEPTH","MASK60","BLIND","FLIP","OPT"])
    signs = {}
    for rec,(step,mode,d,other) in zip(records(root,"contrasts.csv"),combos,strict=True):
        sub = d+"_B2" if other=="DEPTH" else d
        main = view["FULL",step,mode,sub]
        if other=="OPT":
            vec = -main["regret"]
        elif other=="DEPTH":
            vec = main["depth_delta"]
        else:
            vec = main["net"]-(.7 if other=="BLIND" else view[other,step,mode,sub]["net"])
        sample = np.sort(multiplicity@vec/16)
        low = .00625*sample[49]+.99375*sample[50]
        high = .99375*sample[7949]+.00625*sample[7950]
        status = "POSITIVE" if low>0 else "NEGATIVE" if high<0 else "INCONCLUSIVE"
        main_flag = int(other in ["NULL","LINEAR","DEPTH","MASK60"] and
                        (step,mode,d)==(512,"sample","seen"))
        if main_flag:
            signs[other] = status
        check("paired",rec,step=step,mode=mode,subset=sub,other=other,primary=main_flag,
              estimate=np.mean(vec),low=low,high=high,sign=status)
    return signs


def verify(root):
    sources(root)
    theta,n = trace(root)
    policy = read_policies(root,theta)
    groups = scores(root,policy,optima(root))
    result = comparisons(root,groups)
    obj = json.loads((root/"execution_status.json").read_bytes())
    files = "training.csv.gz receipts.csv oracle.csv policies.csv.gz evaluations.csv.gz seed_summary.csv.gz summary.csv contrasts.csv"
    must(obj["rows"]==dict(zip(files.split(),[24576,48,100,100800,48000,1920,480,84])),"size")
    must(obj["sampled_probes"]==n and obj["synthetic_episodes"]==17694720,"counts")
    must(obj["status"]=="EXECUTED_PENDING_REVIEW" and obj["run"]=="e002-policy01-001","run")
    return dict(status="PASS",scope="Separate probability and value audit plus initial update inputs",
                independent_optimizer_reimplementation=False,scientific_review="PENDING",
                execution=EXEC,protocol=FREEZE,rows=obj["rows"],initial_batches=48,probes=n,
                tests_checked=dict(checked),max_scaled_error=dict(errors),tolerance=1e-8,contrasts=result)


if __name__=="__main__":
    report = json.dumps(verify(Path(sys.argv[1])),indent=2,allow_nan=False)
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as f:
        f.write(report+"\n")
    print(report)
    print("CPU seconds",time.process_time())
