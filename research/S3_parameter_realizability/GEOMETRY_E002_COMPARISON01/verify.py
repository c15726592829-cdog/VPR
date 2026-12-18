"""Independent numerical audit from archived synthetic parameters and known streams.
No trainer or production-analysis imports. Exogenous variables enumerated before actions.
"""
from itertools import product
from pathlib import Path
import csv
import gzip
import hashlib
import json
import subprocess
import sys
import time
import numpy as np

SHA = "0e6bfcc3f4176631b3af5a41fa60636ab46444d9"
FREEZE = "00ead37e92bc6b9d7dcba88bd5b584c5b0c0af15"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/"
MODES = "ABCDEFGHI"
PAIRS = ("CA","GF","CH","GI")


def must(ok, label):
    if not ok:
        raise ValueError(label)


class Audit:
    def __init__(self):
        self.checks = 0
        self.largest = 0.

    def close(self, left, right, label):
        x, y = np.asarray(left, float), np.asarray(right, float)
        must(x.shape == y.shape, (label,x.shape,y.shape))
        err = np.max(np.abs(x-y)/(1+np.abs(y)))
        must(err <= 1.e-8, (label,err))
        self.largest = max(self.largest, float(err))
        self.checks += x.size


def digest(t):
    return hashlib.sha256(b"".join(y.astype("<f8").tobytes() for y in t)).hexdigest()


def read(folder, name):
    with (gzip.open if name.endswith(".gz") else open)(folder/name, "rt", encoding="utf8") as f:
        return list(csv.DictReader(f))


def design(grid):
    histories = [(0,0,0)] + [(1,h,0) for h in [-1,0,1]] + list(product([2],[-1,0,1],[-1,1]))
    return np.array([[i*.1, (l-70)/50, b*2-3, t-1,h,z]
                     for i,l,b in grid for t,h,z in histories])


def predict(t, grid):
    x = design(grid)
    a,b,c,d = t
    v = np.tanh(x @ a+b[:,None,:])
    logits = (v @ c+d[:,None,:]).reshape(len(a),len(grid),10,3)
    logits[:,:,4:,2] = -np.inf
    logits[:,grid[:,2]==1,1:,2] = -np.inf
    prob = np.exp(logits-np.logaddexp.reduce(logits, axis=-1, keepdims=True))
    return prob, v, x


def worlds(grid, rep, k, counts, expected):
    rng = np.random.Generator(np.random.PCG64([20261218,4000+rep,k]))
    raw = rng.uniform(size=(60*1024,3))
    must(digest([raw]) == expected, "draw seed")
    z = 2*(raw[:,0] >= .5)-1
    h = z*((raw[:,1] >= .5).astype(int)-2*(raw[:,1] >= .95))
    left = raw[:,2] < (.7+.027*grid[:,0].repeat(1024)*z)
    right = raw[:,2] < (.7-.027*grid[:,0].repeat(1024)*z)
    second = (z==1) & (grid[:,2].repeat(1024)>1)
    observed = np.zeros_like(counts)
    np.add.at(observed,(np.arange(60).repeat(1024), h+1, second.astype(int),
                        left.astype(int)+right.astype(int)*2),1)
    must(np.array_equal(observed,counts), "counts")
    return observed


def empirical_worlds(hist):
    for h,v,y in product(range(3),range(2),range(4)):
        yield h,v,hist[:,h,v,y]/1024.,np.array([y%2, y//2])


def true_worlds(grid, weak):
    for h, v in product(range(3),range(2)):
        z = 2*v-1
        chance = .5 if h==1 else ((.3 if weak else .45) if h-1==z else (.2 if weak else .05))
        yield h,v,np.full(len(grid),chance/2),.7+.027*z*grid[:,0:1]*np.array([1,-1])


def paths(p, h, v):
    start, one = p[:,:,0], p[:,:,1+h]
    one_reach = start[...,2:3]
    two_reach = one_reach*one[...,2:3]
    return (start[...,:2], one_reach*one[...,:2], two_reach*p[:,:,4+2*h+v,:2])


def enumerate_values(p,grid,worlds,gate=False):
    total = np.zeros((*p.shape[:2], 6))
    second_moments = np.zeros((4,len(grid)))
    for h,v,prob,win in worlds:
        tree = paths(p,h,v)
        success = np.stack([(w*win).sum(-1) for w in tree],-1)
        terminal = np.stack([w.sum(-1) for w in tree],-1)
        must(np.max(np.abs(terminal.sum(-1)-1)) < 1e-11, "mass")
        paid = terminal[...,1]+2*terminal[...,2]
        price = grid[:,1]/1000
        successes = success.sum(-1)
        terms = np.stack((successes,paid*price,paid,(success[...,1]+2*success[...,2])*price,
                          1-terminal[...,0],terminal[...,2]),axis=-1)
        total += prob[None,:,None]*terms
        if gate:
            for n, pair in enumerate(PAIRS):
                u,w = map(MODES.index,pair)
                second_moments[n] += prob*(successes[u]-successes[w])**2
    return total,second_moments


def gate_check(check, t, grid, hist, entries):
    values,moments = enumerate_values(predict(t,grid)[0],grid,empirical_worlds(hist),True)
    for n,pair in enumerate(PAIRS):
        u,v = map(MODES.index,pair)
        x = values[u]-values[v]
        d,c = x[:,:2].mean(0)
        se = (max(0.,(moments[n]-x[:,0]**2).sum())/1023)**.5/60
        row = entries[pair]
        check.close([d,c,se],[row["ds"],row["dc"],row["se"]],"calibration")
        must(int(row["accept"]) == int(c < 0 and d >= 1.645*se), "calibration verdict")


def first_update(check, initial, first, hist, grid, logged):
    """Reference derivative from terminal path probabilities and explicit logit scores."""
    policy, hidden, features = predict(initial,grid)
    p = policy[0]
    n = len(grid)
    end = np.zeros((n,10,2))
    m = np.zeros((n,10))
    for h,v,prob,win in empirical_worlds(hist):
        for j in (0,1+h,4+2*h+v):
            prob_node = prob*(grid[:,2]==2) if j>3 else prob
            m[:,j] += prob_node
            end[:,j] += prob_node[:,None]*win
    lam = grid[:,1]/1000
    freq = np.ones_like(m)
    freq[:,1:4] = p[:,0,2,None]
    for h in range(3):
        freq[:,4+2*h:6+2*h] = (p[:,0,2]*p[:,1+h,2])[:,None]
    mass = p[:,:,:2]*freq[:,:,None]
    s = mass*end
    wins = s.sum((1,2))
    cost = lam[:,None,None]*np.array([0,1,1,1,2,2,2,2,2,2])[None,:,None]
    ideal = s*np.exp(-10*cost)
    ideal *= (wins/ideal.sum((1,2)))[:,None,None]
    linear = s*((s*cost).sum((1,2))[:,None,None]/wins[:,None,None]-cost)
    check.close(ideal.sum((1,2)),wins,"ideal win mass")
    must(((ideal-s)*cost).sum((1,2)).max() <= 1e-12,"ideal cost")
    original = (mass*m[...,None]*cost).sum((1,2))
    check.close(((ideal-s)*cost).sum((1,2)).mean(),logged["C"]["ideal_dc"],"ideal delta")

    def trajectory_weights(events):
        a = np.zeros_like(p)
        for j in range(10):
            a[:,j,:2] += events[:,j]
            if j:
                a[:,0,2] += events[:,j].sum(-1)
            if j>3:
                a[:,1+(j-4)//2,2] += events[:,j].sum(-1)
        return a

    # A/B sum full rewards and paid depth into every ancestral action.
    repeated = mass*m[...,None]*cost
    a, b = (trajectory_weights(s-k*repeated) for k in [1,2])
    bonus, simpler = trajectory_weights((ideal-s)/10), trajectory_weights(linear)
    plans = []
    for arm in "DEF":
        w = np.zeros_like(p)
        w[:,:,:2] = p[:,:,:2]*end
        for h in range(3):
            j = 1+h
            value = -lam*m[:,j]
            for leaf in (2*j+2,2*j+3):
                value += end[:,leaf].max(1) if arm=="D" else w[:,leaf].sum(1)
            w[:,j,2] = p[:,j,2]*value
            if arm=="E":
                continuation = w[:,j,:2].sum(1)/p[:,j,:2].sum(1)
            elif arm=="D":
                continuation = np.maximum(end[:,j].max(1),np.where(grid[:,2]==2,value,-np.inf))
            else:
                continuation = w[:,j].sum(1)
            w[:,0,2] += p[:,0,2]*continuation
        w[:,0,2] -= p[:,0,2]*lam
        plans.append(w)
    d,e,f = plans
    prob = p.reshape(-1,3)
    h = hidden[0]
    for j,w in enumerate((a,b,a+bonus,d,e,f,f+bonus,a+simpler,f+simpler)):
        # Sum individual action score vectors via the categorical score matrix.
        q = np.identity(3)[None]-prob[:,None,:]
        g = np.einsum("na,nab->nb",w.reshape(-1,3),q)/n
        mid = (1-h*h)*(g @ initial[2][0].T)
        deriv = (features.T@mid, mid.sum(0), h.T@g, g.sum(0))
        check.close(sum((v*v).sum() for v in deriv)**.5,logged[MODES[j]]["grad"],"gradient")
        for orig,after,grad in zip(initial,first,deriv,strict=True):
            check.close(orig[0]+.012*grad/(abs(grad)+1e-8),after[j],"first Adam")
    after = enumerate_values(predict(first,grid)[0],grid,empirical_worlds(hist))[0]
    check.close(after.mean(1)[:,:2],[[logged[k]["success"],logged[k]["cost"]] for k in MODES],"first values")
    return dict(start_success=wins.mean(),start_fee=original.mean(),
                ideal_dc=((ideal-s)*cost).sum((1,2)).mean(),
                **{pair+"_"+key:(after[MODES.index(pair[0]),:,idx]-after[MODES.index(pair[1]),:,idx]).mean()
                   for pair in PAIRS for idx,key in enumerate(("ds","dc"))})


def audit_tables(check,grid,z,rep_data,risk,entries,summary,gates,boot,split):
    for j,arm in enumerate(MODES):
        check.close(z[:,j].mean((0,1)),[summary[arm][k] for k in
                   ("success","fee","queries","won_fee","first","second")],"summary")
    for pair,row in entries.items():
        j,k = map(MODES.index,pair)
        a,b = z[:,j],z[:,k]
        diff = a-b
        ds,dc = diff[:,:,:2].mean(1).T
        item = np.column_stack([diff[:,grid[:,0]==i,0].mean(1) for i in sorted(set(grid[:,0]))])
        check.close(item,risk[pair],"item risk")
        check.close(ds,[v["ds"] for v in rep_data[pair]],"ds")
        check.close(dc,[v["dc"] for v in rep_data[pair]],"dc")
        joint = (ds>=0)&(dc<0)
        must(int(row["joint_n"])==int(joint.sum()) and int(row["harms"])==int((item<0).sum())
             and int(row["pooled_harms"])==int((item.mean(0)<0).sum()), "risk counts")
        inside = ((a[...,3]/a[...,0]-b[...,3]/b[...,0])*b[...,0]).sum(1)/b[...,0].sum(1)
        cond = lambda y: y[...,3].sum(1)/y[...,0].sum(1)
        metrics = dict(ds=ds.mean(),dc=dc.mean(),rel_saving=-dc.mean()/b[...,1].mean(),
                       harm=(item<0).mean(), loss=-np.minimum(item,0).mean(),
                       within=inside.mean(),mix=(cond(a)-cond(b)-inside).mean(),min_item=item.min())
        check.close(list(metrics.values()),[row[m] for m in metrics],"risk and cost")
        if pair not in PAIRS:
            continue
        accepted = np.array([int(gates[r][pair]["accept"]) for r in range(64)])
        must(int(row["fallback"])==64-accepted.sum(),"fallback")
        check.close([(ds*accepted).mean(),(dc*accepted).mean()],
                    [row["deployed_ds"],row["deployed_dc"]],"gated result")
        if split == "main":
            qs = np.quantile(ds[boot].mean(1), [.00625,.99375])
            qc = np.quantile(dc[boot].mean(1), [.00625,.99375])
            check.close([*qs,*qc],[row[n] for n in ("lo_s","hi_s","lo_c","hi_c")],"main CI")
            status = "NOT_MET"
            if ds.mean()>=0 and dc.mean()<0:
                status = "SUPPORTED" if qs[0]>=0 and qc[1]<0 else "INSUFFICIENT_EVIDENCE"
            must(row["status"] == status, "primary decision")


def verify(folder):
    start = time.process_time()
    root = Path(__file__).resolve().parents[3]
    def git(path):
        return subprocess.check_output(["git","-C",str(root),"show",FREEZE+":"+SRC+path])
    cfg = json.loads(git("design.json"))
    meta = json.loads((folder/"provenance.json").read_bytes())
    receipt = json.loads((folder/"receipt.json").read_bytes())
    must(meta["lineage"]==[cfg["base"],cfg["direction"],FREEZE,SHA] and receipt["execution"]==SHA, "identity")
    for name in ("PROTOCOL.md","design.json"):
        must(hashlib.sha256(git(name)).hexdigest()==meta["protocol_sha256"][SRC+name],"source")
    must(len(receipt["sha256"])==15,"coverage")
    for name,value in receipt["sha256"].items():
        must(hashlib.sha256((folder/name).read_bytes()).hexdigest()==value,name)
    def grid(items,prices):
        return np.array(list(product(items,prices,[1,2])))
    origin,cal = [grid(cfg[part],cfg["prices"]) for part in ("source","calibration")]
    check = Audit()
    locks = read(folder,"locks.csv")
    data = np.load(folder/"feedback.npz",allow_pickle=False)["counts"]
    with np.load(folder/"synthetic_actors.npz",allow_pickle=False) as archive:
        models = {k:archive[k] for k in archive}
    gates = [dict() for r in range(64)]
    for row in read(folder,"gates.csv"):
        gates[int(row["rep"])][row["pair"]] = row
    trace = read(folder,"training.csv.gz")
    must(len(trace)==73728 and len(locks)==64 and data.sum()==7864320, "training")
    warm = read(folder,"warm.csv.gz")
    must(len(warm)==8192 and sum(int(x["n"]) for x in warm)==5898240, "warm")
    must(all(float(v["mass_error"])<1e-12 and float(v["ideal_dc"])<=1e-12
             and float(v["kl"])>=-1e-12 for v in trace),"ideal histories")
    first_stats = []
    for r,lock in enumerate(locks):
        draw = np.random.default_rng([20261217,4000+r,1])
        hasher = hashlib.sha256()
        for _ in range(128):
            hasher.update(draw.random(4320).astype("<f8").tobytes())
        must(hasher.hexdigest()==lock["draw"] and int(lock["rep"])==r, "warm stream")
        init = [models["snapshot"+str(k)][r] for k in range(4)]
        one = [models["snapshot"+str(k)][r] for k in range(4,8)]
        last = [models["final"+str(k)][r] for k in range(4)]
        must([digest(t) for t in (init,one,last)] == [lock[k] for k in ("warm","first","final")], "lock")
        obs = worlds(origin,r,4,data[r,0],lock["fit"])
        held = worlds(cal,r,5,data[r,1],lock["calibration"])
        logged = {d["arm"]:d for d in trace[r*1152:r*1152+9]}
        first_stats.append(first_update(check,init,one,obs,origin,logged))
        gate_check(check,last,cal,held,gates[r])
    allpairs = read(folder,"paired.csv")
    allitems = read(folder,"item_risk.csv.gz")
    stats = read(folder,"contrasts.csv")
    summary = read(folder,"summary.csv")
    must([len(t) for t in [allpairs,allitems,stats,summary]]==[2112,84480,33,27],"coverage")
    boot = np.random.default_rng(2026121801).integers(64,size=(20000,64),dtype=np.int64)
    for split in ("main","price","weak"):
        x = grid(cfg["target"],cfg["unseen" if split=="price" else "prices"])
        with np.load(folder/(split+".npz"),allow_pickle=False) as ar:
            check.close(x,ar["cells"],"test grid")
            z = ar["outcomes"]
        for r in range(64):
            t = [models["final"+str(k)][r] for k in range(4)]
            p = predict(t,x)[0]
            reference,_ = enumerate_values(p,x,true_worlds(x,split=="weak"))
            check.close(reference,z[r],("deployment",split,r))
        # Sign classifications use the verified archive precision, including tiny changes.
        entries = {row["pair"]:row for row in stats if row["split"]==split}
        means = {row["arm"]:row for row in summary if row["split"]==split}
        pairs = {k:[] for k in entries}
        risk = {k:[] for k in entries}
        for row in allpairs:
            if row["split"]==split:
                pairs[row["pair"]].append(row)
        for row in allitems:
            if row["split"]==split:
                risk[row["pair"]].append(float(row["ds"]))
        audit_tables(check,x,z,pairs,{k:np.reshape(v,(64,40)) for k,v in risk.items()},
                     entries,means,gates,boot,split)
    verdict = {d["pair"]:d["status"] for d in stats if d["pair"] in PAIRS and d["split"]=="main"}
    must(verdict==receipt["verdict"]["contrasts"], "receipt")
    return dict(status="PASS",execution=SHA,first_step_mean={k:float(np.mean([v[k] for v in first_stats]))
                for k in first_stats[0]},paired_worlds=int(data.sum()),first_steps=576,final_rows=368640,
                gates=256,checked_values=check.checks,largest_scaled_error=check.largest,tests=verdict,
                cpu=time.process_time()-start,
                scope="Rebuild feedback, first derivatives and first Adam updates, all final test laws, calibration, paired risks and four main intervals. No separate training optimizer for later steps.")


if __name__=="__main__":
    result = verify(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(result))
