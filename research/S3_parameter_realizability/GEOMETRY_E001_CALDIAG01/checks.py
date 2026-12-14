"""Independent array checks against unmodified G32 data. No production fit or model imports."""
import csv
import gzip
from collections import defaultdict,Counter
import numpy as np
from scipy.linalg import lstsq
from scipy.stats import spearmanr
from common import OUT, PUBLIC, Path, os, save, read, digest, require, base_data, identity, sha, FINAL

errors=defaultdict(float)


def compare(key,observed,reference,tol=1e-7):
    if observed is None or reference is None or (isinstance(observed,str) and observed==""):
        require((observed is None or observed=="") and reference is None,key+"_SUPPORT")
        return
    a,b=np.asarray(observed,dtype=float),np.asarray(reference,dtype=float)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),key+"_SHAPE")
    scaled=float(np.max(np.abs(a-b)/(1+np.abs(b))))
    errors[key]=max(errors[key],scaled)
    require(scaled<=tol,key+"_TOLERANCE")


def rebuild(rows):
    by_key={identity(r):r for r in rows}
    def values(key,side):
        return np.array([[by_key[f"X{x:02}",side,i][key] for i in range(32)] for x in range(12)],float)
    return {side: {k:values(k,side) for k in ["score","cost_tokens","V0","V1"]} for side in "AB"}


def moments(batch,label,center=False):
    z=batch["score"].copy()
    if center:
        z-=z.mean(axis=1,keepdims=True)
    r=batch[label]
    c=batch["cost_tokens"]
    p=r.mean()
    mu=(r*c).sum()/r.sum()
    f=r*(mu-c)
    f-=f.mean(axis=1,keepdims=True)
    z=z.reshape(-1,64)
    return z.T@z/len(z),np.mean(z*f.reshape(-1,1),axis=0),np.mean(z*r.reshape(-1,1),axis=0),p,mu,f


def geometry(data,archive):
    g=read(PUBLIC/"label_geometry.json")
    for side,src in data.items():
        block=g["batches"][side]
        compare("z_mean",block["mean_score"],src["score"].mean(axis=1))
        compare("delta_g",block["delta_g"],np.mean((src["V1"]-src["V0"])[:,:,None]*src["score"],axis=(0,1)))
        compare("delta_R",block["delta_R"],src["V1"]-src["V0"])
        for label in ["V0","V1"]:
            for centered,field in [(False,"raw"),(True,"centered")]:
                F,b,grad,p,mu,f=moments(src,label,centered)
                compare("F",block["F_"+field],F)
                desc=block["labels"][label][field]
                for key,val in [("b",b),("g",grad),("p",p),("mu",mu),("f_centered",f.ravel()),("V",np.mean(f*f))]:
                    compare(key,desc[key],val)
    n=0
    for entry in g["comparisons"]:
        d=entry["dimension"]
        center=entry["centered"]
        for label,table in [("V0","V0_geometry"),("V1","V1_summary")]:
            out=entry[label]
            metric="centered_score" if center else "raw_score"
            original=next(r for r in archive[table][metric]["fitted_and_out_of_sample"] if
                          (r["dimension"],r["constraint"],r["trace_multiplier"])==(d,entry["constraint"],0))
            for k in ("chi","direction","L_repr","L_constraint","V_safe"):
                source=k if k in ("chi","direction") else "A_"+k
                compare("archive_"+k,out[k],original[source])
            direction=np.array(out["direction"])
            if entry["constraint"] in ("free","mixture_equal"):
                F,b,grad,*_=moments(data["A"],label,center)
                v=np.linalg.solve(F[:d,:d],b[:d])
                if entry["constraint"]=="mixture_equal":
                    w=np.linalg.solve(F[:d,:d],grad[:d])
                    v-=w*(v@grad[:d])/(w@grad[:d])
                compare("linear_solve",direction,v)
            for l in ["V0","V1"]:
                F,b,grad,p,*_=moments(data["B"],l,center)
                observed=out["B"][l]
                compare("cross_cost",observed["cost_improvement_derivative"],b[:d]@direction/p)
                compare("cross_correctness",observed["correctness_derivative"],grad[:d]@direction)
                compare("cross_KL",observed["local_KL_quadratic"],direction@F[:d,:d]@direction/2)
                n+=1
    return n


def check_predictions(archive):
    results=read(PUBLIC/"predictive_errors.json")
    for label,view in [("V0","V0_primary"),("V1","V1_sensitivity")]:
        raw=archive[view]["details"]["secondary"]["H3_2_local"]
        for drop in [None]+[f"X{i:02}" for i in range(12)]:
            out=results[label]["overall"] if drop is None else results[label]["leave_one_out"][drop]
            obs=[q for q in raw if q["prefix_id"]!=drop and all(q[k]!=None for k in
                 ("A_chi","P_raw_A","B_raw_cost","P_KL_A","B_KL_cost"))]
            require([q["prefix_id"] for q in obs]==out["included"],"PRED_SUPPORT")
            for scale in ["raw","KL"]:
                x=np.array([q["P_"+scale+"_A"] for q in obs])
                y=np.array([q["B_"+scale+"_cost"] for q in obs])
                for key,val in dict(MAE=np.linalg.norm(x-y,1)/len(y),bias=x.mean()-y.mean(),
                                    RMSE=np.linalg.norm(x-y)/np.sqrt(len(y)),
                                    sign_matches=(np.sign(x)==np.sign(y)).sum(),
                                    chi_spearman=spearmanr([q["A_chi"] for q in obs],y).statistic,
                                    prediction_spearman=spearmanr(x,y).statistic).items():
                    compare("prediction_"+key,out[scale][key],val)


def verify_subsamples(data):
    # Independently derive the nested schedules, ignoring the recorded selection hashes.
    stream=PUBLIC/"subsample_cells.csv.gz"
    slopes=defaultdict(list)
    seen=set()
    schedules={}
    conditions={}
    roots={}
    count=0
    with gzip.open(stream,"rt",encoding="utf8") as file:
        for r in csv.DictReader(file):
            rep,G,d=int(r["rep"]),int(r["G"]),int(r["d"])
            label=r["label"]
            scope=r["scope"]
            mode=r["mode"]
            key=(rep,G,scope,d,label,mode)
            require(key not in seen and mode in ("free","mixture_equal") and
                    label in ("V0","V1") and -1<=rep<200 and d in (16,32,64)
                    and G in (8,16,24,32) and (G!=32 or rep==-1),"SUBSET_KEY")
            seen.add(key)
            if (rep,G) not in schedules:
                ids=[]
                for x in range(12):
                    choice=[]
                    for t in range(2):
                        arr=np.arange(t,32,2)
                        if rep>=0:
                            np.random.default_rng([20261214,rep,x,t]).shuffle(arr)
                        choice.extend(arr[:G//2])
                    ids.append(sorted(choice))
                ids=np.array(ids)
                schedules[rep,G]=sha(ids.astype("<i4").tobytes().hex())
                ix=np.arange(12)[:,None],ids
                A={k:v[ix] for k,v in data["A"].items()}
            require(schedules[rep,G]==r["selection_sha256"],"RECONSTRUCTED_INDEX")
            if scope=="mixture":
                continue
            i=int(scope[1:])
            require(0<=i<12,"SUBSET_PREFIX")
            reward=A[label][i]
            compare("p_subset",r["p_A"],reward.mean())
            if not reward.any():
                require(r["status"]=="UNESTIMABLE_ZERO_SUCCESS" and r["A_prediction"]=="","ZERO_A")
                continue
            if mode!="mixture_equal" or G>d:
                continue
            # In the full row rank case f is already orthogonal to rewards.
            # Independently solve Z v=f with pivoted QR and minimum Euclidean norm.
            z=A["score"][i,:,:d]
            c=A["cost_tokens"][i]
            f=reward*(c[reward==1].mean()-c)
            v,_,rank,_=lstsq(z,f,cond=1e-10,lapack_driver="gelsy")
            require(rank==G==int(r["rank"]),"LOCAL_FULL_ROW_RANK")
            compare("interpolation",z@v,f)
            energy=float(f@f/G)
            compare("interpolation_energy",r["V_safe"],energy)
            compare("interpolation_constraint",r["L_constraint"],0)
            if energy>0:
                compare("interpolation_chi",r["chi"],1.)
            else:
                require(r["chi"]=="" and r["B_KL_at_delta"]=="","ZERO_SCALE")
            scores=data["B"]["score"][i,:,:d]@v
            b=data["B"][label][i]
            cost=data["B"]["cost_tokens"][i]
            val=np.mean((cost[b==1].mean()-cost[b==1])*scores[b==1]) if b.any() else None
            compare("QR_cost",r["B_cost"],val)
            compare("QR_correctness",r["B_correctness"],b@scores/32)
            if energy>0:
                kl=.01*np.mean(scores**2)/energy
                compare("QR_quadratic",r["B_KL_at_delta"],kl)
                item=(kl,scope,rep)
                slopes[label,G,d].append(item)
                if (label,G,d) not in roots or item>roots[label,G,d]:
                    roots[label,G,d]=item
                    conditions[label,G,d]=np.linalg.cond(z)
            count+=1
    require(len(seen)==94224,"CELL_COUNT")
    cells=[]
    for k,values in sorted(slopes.items()):
        x=np.array([v[0] for v in values])
        maximum,scope,rep=roots[k]
        cells.append(dict(label=k[0],G=k[1],d=k[2],positive_energy=len(values),B_KL_median=np.median(x),
                          B_KL_p95=np.quantile(x,.95),B_KL_max=maximum,worst_scope=scope,
                          worst_rep=rep,worst_cond_Z=conditions[k],above_delta=int(sum(x>.01))))
    return dict(cells=len(seen),schedules=len(schedules),local_QR_checked=count,quadratic=cells)


def isolation():
    if "RUN" not in os.environ:
        return "RESTRICTED_NOT_ACCESSED"
    root=Path(os.environ["RUN"])
    private=OUT/"private"
    by_id={p["review_id"]:p for p in read(root/"labels/blind_packets.json")}
    issued=set()
    for role in ["reader_1","reader_2"]:
        queue=read(private/(role+".json"))
        admin=read(private/(role+"_admin.json"))
        require(len(queue)==len(admin)==len(by_id)==65 and
                {r["blind_id"] for r in queue}==set(admin) and set(admin.values())==set(by_id)
                and not issued.intersection(admin),"BLIND_BINDING")
        issued.update(admin)
        for r in queue:
            item=by_id[admin[r["blind_id"]]]
            require(set(r)=={"blind_id","question","full_assistant_answer"} and all(
                item[k]==r[k] for k in ["question","full_assistant_answer"]),"BLIND_FIELDS")
    # No leakage or late edits of the originals, including sealed human-facing and admin packets.
    for f in PUBLIC.iterdir():
        payload=f.read_bytes()
        require(not any(k.encode() in payload for k in issued.union(by_id)),"BLIND_ID_DISCLOSURE")
    for no,entry in enumerate(read(FINAL/"raw_data_index.json")["files"]):
        require(digest(root/entry["artifact"])==entry["sha256"],"ORIGINAL_CHANGED_"+str(no))
    return dict(original_objects_rehashed=no+1, verified_private_queue_rows=len(issued),
                reviewer_assignments=0, human_verdicts_used=0)


if __name__=="__main__":
    rows,archive=base_data()
    matrix=rebuild(rows)
    n=geometry(matrix,archive)
    check_predictions(archive)
    subsets=verify_subsamples(matrix)
    bootstrap=read(PUBLIC/"bootstrap_audit.json")
    for name,view in bootstrap["views"].items():
        require(sum(view["main"]["patterns"].values())==2000 and
                all(bounds["interval"][0]<0<bounds["interval"][1] for bounds in
                    view["original_intervals"]["stratified_primary_intervals"].values()), "PRESERVE_INTERVALS")
    result=dict(status="PASS",cross_checks=n,prediction_views=26,subsets=subsets,
                max_scaled_errors=errors,scaled_tolerance=1e-7,originals_and_blinding=isolation())
    save("independent_verification.json",result)
