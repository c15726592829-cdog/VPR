"""Run deterministic question-isolated diagnostics on pinned G32 Git blobs."""
from itertools import product
import csv
import gzip
import io
import json
import subprocess

import numpy as np
from .core import (Data,Geometry,METHODS,extract,fit,pairwise,readings,signals,targets,split,
                   require,sha)
from .analysis import aggregate


def git(*args):
    return subprocess.check_output(["git",*args])


def dump(dest,obj):
    with dest.open("x",encoding="utf8",newline="\n") as f:
        json.dump(obj,f,indent=2,allow_nan=False,default=lambda x:x.tolist())
        f.write("\n")


def write(dest,rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with dest.open("xb") as raw:
        stream = gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0,compresslevel=5) \
            if dest.suffix==".gz" else raw
        with io.TextIOWrapper(stream,encoding="utf8",newline="") as f:
            w = csv.DictWriter(f,fieldnames=keys,lineterminator="\n")
            w.writeheader()
            for r in rows:
                require(all(np.isfinite(x) for x in r.values() if isinstance(x,(float,np.floating))),
                        "nonfinite output")
                w.writerow(r)


def inputs(cfg):
    def read(name,digest):
        b = git("show",cfg["base"]+":"+cfg[name])
        require(sha(b)==cfg[digest],"input digest "+name)
        if name!="prior":
            require(b==git("show",cfg["input"]+":"+cfg[name]),"historical input")
        return json.loads(b)
    read("prior","prior_sha256")
    meta = read("manifest","manifest_sha256")["prefixes"]
    db = read("path","sha256")
    names = {r["prefix_id"]:r["dataset"] for r in meta}
    require(names=={f"X{i:02}":"gsm8k" if i<6 else "math" for i in range(12)},"dataset")
    for k in ("question_id_sha256","question_text_sha256","prompt_history_sha256"):
        require(len(meta)==len({r[k] for r in meta})==12,"question identity "+k)
    index = {(r["prefix_id"],r["batch"],r["rollout_index"]):r for r in db}
    require(len(index)==len(db)==768,"path keys")
    require(all(1<=r["cost_tokens"]<=1024 and names[r["prefix_id"]]==r["dataset"]
                and len(r["score"])==64 and np.isfinite(r["score"]).all()
                and r["V0_version"]=="V0" and r["V1_version"]=="CAL01-V1.0"
                and all(r[k] in (0,1) and r[k]==int(r[k+"_status"]=="correct") for k in ("V0","V1"))
                for r in db),"row integrity")
    require(sum(r["cost_tokens"] for r in db)==277653 and
            sum(r["V0"]!=r["V1"] for r in db)==135,"G32 totals")
    def vector(x,k):
        return np.asarray([[index[x,b,i][k] for i in range(32)] for b in "AB"])
    values = {}
    for x in names:
        dev = vector(x,"device_sha256")
        require(np.array_equal(*dev) and len(np.unique(dev))==2 and
                len(np.unique(vector(x,"gold_identity_sha256")))==1,"pairing")
        for f in range(4):
            group,_ = split(f)
            require(sum(dev[0,group]==dev[0,0])==4,"device balance")
        values[x] = {k:vector(x,k).astype(float) for k in ("score","cost_tokens","V0","V1")}
    return names,values


def controls():
    e = np.array([1.,0.])
    geo = Geometry(np.eye(2),np.eye(2),np.zeros(2),1.,0)
    result = []
    for case,P in {
        "strong_opposition":[(e,e)]*3+[(-4*e,-4*e)],
        "batch_flip":[(e,e),(e,-2*e)],
        "mutual_opposition":[(e,e),(-e,-e)],
        "reversed_target":[(e,e)]*3+[(-4*e,-4*e)]}.items():
        dirs,weights = extract(dict(enumerate(P)),geo)
        sign = -1 if case=="reversed_target" else 1
        values = {k:(sign*(e@v) if v is not None else None) for k,(_,v) in dirs.items()}
        result.append(dict(case=case,values=values,weights=weights,states={k:s for k,(s,_) in dirs.items()}))
    require(result[0]["values"]["SHARED"]>0>result[0]["values"]["MEAN"] and
            result[1]["values"]["REPEAT"]>0 and result[2]["values"]["SHARED"] is None and
            result[3]["values"]["SHARED"]<0,"algebraic controls")
    return result


def study(cfg,out,monitor):
    dump(out/"controls.json",controls())
    names,raw = inputs(cfg)
    require(list(METHODS)==cfg["methods"],"method grid")
    rows,weights,plans,pairs = [],[],[],[]
    for f,lab,d,metric in product(cfg["folds"],cfg["labels"],cfg["dimensions"],cfg["metrics"]):
        setting = dict(fold=f,label=lab,d=d,metric=metric)
        data = {i:Data(x["score"][:,:,:d],x["cost_tokens"],x[lab]) for i,x in raw.items()}
        other = {}
        for x,mode in product(sorted(names),cfg["modes"]):
            ids = targets(names,x,mode)
            require(len(ids)=={"LOO":11,"SAME":5,"OTHER":6}[mode] and x not in ids,"holdout")
            source = {i:data[i] for i in ids}
            model = fit(source,f,metric)
            geo = model.geo
            key = dict(**setting,mode=mode,target=x,dataset=names[x])
            plans.append(dict(**key,sources=".".join(ids),train_sha256=model.train_digest,
                              planned=len(ids),eligible=len(model.projected),F_rows=16*len(ids),
                              signal_rows=48*len(ids),eval_rows=64,condition=geo.cond,active=geo.active))
            for i,rec in model.details.items():
                weights.append(dict(**key,source=i,**rec))
            # Only after training is fixed may a held-out path enter evaluation.
            test = data[x]
            grads = signals(test,np.arange(32))
            for method,(state,v) in model.directions.items():
                row = dict(**key,method=method,state=state,**readings(test,[v,v],grads))
                if v is not None:
                    row.update(direction_sha256=sha(v.astype("<f8").tobytes()),
                               C_kl=v@geo.F@v/2,C_dp=geo.g@v)
                if mode=="OTHER":
                    fingerprint = (model.train_digest,state,row.get("direction_sha256"))
                    require(other.setdefault((names[x],method),fingerprint)==fingerprint,
                            "different model for same transfer source")
                rows.append(row)
            if mode=="LOO":
                for r in pairwise(model,x,test,grads,names):
                    pairs.append(dict(**setting,target=x,**r))
        if len(rows)%1296==0:
            monitor("shared",len(rows))
    require([len(a) for a in [plans,weights,rows,pairs]]==[1728,12672,10368,6912],"planned grid")
    totals,relations = aggregate(cfg,rows,pairs)
    outputs = {"splits.csv":plans,"source_weights.csv.gz":weights,"holdouts.csv.gz":rows,
               "question_pairs.csv.gz":pairs,"summary.csv.gz":totals,"relations.csv":relations}
    for name,table in outputs.items():
        write(out/name,table)
    return dict(records={k:len(v) for k,v in outputs.items()},
                status={s:sum(r["state"]==s for r in rows)
                        for s in ("OK","NO_SUPPORT","NO_WEIGHT","ZERO_DIRECTION")},
                valid_T=sum(r.get("T") is not None for r in rows),
                missing_gradient=sum(r["sign"]=="NOT_ESTIMABLE" for r in rows),
                max_scale_error=max(abs(r["C_kl"]-.01) for r in rows if r["state"]=="OK"),
                max_equality_error=max(abs(r["C_dp"]) for r in rows if r["state"]=="OK"))
