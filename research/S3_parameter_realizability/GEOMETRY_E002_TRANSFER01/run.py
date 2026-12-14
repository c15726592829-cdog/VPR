"""Compute the frozen exploratory E002 transfer diagnostics from pinned Git objects."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from collections import Counter

START = time.perf_counter()
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NVIDIA_VISIBLE_DEVICES"] = "void"
import numpy as np

from .transfer import DIMS, LAB, MODES, require, check, swap_mask, swap, load_grid, response
from .transfer import fit, whitening, permutation

FREEZE = "fc27802751bfd3bc1298c2b4a4662c8a63891c76"
SOURCE = "research/S3_parameter_realizability/GEOMETRY_E002_TRANSFER01"
OLD = "validation/RQ03_S3_GEOMETRY_E002"
COLUMNS = ("A_W","B_W","gap","B_bound","norm_gap","angle_loss","raw_cos","free_cos","cosine",
           "diagonal","off_diagonal","B_dp","B_L","B_kl")


def git(*args):
    return subprocess.check_output(["git",*args])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(ref,path):
    return git("show",ref+":"+path)


def save(path, value):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False, default=lambda v:v.tolist())
        f.write("\n")


def table(path, rows):
    with path.open("x",encoding="utf8",newline="") as f:
        names = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(f, fieldnames=names, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    full = {}
    for lab in LAB:
        for mode in MODES:
            part = [r for r in rows if r["label"]==lab and r["method"]==mode]
            for d in (*DIMS,"mean"):
                subset = [r for r in part if r["d"]==d or d=="mean"]
                groups = {}
                for r in subset:
                    groups.setdefault(r["rep"], []).append(r)
                require(list(groups)==list(range(-1,512)), "rep coverage")
                require(all(len(x)==(3 if d=="mean" else 1) for x in groups.values()), "dimension coverage")
                metrics = {}
                for col in COLUMNS:
                    def avg(g):
                        v = [item.get(col) for item in g]
                        return None if None in v else np.mean(v)
                    observed = avg(groups[-1])
                    seq = [avg(groups[i]) for i in range(512)]
                    a = np.asarray([x for x in seq if x is not None])
                    require(np.isfinite(a).all(), "resplit nonfinite")
                    metrics[col] = dict(original=observed, valid=len(a), missing=512-len(a),
                        mean=a.mean() if len(a) else None,
                        q=np.quantile(a,[.025,.5,.975]) if len(a) else None,
                        positive=int(sum(a>0)),negative=int(sum(a<0)),zero=int(sum(a==0)),
                        le_original=int(sum(a<=observed)) if observed is not None else None)
                full[f"{lab}/{mode}/{d}"] = metrics
    return full


def run(out):
    head = git("rev-parse","HEAD").decode().strip()
    cfg = json.loads(blob(FREEZE,SOURCE+"/design.json"))
    base = cfg["base"]
    require(git("rev-parse",FREEZE+"^").decode().strip()==base,"basis")
    git("merge-base","--is-ancestor",FREEZE,head)
    require(not git("status","--porcelain","--",SOURCE,"tests/test_e002_transfer.py"),"dirty sources")
    require(not git("diff","--name-only",base,head,"--","validation","research/S3_parameter_realizability/GEOMETRY_E002"),
            "historical dependencies changed")
    for f in ("design.json","PROTOCOL.md"):
        require(blob(FREEZE,SOURCE+"/"+f)==blob(head,SOURCE+"/"+f), "freeze mismatch")
    raw = blob(cfg["data_commit"],cfg["data_path"])
    require(sha(raw)==cfg["data_sha256"] and raw==blob(base,cfg["data_path"]),"input changed")
    ref = blob(base,OLD+"/points.json")
    require(sha(ref)==cfg["points_sha256"] and sha(blob(base,OLD+"/artifact_manifest.json"))==
            cfg["base_manifest_sha256"],"reference mismatch")
    original = json.loads(ref)["raw"]
    z,c,labels,dev = load_grid(json.loads(raw))
    save(out/"provenance.json",dict(config=cfg,freeze=FREEZE,execution=head,
         protocol_sha256=sha(blob(FREEZE,SOURCE+"/PROTOCOL.md")),python=platform.python_version(),
         numpy=np.__version__,os=platform.system(),arch=platform.machine(),numeric_threads=1))
    cells, controls, matrices, mask_rows, prefix, orig = [], [], [], [], [], {}
    high=0.
    for rep in range(-1,cfg["paired_swaps"]):
        if rep==-1:
            X,C,R=z,c,labels
        else:
            mask = swap_mask(rep)
            mask_rows.append(dict(rep=rep,swap_hex=np.packbits(mask.ravel(), bitorder="big").tobytes().hex(),
                                  exchanged=int(mask.sum())))
            X,C,R=swap(z,mask),swap(c,mask),np.stack([swap(lab,mask) for lab in labels])
        for d in DIMS:
            x=X[:,:,:,:d]
            h=whitening(x[0])
            require(h.shape==(d,d),"rank-deficient reference, stop")
            for lab,r in zip(LAB,R):
                for mode in MODES:
                    key=dict(label=lab,method=mode,d=d)
                    row,dt=fit(x,C,r,h,mode,rep==-1)
                    cells.append(dict(rep=rep,**key,**row))
                    if rep!=-1:
                        continue
                    require(row["status"]=="OK","unexpected baseline support")
                    refcell = original[lab]["grid"][str(d)]["methods"][mode]
                    for field, value in (("W",row["B_W"]),("L",row["B_L"]),("kl",row["B_kl"])):
                        high=max(high,check(value,refcell["B"][field],field))
                    high=max(high,check(row["A_W"],refcell["A"]["W"],"fitted W"),
                        check(dt["v"],np.asarray(refcell["direction"])*refcell["scale"],"direction"))
                    M=dt["T"]
                    for i in range(12):
                        part = refcell["B"]["prefix"][i]["W"]
                        high=max(high,check(M[:,i].sum(),part if part is not None else 0.,"B prefix"))
                        prefix.append(dict(**key,prefix=f"X{i:02}",n_A=dt["counts"][0,i],n_B=dt["counts"][1,i],
                            A_source=M[i].sum(),B_target=M[:,i].sum(),same=M[i,i],
                            B_other=M[:,i].sum()-M[i,i],B_dp=dt["loss"][i]))
                        for j in range(12):
                            matrices.append(dict(**key,A_source=f"X{i:02}",B_target=f"X{j:02}",
                                n_A=dt["counts"][0,i],n_B=dt["counts"][1,j],value=M[i,j]))
                    for alt, rr in zip(LAB,R):
                        W=(response(C[1],rr[1])*dt["t"]).sum()/rr[1].sum()
                        controls.append(dict(**key,eval_label=alt,B_W=W,B_dp=np.mean(rr[1]*dt["t"])))
                    orig[f"{lab}/{mode}/{d}"]=permutation(C[1],r[1],dt["t"],dev)
        if rep==-1 or rep%64==0:
            print(rep,len(cells),round(time.process_time(),4),flush=True)
            require(time.process_time()<3600,"process budget")
    require(len(mask_rows)==512 and len(cells)==6156 and len(matrices)==1728 and
            len(prefix)==144 and len(controls)==24, "coverage")
    for f, data in (("cells",cells),("pairs",matrices),("prefix",prefix),
                    ("masks",mask_rows),("cross_labels",controls)):
        table(out/(f+".csv"), data)
    save(out/"permutation.json",orig)
    save(out/"summary.json",summarize(cells))
    size=sum(f.stat().st_size for f in out.iterdir())
    require(size<cfg["limits"]["extra_bytes"]//4, "disk budget")
    save(out/"execution_status.json",dict(run=cfg["run"],status="EXECUTED_PENDING_REVIEW",
        scope=cfg["scope"],observed=12,swaps=512,swapped_cells=len(cells)-12,matrix_entries=len(matrices),
        status_counts=Counter(r["status"] for r in cells),max_base_scaled_error=high,
        max_identity_scaled_error=max(r.get("err",0.) for r in cells),cpu_seconds=time.process_time(),
        wall_seconds=time.perf_counter()-START,bytes_before_status=size,model_forwards=0,new_tokens=0,
        gpu_jobs=0,backprop=0,updates=0,human="PENDING",scientific_review="PENDING"))


if __name__=="__main__":
    target=Path(sys.argv[1])
    target.mkdir(parents=True,exist_ok=False)
    try:
        run(target)
    except Exception as exc:
        save(target/"STOP.json",dict(status="STOPPED",failure=type(exc).__name__))
        raise
