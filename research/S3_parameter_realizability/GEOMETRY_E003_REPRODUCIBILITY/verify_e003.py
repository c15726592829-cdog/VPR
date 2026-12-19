"""Independent public audit. No imports from the execution or estimation pipeline."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import sys
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXEC = "d149a5fc48f75475001652561767cc0916a77be2"
METRICS = ("V0","V1","saved_tokens")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def seal(raw, expected):
    seal_file = raw/"commitment.json"
    require(sha(seal_file.read_bytes()) == expected, "lock SHA")
    records = read(seal_file)
    want = {"AB", "AB_devices", "AB_resources", "preflight", "roster", "predictions"}
    want.update("AB_worker"+str(j) for j in range(4))
    require(set(records)=={f+".json" for f in want}, "lock coverage")
    for name, value in records.items():
        require(sha((raw/name).read_bytes()) == value, "sealed file "+name)
    return len(records)


def ledger(raw, phase, roster, table, seeds):
    devices = read(raw/f"{phase}_devices.json")
    reference = read(raw/"AB_devices.json")["chosen"]
    keys = ("fingerprint","driver","index","gpu")
    chosen = devices["chosen"]
    require(len(chosen)==len({d["fingerprint"] for d in chosen})==4, "device count")
    for d, ref in zip(chosen,reference,strict=True):
        require(all(d[k]==ref[k] for k in keys) and "H20" in d["gpu"] and
                d["free_mib"]>=49152,"device identity")
    resource = read(raw/f"{phase}_resources.json")
    require(resource["exit_codes"]==[0]*4 and resource["success"],"worker status")
    prior = 0 if phase=="AB" else read(raw/"AB_resources.json")["wall_s"]
    require(prior==devices["used_s"] and prior+resource["wall_s"]<5400,"GPU time")
    obs = resource["observations"]
    require(len(obs)>1 and all(len(b)==6 and b[1]<6*2**30 and
            all(d[0]>=8192 for d in b[2:]) for b in obs),"resources")
    grouped = defaultdict(dict)
    rows = read(raw/f"{phase}.json")
    require(len(rows)==8192,"missing row")
    for y in rows:
        h, m, r, a = (y[k] for k in ("id","model","r","a"))
        q = roster[h]
        card = (q["i"]+ord(r)-65)%4
        name = f"{phase}-{m}-{card}-{q['ds']}-{r}-{a}"
        require(m in ("small","main") and r in list(phase) and a in range(4),"identity")
        require((y["batch"],y["slot"],y["pos"],y["ds"])==(name,card,q["i"]//4,q["ds"]),"rotation")
        require(y["in"]==q["widths"][a//2] and 0<y["out"]<=1024 and
                (y["stop"]=="eos" or y["stop"]=="length" and y["out"]==1024),"length")
        require(re.fullmatch("[0-9a-f]{64}",y["token_sha256"]),"token digest")
        for v in ("v0","v1"):
            require(y[v]==int(y[v+"_status"]=="correct"),"label")
        require((m,h,r,a) not in table and y["pos"] not in grouped[name],"duplicate coordinate")
        table[m,h,r,a] = [y["v0"],y["v1"],-y["in"]-y["out"]]
        grouped[name][y["pos"]]=y
    ledgers = {}
    for slot,d in enumerate(chosen):
        worker = read(raw/f"{phase}_worker{slot}.json")
        require(worker["fingerprint"]==d["fingerprint"] and not worker["tf32"]
                and worker["slot"]==slot and worker["phase"]==phase and
                len(worker["ledger"])==32,"worker identity")
        for b in worker["ledger"]:
            key = b["key"]
            expected = int(sha(("2026121803|batch|"+key).encode())[:15],16)
            require(expected==b["seed"] and expected not in seeds,"random stream")
            seeds.add(expected)
            g = grouped[key]
            require(set(g)==set(range(64)) and b["n"]==64 and b["slot"]==slot,"batch size")
            for y in g.values():
                require(all(y[k]==b[k] for k in ("model","r","a","slot")),"batch key")
            for k,source in (("input","in"),("out","out")):
                require(b[k]==sum(y[source] for y in g.values()),"token accounting")
            require(b["width"]==max(y["in"] for y in g.values()) and
                    b["steps"]==max(y["out"] for y in g.values()),"padded shape")
            require(0<b["allocated"]<=b["reserved"]<=24*2**30 and b["seconds"]>0,"memory or time")
            ledgers[key]=b
    require(len(ledgers)==128 and set(grouped)==set(ledgers),"batch plan")
    return ledgers


def centered_weights(actions,tau):
    good=[i for i,u in enumerate(actions) if u[0]]
    if len(good)<2:
        return [0.]*4
    best=max(actions[i][2] for i in good)
    scores={i:math.exp((actions[i][2]-best)/tau) for i in good}
    total=math.fsum(scores.values())
    return [(len(good)*scores[i]/total-1)/4 if i in good else 0. for i in range(4)]


def effect(v,actions):
    return np.array([math.fsum(d*s[j] for d,s in zip(v,actions,strict=True)) for j in range(3)])


def ci(x,draws):
    # Directly resample rows in chunks; independent of the frequency matrix method.
    means=np.concatenate([x[ix].mean(1) for ix in np.array_split(draws,100)])
    return np.percentile(means,[2.5,97.5],axis=0,method="linear").T


def audit(folder,output,expected,ab_only=False):
    raw=folder/"export"
    nsealed=seal(raw,expected)
    p=read(raw/"preflight.json")
    require(p["execution_commit"]==EXEC and p["excluded_ids"]==548,"source version")
    eol=read(Path(__file__).with_name("execution_eol.json"))
    require(len(eol)==9 and len(p["files"])==30 and set(eol)<=set(p["files"]),"source list")
    for fn,digest in p["files"].items():
        canonical=subprocess.check_output(["git","--no-replace-objects","show",EXEC+":"+fn],cwd=ROOT)
        working=(ROOT/fn).read_bytes()
        # Windows git archive used CRLF on nine paths without a fixed EOL attribute.
        exported=canonical
        if fn in eol:
            require(sha(canonical)==eol[fn]["git_sha256"] and b"\r" not in canonical
                    and digest==eol[fn]["archive_sha256"],"archive EOL map")
            exported=canonical.replace(b"\n",b"\r\n")
        require(sha(exported)==digest and working in (canonical,exported),"execution source "+fn)
    design=read(Path(__file__).with_name("design.json"))
    for m in ("main","small"):
        require(p["model_sha256"][m]["model.safetensors"]==design["models"][m]["weights"],"weight")
    require(sha((raw/"roster.json").read_bytes())==p["roster"],"roster hash")
    items=read(raw/"roster.json")
    roster={q["id"]:q for q in items}
    require(len(roster)==len({q["norm"] for q in items})==len(items)==512,"question coverage")
    prev=read(ROOT/"validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/export/roster.json")
    require(not set(roster).intersection(t["id"] for t in prev) and
            not {t["normalized_sha256"] for t in prev}.intersection(q["norm"] for q in items),"discovery overlap")
    for i,q in enumerate(items):
        require(q["i"]==i%256 and q["ds"]==("math" if i>=256 else "gsm8k") and
                q["draw"]==sha(("2026121803|question|"+q["id"]).encode()) and
                max(q["widths"])<=512 and (i%256==0 or q["draw"]>items[i-1]["draw"]),"sampling order")
    table, seeds, receipts = {}, set(), {}
    for phase in (["AB"] if ab_only else ["AB","CD"]):
        receipts.update(ledger(raw,phase,roster,table,seeds))
    differences=Counter()
    def equal(k,x,y):
        x,y=np.asarray(x,float),np.asarray(y,float)
        require(x.shape==y.shape,k+" shape")
        d=float(np.max(abs(x-y)))
        require(math.isfinite(d) and d<=1e-9,"independent "+k)
        differences[k]=max(differences[k],d)
    forecasts=read(raw/"predictions.json")
    if not ab_only:
        req=read(raw/"audit_restricted.json")
        index={x["id"]:x["sha256"] for x in req["private_index"]}
        require(len(req["private_index"])==len(index)==772 and req["verified_rows"]==16384 and
                req["dual_rechecks"]=={f"{ph}_{m}":512 for ph in ("AB","CD") for m in ("main","small")}
                and req["tokens"]==sum(b["out"] for b in receipts.values())<=16777216,"private count")
        for key,b in receipts.items():
            require(all(index[key+s]==b[k] for s,k in ((".json","sha256"),(".request","request_sha256"))),
                    "private digest")
        for k in ("inputs","keys"):
            require(index[k+".json"]==p[k],"input fingerprint")
        rng=np.random.Generator(np.random.PCG64(2026121833))
        draws=np.column_stack((rng.integers(0,256,(10000,256)),rng.integers(0,256,(10000,256))+256))
        report=read(output/"results.json")
        with (output/"question_effects.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        coord={(r["model"],r["question_id"],r["pair"]):r for r in rows}
        require(len(rows)==len(coord)==2048,"effects coverage")
    for m in ("main","small"):
        require(len(forecasts[m])==512,"predictions count")
        for tau in ([64] if ab_only else [64,32,128]):
            all_q=[]
            actual=[]
            for i,h in enumerate(roster):
                u=[ [table[m,h,r,a] for a in range(4)] for r in ("AB" if ab_only else "ABCD")]
                v=[centered_weights(acts,tau) for acts in u]
                y=[effect(w,x) for w,x in zip(v,u,strict=True)]
                require(all(abs(z[0])<=1e-12 and z[2]>=-1e-10 for z in y),"tilt invariant")
                if tau==64:
                    fp=forecasts[m][i]
                    require(fp["id"]==h,"forecast id")
                    equal("weights",np.asarray(v[0])+.25,fp["q"])
                    equal("A_own",y[0],fp["own"])
                    equal("B_forecast",effect(v[0],u[1]),fp["forecast"])
                if ab_only:
                    continue
                actual.append([effect(v[0],u[k]) for k in (2,3)])
                panels=[]
                for j,k,phase in ((0,1,"AB"),(2,3,"CD")):
                    same=(y[j]+y[k])/2
                    cross=(effect(v[j],u[k])+effect(v[k],u[j]))/2
                    gap=effect(np.subtract(v[j],v[k]),np.subtract(u[j],u[k]))/2
                    equal("decomposition",same-cross,gap)
                    panels.append([same,cross,gap])
                    if tau==64:
                        row=coord[m,h,phase]
                        require(row["dataset"]==roster[h]["ds"],"row dataset")
                        equal("question_effects",panels[-1],[[row[a+"_"+b] for b in METRICS]
                            for a in ("same","cross","gap")])
                all_q.append(panels)
            if ab_only:
                continue
            values=np.asarray(all_q)
            info=report["models"][m]
            panel=info["strengths"][str(tau)]["panels"]
            for name,x in zip(("AB","CD","both"),(values[:,0],values[:,1],values.mean(1))):
                for j,kind in enumerate(("same","cross","gap")):
                    equal("means",x[:,j].mean(0),panel[name][kind]["mean"])
                    if tau==64:
                        equal("intervals",ci(x[:,j],draws),panel[name][kind]["ci95"])
            if tau==64:
                for j,role in enumerate("CD"):
                    t=info["forecasts"]["tests"][role]
                    z=np.asarray(actual)[:,j]
                    equal("forecast_target",z.mean(0),t["actual"]["mean"])
                    for base,key in (("A","own"),("B","forecast"),("zero",None)):
                        fx=np.array([r[key] for r in forecasts[m]]) if key else 0
                        equal("forecast_MSE",np.mean((fx-z)**2,axis=0),t["MSE_"+base])
    record=dict(status="PASS",sealed_files=nsealed,commitment=expected,execution=EXEC,
                streams=len(seeds),questions=len(roster),paths=len(table),max_abs_delta=differences)
    print(json.dumps(record,sort_keys=True))
    if not ab_only:
        with (output/"independent_check.json").open("x",encoding="utf8") as f:
            json.dump(record,f,sort_keys=True,indent=2)
            f.write("\n")


if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],"--ab-only" in sys.argv[4:])
