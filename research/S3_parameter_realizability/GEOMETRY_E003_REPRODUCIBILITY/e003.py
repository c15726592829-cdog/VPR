"""Shared identity and schedule. Reuse the exact paper-generation kernel."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LEGACY = HERE.parent / "GEOMETRY_E002_LLMVAR01"
sys.path.insert(0, str(LEGACY))
from common import (CFG as OLD, GIB, PRIVATE, PUBLIC, check, file_sha, encode, now, obj, save, sha)

PLAN = HERE / "design.json"
P = obj(PLAN)
MODELS, DATA = list(P["models"]), P["datasets"]
check(P["temperature"] == [r[2] for r in OLD["arms"]] and P["prompt_index"] == [r[1] for r in OLD["arms"]]
      and OLD["max_new_tokens"] == P["max_new_tokens"] and OLD["eos"] == [151645,151643], "kernel")
BASE = ROOT / "validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/export"


def digest(*parts):
    return sha("|".join(map(str, (P["seed"], *parts))).encode())


def stream(key):
    return int(digest("batch", key)[:15], 16)


def code_fingerprint():
    files = [p for parent in (HERE, LEGACY, ROOT/"src/vpr") for p in parent.glob("*.py")]
    files.extend([PLAN, LEGACY/"design.json", ROOT/"experiments/E001/prepare_data.py",
                  ROOT/"experiments/CAL01/verifier.py", BASE/"roster.json", BASE/"policies.json"])
    return {p.relative_to(ROOT).as_posix():file_sha(p) for p in sorted(files)}


def models(main, small):
    expected = obj(ROOT / "validation/RQ01_PRE01/asset_preparation.json")["model"]
    check(expected["revision"] == P["models"]["main"]["revision"], "revision")
    result = {}
    for name, folder in zip(MODELS, (main,small)):
        hashes = {f:file_sha(Path(folder)/f) for f in expected["files"]}
        want = {f:x["sha256"] for f,x in expected["files"].items()}
        want["model.safetensors"] = P["models"][name]["weights"]
        if name == "small":
            want["config.json"] = P["models"][name]["config"]
        check(hashes == want, "asset fingerprint")
        result[name] = hashes
    return result


def schedule(questions, phase, slot, model):
    check(phase in P["phases"] and model in MODELS and 0 <= slot < 4, "phase/slot")
    for ds in DATA:
        for role in phase:
            r = P["replicas"].index(role)
            group = [q for q in questions if q["ds"]==ds and (q["i"]+r)%4 == slot]
            check(len(group)==P["batch"], "batch coverage")
            for a in range(4):
                key = f"{phase}-{model}-{slot}-{ds}-{role}-{a}"
                yield key, group, role, a


def validate_plan(roster):
    check(len(roster)==512 and len({q["id"] for q in roster})==512 and
          len({q["norm"] for q in roster})==512, "duplicate")
    for d in DATA:
        check([q["i"] for q in roster if q["ds"]==d]==list(range(256)), "index")
    seeds = [stream(k) for phase in P["phases"] for name in MODELS for slot in range(4)
             for k,*_ in schedule(roster,phase,slot,name)]
    check(len(seeds)==len(set(seeds))==256 and len(seeds)*64==P["max_requests"]
          and len(seeds)*64*1024==P["max_tokens"], "seed or budget")


def load_table(rows, roster, phase, name):
    lookup = {}
    for row in rows:
        if row["model"]!=name:
            continue
        key = row["id"],row["r"],row["a"]
        check(key not in lookup and row["r"] in list(phase) and row["a"] in range(4), "coordinate")
        check(0 < row["out"] <= 1024 and (row["stop"]=="eos" or
              row["stop"]=="length" and row["out"]==1024), "stop")
        for v in ["v0","v1"]:
            check(row[v] in (0,1) and row[v]==int(row[v+"_status"]=="correct"), "label")
        lookup[key]=row
    check(len(lookup)==4096, "panel count")
    out=[]
    for item in roster:
        for role in phase:
            for a in range(4):
                r=lookup[item["id"],role,a]
                check(r["in"]==item["widths"][a//2] and r["slot"]==(item["i"]+ord(role)-65)%4
                      and r["ds"]==item["ds"], "row binding")
                out.append([r["v0"],r["v1"],-(r["in"]+r["out"])])
    return np.asarray(out,float).reshape(512,2,4,3)


def weights(u,tau=64):
    s, c = u[...,0], -u[...,2]
    z = s * np.exp(-c/tau)
    d = z.sum(-1,keepdims=True)
    q = ((1-s)+s.sum(-1,keepdims=True)*z/np.where(d>0,d,1))/4
    check(np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(-1),1) and
          np.allclose((q*s).sum(-1),s.mean(-1)), "invalid tilt")
    return q


def apply(q, u):
    return np.sum((q-.25)[...,None]*u,axis=-2)


def predictions(ab, roster):
    w=weights(ab[:,0])
    same=apply(w,ab[:,0])
    independent=apply(w,ab[:,1])
    return [dict(id=row["id"], q=w[i].tolist(), own=same[i].tolist(),
                 forecast=independent[i].tolist()) for i,row in enumerate(roster)]


def seal():
    names=sorted(f.name for f in PUBLIC.glob("*.json") if f.name.startswith("AB") or f.name in
                 {"roster.json","preflight.json","predictions.json"})
    check(len(names)==3+1+4+1+1, "seal coverage")
    return {name:file_sha(PUBLIC/name) for name in names}


def require_lock(expected):
    path=PUBLIC/"commitment.json"
    check(file_sha(path)==expected and obj(path)==seal(), "missing or altered AB seal")
