"""Independent check of EXEC01's immutable public and restricted server evidence."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import quantiles
import subprocess

ROOT = Path(__file__).resolve().parents[3]


BASE = "b9bf27f34d74419029fcd456be9bc25b19a20084"
EXEC = "7c23f9805e6e0ad2ff967b6a7125c43c74fc8a39"
OLD = ROOT/"validation/RQ03_S3_PRE02_EXEC01"
MODES = ("uncached_prefix", "kv", "teacher_forced")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def near(a,b):
    check(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-12), "Numerical archive mismatch")


def verify_manifest():
    files = read(OLD/"artifact_manifest.json")["files"]
    for entry in files:
        raw = subprocess.check_output(("git","cat-file","blob",f"{BASE}:{entry['path']}"),cwd=ROOT)
        check(hashlib.sha256(raw).hexdigest()==entry["sha256"] and len(raw)==entry["bytes"],
              f"Git archival hash mismatch: {entry['path']}")
    return len(files)


def inspect(folder, archived):
    status = read(archived/"execution_status.json")
    numerics = read(archived/"numerical_results.json")
    weights = [read(folder/f"round{n}"/"reference_weight_manifest.json") for n in (1,2)]
    summaries = [read(folder/f"round{n}"/"execution_status.json") for n in (1,2)]
    for w,s in zip(weights,summaries,strict=True):
        check(w["promoted_fp32"]==w["device_fp32_before"]==w["device_fp32_after"], "Weight mismatch")
        check(s["execution_commit"]==EXEC and s["status"]=="COMPLETE" and s["weights_unchanged"], "GPU run identity")
        check(all(s[k]==0 for k in ("gradient_extractions","temporary_perturbations","new_generation_requests",
                                    "training_steps","persistent_parameter_updates")), "Unexpected downstream execution")
    check(weights[0]==weights[1] and status["rounds"]==summaries, "GPU round identities differ")
    check(status["score_status"]=="NOT_RUN" and status["status"]=="STOPPED_REFERENCE_KERNEL_GATE_FAILED",
          "Historical stopping rule differs")

    routes = status["planned_paths"]
    rounds = [{r:read(folder/f"round{i}"/f"{r}.json") for r in routes} for i in (1,2)]
    replay_total = path_total = repeated = hash_total = 0
    p99s = []
    for cases, posted in zip(rounds,numerics["replay_pairs"],strict=True):
        for left,right in combinations(MODES,2):
            diffs = []
            row = posted[f"{left}_vs_{right}"]
            for route in routes:
                record = cases[route]
                a,b = (record["modes"][m] for m in (left,right))
                delta = [x-y for x,y in zip(a["token_logp"],b["token_logp"],strict=True)]
                check(delta==row["paths"][route]["token_errors_nat"], "Archived token differences disagree")
                T=len(delta)
                near(math.fsum(delta),row["paths"][route]["fp64_signed_path_delta_nat"])
                near(a["fp32_path_sum"]-b["fp32_path_sum"],row["paths"][route]["fp32_signed_path_delta_nat"])
                check(max(map(abs,delta))<=.02 and abs(math.fsum(delta))<=.05+.002*T, "Replay path failure")
                path_total+=1
                diffs.extend(delta)
            p99=quantiles(list(map(abs,diffs)),n=100,method="inclusive")[98]
            near(p99,row["pooled"]["p99"])
            check(p99<=.01 and row["status"]=="PASS", "Replay summary failure")
            p99s.append(p99)
            replay_total+=len(diffs)
    for route in routes:
        for mode in MODES:
            a,b = (r[route]["modes"][mode] for r in rounds)
            check(a["token_logp"]==b["token_logp"], "Old same-device repetition differs")
            if mode==MODES[0]:
                check(a["logit_row_sha256"]==b["logit_row_sha256"], "Old canonical row hashes differ")
                hash_total+=len(a["logit_row_sha256"])
            repeated+=1
    check((replay_total,path_total,repeated,hash_total)==(37116,96,48,6186), "Wrong old coverage")
    return {"token_pairs":replay_total,"path_pairs":path_total,"same_gpu_pairs":repeated,
            "canonical_sha_pairs":hash_total,"replay_p99_nat":p99s,"weight_match":True,
            "old_execution":status["status"],"old_score":status["score_status"],
            "old_gpu_wall_seconds":[s["elapsed_seconds"] for s in summaries]}, numerics, rounds[0]


def raw_validation(folder, archived, source, numerics, first_round):
    import numpy as np
    from research.S3_parameter_realizability.PRE02_EXEC01.inputs import DESIGN, validate_routes

    spec=read(DESIGN)
    rows,_=validate_routes(source,spec)
    source_paths={p["path_id"]:p for p in rows}
    results=[]
    for key, entries in numerics["shape_probes"]["paths"].items():
        filename=folder/"restricted_shape_logits"/f"{key}.npz"
        check(hashlib.sha256(filename.read_bytes()).hexdigest()==
              numerics["shape_probes"]["restricted_logits_sha256"][key], "Restricted payload checksum mismatch")
        measured=read(folder/"round1"/(key+".shapes.json"))
        check(len(entries)==len(measured)==36, "Wrong shape coverage")
        with np.load(filename,allow_pickle=False) as z:
            for row, gpu in zip(entries,measured,strict=True):
                off,variant=row["offset"],row["variant"]
                check((off,variant)==(gpu["offset"],gpu["variant"]), "Shape ledger mismatch")
                left=z[f"{off}_base"]
                right=z[f"{off}_{variant}"]
                check(hashlib.sha256(left.tobytes()).hexdigest()==first_round[key]["modes"][MODES[0]]["logit_row_sha256"][off],
                      "Wrong canonical probe")
                l,r=left.astype("float64"),right.astype("float64")
                a=np.exp(l-l.max()); a/=a.sum()
                b=np.exp(r-r.max()); b/=b.sum()
                near(float(a.sum()),1.0); near(float(b.sum()),1.0)
                delta=np.log(a)-np.log(b)
                tv=.5*float(np.abs(a-b).sum())
                label=source_paths[key]["suffix"][off]
                values={"total_variation":tv,"max_abs_logp":float(np.abs(delta).max()),
                        "target_signed_logp":float(delta[label]),"kl_canonical_variant":float(np.sum(a*delta)),
                        "kl_variant_canonical":float(-np.sum(b*delta))}
                for field,value in values.items():
                    near(value,row[field]); near(value,gpu[field])
                prefix=source_paths[key]["prefix_tokens"]+off
                check(prefix==row["effective_tokens"],"Wrong selected history length")
                flags=all(gpu[flag] for flag in ("prefix_ok","position_ok","mask_ok","eos_rule_ok"))
                passed=flags and tv<=1e-5 and values["max_abs_logp"]<=5e-4
                check(row["passed"]==gpu["passed"]==passed,"Shape pass classification")
                results.append({"route":key,"offset":off,"variant":variant,"effective_tokens":prefix,
                                "passed":passed,**values})
    failed=[r for r in results if not r["passed"]]
    check(len(results)==576 and len(failed)==4 and
          {(r["route"],r["offset"],r["effective_tokens"]) for r in failed}=={("O5",144,234)},
          "Historical failure identity changed")
    groups={c:dict(Counter("PASS" if r["passed"] else "FAIL" for r in results if r["variant"].startswith(c)))
            for c in ("future_","batch_","left_pad_","right_pad_")}
    return {"shape_counts":groups,"shape_failures":failed,"shape_comparisons":results,
            "batch_equivalence":"BATCH_EQUIVALENCE_FAILED"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--restricted",type=Path)
    p.add_argument("--source",type=Path)
    args=p.parse_args()
    if args.restricted:
        check(args.source is not None,"Need locked E001 source")
        result,num,first=inspect(args.restricted,args.restricted/"audit")
        result.update(raw_validation(args.restricted,args.restricted/"audit",args.source,num,first))
    else:
        result,_,_=inspect(OLD,OLD)
        result["archived_files_verified"]=verify_manifest()
    write(args.output,result)
    print("EXEC01 historical evidence verified",result["old_execution"],result["token_pairs"],
          len(result.get("shape_comparisons",[])),flush=True)


if __name__=="__main__":
    main()
