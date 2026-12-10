"""Independent reference, derivative, finite-difference and restoration audit."""
import argparse
from fractions import Fraction
import hashlib
import math
from pathlib import Path
from statistics import fmean, quantiles

import numpy as np

from research.S3_parameter_realizability.PRE02_EXEC01.inputs import DESIGN, ROOT, check, read, write


NEW = Path(__file__).with_name("design.json")
OLD = ROOT/"validation/RQ03_S3_PRE02_EXEC01"


def digest(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def close(actual,expected,absolute=2e-12):
    check(math.isclose(actual,expected,rel_tol=2e-9,abs_tol=absolute),"Independent scalar mismatch")


def reference(gpu, stage, weights):
    file=gpu/"restricted_reference.json"
    rows=read(file) if file.exists() else []
    old=read(OLD/"reference_weight_manifest.json")["rounds"][0]
    if weights:
        check(weights["bf16_source"]==old["bf16_source"] and weights["promoted_fp32"]==old["promoted_fp32"],
              "Executed model numeric provenance mismatch")
    n=0
    failures=[]
    for key in stage["probe_paths"]:
        anchor=read(OLD/"round1"/f"{key}.json")
        T=anchor["generated_tokens"]
        for i in (0,(T-1)//2,T-1):
            if n>=len(rows):
                break
            p=rows[n]; n+=1
            check((p["path"],p["offset"],p["prefix_length"],p["finish_reason"])==
                  (key,i,anchor["prefix_tokens"]+i,anchor["finish_reason"]),"Probe geometry mismatch")
            fixed=anchor["modes"]["uncached_prefix"]["logit_row_sha256"][i]
            check(fixed==p["historical_sha256"],"Wrong canonical hash anchor")
            expected={"no_grad_first","no_grad_repeat","future_tail_control","autograd_functional_forward","vjp_primal"}
            expected.update(f"jvp_primal_{j}" for j in stage["score_directions_one_based"])
            check(set(p["primal_comparisons"])==expected,"Probe has missing modes")
            passed=all(x["sha256"]==fixed for x in p["primal_comparisons"].values())
            check(passed==p["passed"],"Probe classification mismatch")
            if not passed:
                failures.append(p)
    check(n==len(rows),"Unexpected additional probes")
    return {"planned":18,"completed":n,"exact_primal_matches":sum(sum(x["sha256"]==p["historical_sha256"]
            for x in p["primal_comparisons"].values()) for p in rows),"comparisons_per_position":9,
            "failures":failures,"gate":"PASS" if n==18 and not failures else ("FAIL" if failures else "INCOMPLETE"),
            "cross_device":"NOT_APPLICABLE_SINGLE_APPROVED_H20"}


def effective_cpu(score,snapshot,weights):
    import torch
    from safetensors import safe_open
    with safe_open(snapshot/"model.safetensors",framework="pt",device="cpu") as source:
        raw=source.get_tensor(score["parameter"])
        base=raw.to(torch.bfloat16).float().numpy().astype("<f4",copy=False)
    target=weights["promoted_fp32"]["target_sha256"]
    check(digest(base)==target,"Independent target FP32 reference hash mismatch")
    bank=np.load(ROOT/score["direction_bank"],allow_pickle=False)
    directions={}
    for i in score["directions_one_based"]:
        direction=(bank[0,:,i-1,None]*bank[1,None,:,i-1]).astype("<f4")
        check(digest(direction)==weights["direction_sha256"][str(i)],"Independent direction hash mismatch")
        for h in score["fd_step_sizes"]:
            scaled=np.multiply(direction,np.float32(h),dtype=np.float32)
            plus=np.add(base,scaled,dtype=np.float32)
            minus=np.subtract(base,scaled,dtype=np.float32)
            x=direction.astype(np.float64)
            delta=(plus.astype(np.float64)-minus.astype(np.float64))/(2*h)
            directions[i,h]={"positive_changed":int(np.count_nonzero(plus!=base)),
                             "negative_changed":int(np.count_nonzero(minus!=base)),
                             "plus_sha256":digest(plus),"minus_sha256":digest(minus),
                             "restored_parameter_sha256":target,
                             "center_relative_error":float(np.linalg.norm(delta-x)/np.linalg.norm(x))}
    return directions


def intervals(rows, v, cap):
    windows=[]
    consecutive=[]
    for row in rows:
        h=row["h"]
        current=row["valid"] and abs(row["center_slope"]-v)<=cap
        if not current:
            consecutive=[]
            continue
        if consecutive and abs(consecutive[-1]["center_slope"]-row["center_slope"])>cap:
            consecutive=[]
        consecutive.append(row)
        if len(consecutive)>=3:
            windows.append([p["h"] for p in consecutive])
    return windows


def timings(values):
    if not values:
        return None
    p=quantiles(values,n=100,method="inclusive") if len(values)>1 else values*99
    return {"count":len(values),"seconds_sum":math.fsum(values),"mean_seconds":fmean(values),
            "p50_seconds":p[49],"p95_seconds":p[94],"calls_per_second":len(values)/math.fsum(values)}


def score_audit(gpu,snapshot,spec,weights):
    pairs=list(gpu.glob("*.fd.json"))
    known=effective_cpu(spec,snapshot,weights) if pairs else {}
    rows={}
    ad_positions,pair_count,forward_calls=0,0,0
    va,ja,fa=[],[],[]
    all_reference_gaps=[]
    for key in spec["path_ids"]:
        file=gpu/f"{key}.ad.json"
        anchor=read(OLD/"round1"/f"{key}.json")
        old=anchor["modes"]["uncached_prefix"]["token_logp"]
        entries=read(file)["positions"] if file.exists() else []
        if entries:
            check(len(entries)==len(old),"Missing AD target positions")
            ad_positions+=len(entries)
            for i,p in enumerate(entries):
                check(p["offset"]==i and p["history_length"]==anchor["prefix_tokens"]+i,"AD history mismatch")
                close(p["reference_logp"],old[i])
                va.append(p["vjp_wall"]); ja.extend(p["jvp_wall"])
                all_reference_gaps.extend(abs(logp-old[i]) for logp in [p["vjp_logp"],*p["jvp_logp"]])
        for j,index in enumerate(spec["directions_one_based"]):
            v=math.fsum(p["vjp"][j] for p in entries) if entries else None
            k=math.fsum(p["jvp"][j] for p in entries) if entries else None
            tol=spec["vjp_jvp_atol"]+spec["vjp_jvp_rtol"]*max(abs(v),abs(k)) if entries else None
            fd_bound=spec["fd_atol"]+spec["fd_rtol"]*abs(v) if entries else None
            recorded=[]
            previous=None
            for step,h in enumerate(spec["fd_step_sizes"],3):
                name=gpu/f"{key}.D{index}.h{step}.fd.json"
                if not name.exists():
                    continue
                check(entries,"FD present without canonical AD")
                result=read(name)
                check(result["h"]==h and result["calls"]==2*len(old),"Frozen FD identity mismatch")
                source=known[index,h]
                for field in ("positive_changed","negative_changed","plus_sha256","minus_sha256","restored_parameter_sha256"):
                    check(source[field]==result[field],f"Independent CPU FD check: {field}")
                close(source["center_relative_error"],result["center_relative_error"])
                slope=float((Fraction(result["plus_logp"])-Fraction(result["minus_logp"]))/(2*Fraction(h)))
                close(slope,result["center_slope"])
                valid=source["positive_changed"]>0 and source["negative_changed"]>0 and source["center_relative_error"]<=spec["fd_center_relative_direction_error_max"]
                discrepancy=abs(slope-v)
                convergence=math.log2(previous/discrepancy) if previous and discrepancy else None
                recorded.append({"h":h,"h_exponent":step,"center_slope":slope,"error_vs_vjp":discrepancy,
                                 "previous_to_current_log2_error_ratio":convergence,"valid":valid,
                                 "center_direction_relative_error":source["center_relative_error"],
                                 "positive_changed":source["positive_changed"],"negative_changed":source["negative_changed"],
                                 "call_seconds":result["forward_seconds"]/result["calls"]})
                previous=discrepancy
                pair_count+=1
                forward_calls+=result["calls"]
                fa.append(result["forward_seconds"]/result["calls"])
            grid_ok=len(recorded)==len(spec["fd_step_sizes"])
            windows=intervals(recorded,v,fd_bound) if grid_ok else []
            case_status="NOT_RUN" if not entries else ("INCOMPLETE" if not grid_ok else (
                "PASS" if abs(v-k)<=tol and windows else "FAIL"))
            rows[f"{key}:D{index}"]={"status":case_status,"path":key,"direction":index,
                 "vjp":v,"jvp":k,"vjp_jvp_abs_error":None if not entries else abs(v-k),
                 "vjp_jvp_tol":tol,"fd_tol":fd_bound,"valid_windows":windows,
                 "minimum_effective_h":min((r["h"] for r in recorded if r["valid"]),default=None),
                 "canonical_vjp_logp_sum":math.fsum(p["vjp_logp"] for p in entries) if entries else None,
                 "canonical_jvp_logp_sum":math.fsum(p["jvp_logp"][j] for p in entries) if entries else None,
                 "fd":recorded}
    check(pair_count==len(pairs),"Unexpected extra FD result")
    return {"items":rows,"ad_positions":ad_positions,"fd_pairs":pair_count,"fd_forwards":forward_calls,
            "ad_primal_max_abs_error_nat":max(all_reference_gaps,default=None),
            "independent_unique_float32_perturbation_pairs":len(known),
            "timing":{"VJP":timings(va),"JVP":timings(ja),"FD_seconds_per_forward_per_pair":timings(fa)}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("gpu","snapshot","output"):
        parser.add_argument("--"+field,type=Path,required=True)
    args=parser.parse_args()
    spec=read(DESIGN)
    stage=read(NEW)
    observed=read(args.gpu/"execution_status.json")
    weights_file=args.gpu/"reference_weight_manifest.json"
    weights=read(weights_file) if weights_file.exists() else {}
    r=reference(args.gpu,stage,weights)
    s=score_audit(args.gpu,args.snapshot,spec["score_validation"],weights)
    check(observed["new_generation_requests"]==observed["training_steps"]==observed["persistent_parameter_updates"]==0,
          "Unexpected work outside authorization")
    check(s["fd_pairs"]==observed["fd_pairs"] and s["fd_forwards"]==observed["fd_forwards_completed"] and
          s["ad_positions"]==observed["ad_positions"],"Counter and artifact mismatch")
    if observed["reference_gate"]=="PASS":
        check(r["gate"]=="PASS","Runner and replay gate disagree")
    if r["gate"]=="FAIL":
        check(s["ad_positions"]==s["fd_pairs"]==0,"Score executed after failed reference gate")
    intact=(weights and weights.get("device_fp32_after")==weights["device_fp32_before"] and observed.get("weights_unchanged"))
    final=observed["status"]
    if final=="SCORE_EXECUTED_AWAITING_NUMERICAL_GATE":
        check((s["ad_positions"],s["fd_pairs"],s["fd_forwards"])==(624,144,44928),"Incomplete final grid")
        final=("CANONICAL_SCORE_VALIDATION_COMPLETE_PENDING_REVIEW" if
               intact and all(row["status"]=="PASS" for row in s["items"].values()) else "STOPPED_SCORE_GATE_FAILED")
    summary={**observed,"gpu_runner_status":observed["status"],"status":final,
             "canonical_reference_status":"CANONICAL_REFERENCE_VALIDATED_WITHIN_RESTRICTED_SCOPE"
             if r["gate"]=="PASS" and intact else r["gate"],
             "score_status":"PASS" if final=="CANONICAL_SCORE_VALIDATION_COMPLETE_PENDING_REVIEW"
             else ("FAIL" if final=="STOPPED_SCORE_GATE_FAILED" else observed["score_status"])}
    args.output.mkdir(exist_ok=False)
    write(args.output/"execution_status.json",summary)
    write(args.output/"numerical_results.json",{"restricted_reference":r,"score":s})
    write(args.output/"gpu_resource_summary.json",{"gpu_wall_seconds":observed["wall_seconds"],
          "resource":observed.get("resource"),"io":observed["io"],"score_timings":s["timing"],
          "cross_device":r["cross_device"]})
    print(final,r["completed"],s["ad_positions"],s["fd_pairs"],flush=True)


if __name__=="__main__":
    main()
