"""Approved sparse cross-device identity probes using existing tokens only."""
import argparse
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path

from research.S3_parameter_realizability.PRE01.inputs import join_key, jsonl
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import digest_file, read, require, write
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import fp64_bits, history_sha256, sha256

from .access import DESIGN, ROOT, permit
from .prefixes import load_frozen
from .reference_binding import PILOT_ARCHIVE, approved_pilot_reference, identity, verified_score_preparer


OLD = ROOT/"validation/RQ03_S3_PRE02_EXEC02"
FROZEN = ROOT/"validation/RQ03_S3_GEOMETRY_E001/qualification_probe_manifest.json"


@dataclass(frozen=True)
class Probe:
    route: str
    offset: int
    last: int
    history: tuple
    target: int
    expected_sha: str | None = None
    expected_logp_bits: str | None = None
    ad: bool = False


def longest(source):
    _,items=load_frozen(source)
    _,key,prompt_row=max(items,key=lambda x:len(x[2]["prefix_token_ids"]))
    best=None
    for row in jsonl(source/"rollouts.jsonl"):
        if join_key(row)==key:
            priority=(-len(row["generated_token_ids"]),row["batch_id"],row["rollout_id"])
            if best is None or priority < best[0]:
                best=priority,row
    require(best is not None and best[1]["prefix_token_ids"]==prompt_row["prefix_token_ids"],
            "LONG_FIXED_HISTORY_MISSING")
    row=best[1]
    ids=tuple(row["generated_token_ids"])
    last=len(ids)-1
    return Probe("LONGEST_FIXED_PREFIX",last,last,tuple(prompt_row["prefix_token_ids"])+ids[:-1],ids[-1],ad=True)


def probes(source, historical, pilot):
    old_rows={r["path_id"]:r for r in historical}
    anchor_rows=read(OLD/"gpu/restricted_reference.json")
    fixed=[]
    for anchor in anchor_rows:
        name,i=anchor["path"],anchor["offset"]
        row=old_rows[name]
        suffix=tuple(row["suffix"])
        last=len(suffix)-1
        fixed.append(Probe("H."+name,i,last,tuple(row["prompt"])+suffix[:i],suffix[i],
                           anchor["historical_sha256"],ad=name=="math.CAP_HIGH_PREFIX" and i==last))
    index={r["artifact"]:r["sha256"] for r in read(PILOT_ARCHIVE/"raw_data_index.json")["files"]}
    for name in ("O1.A0","O1.B0","O5.A0","O5.B0"):
        path=pilot/"stages/sample"/f"{name}.json"
        require(digest_file(path)==index[f"stages/sample/{name}.json"],"PILOT_SAMPLE_ARCHIVE_MISMATCH")
        actual=read(path)
        ids=tuple(actual["continuation"])
        last=len(ids)-1
        for i in sorted({0,last}):
            row=actual["positions"][i]
            hist=tuple(actual["prompt"])+ids[:i]
            require(row["target"]==ids[i] and row["history_sha256"]==history_sha256(hist),
                    "PILOT_PROBE_HISTORY_MISMATCH")
            fixed.append(Probe("P."+name,i,last,hist,ids[i],row["logits_sha256"],row["logp_bits"],True))
    fixed.append(longest(source))
    require(len(fixed)==27 and sum(p.ad for p in fixed)==10,"PREREGISTERED_QUALIFICATION_COVERAGE")
    return fixed


def inventory(work):
    return {"scope":"CPU_PROBE_IDENTITIES_ONLY","registered_positions":len(work),
            "rows":[{"route":p.route,"offset":p.offset,"full_path_last_offset":p.last,
                     "context_tokens":len(p.history),"history_sha256":history_sha256(p.history),
                     "end_class":("native_eos" if p.target in (151645,151643) else "length_cap"
                                  if p.offset==p.last==1023 else "interior"),
                     "archived_logits_sha256":p.expected_sha,"ad":p.ad} for p in work]}


def cpu_plan(source,pilot):
    from research.S3_parameter_realizability.PRE02_EXEC01.inputs import validate_routes

    spec=read(ROOT/"research/S3_parameter_realizability/PRE02/design.json")
    historical,_=validate_routes(source,spec)
    return inventory(probes(source,historical,pilot))


def qualify(args):
    approval,deadline=permit(args.approval,"MULTI_GPU_REFERENCE_AND_LOCAL_AD",args.execution_commit,gpu=True)
    plan=read(DESIGN)["qualification"]
    require(approval["max_seconds"]<=60*plan["device_time_limit_minutes_candidate"]
            and approval["max_jvp_calls"]==plan["max_jvps_per_device"],"UNAPPROVED_QUALIFICATION_WORKLOAD")

    import torch
    from research.S3_parameter_realizability.PRE02_EXEC01.forward import preflight
    from research.S3_parameter_realizability.PRE02_EXEC01.kernels import cpu_logits,logprobs,prefix_logits
    from research.S3_parameter_realizability.PRE02_EXEC01.runtime import Budget,fingerprint,load_reference
    from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.score_backend import make_vjp_preparer

    args.output.mkdir(mode=0o700)
    spec,inputs,historical=preflight(args.e001_source,args.snapshot)
    work=probes(args.e001_source,historical,args.pilot_run)
    require(inventory(work)==read(FROZEN),"QUALIFICATION_INPUT_IDENTITIES_DIFFER")
    parameter=spec["score_validation"]["parameter"]
    budget=Budget(approval,deadline)
    model,weights=load_reference(args.snapshot,spec["reference"],parameter,budget)
    reference,expected_directions=approved_pilot_reference()
    actual_reference=identity(inputs,weights)
    write(args.output/"reference_identity.json",actual_reference,durable=True)
    require(actual_reference==reference,"QUALIFY_REFERENCE_IDENTITY_MISMATCH")
    checks,jvp=[],[]
    counts=Counter()
    prepared=make_vjp_preparer(model,spec["score_validation"],budget.device,budget,
                              {p.route:p.last for p in work},checks,Counter(),
                              plan["max_jvps_per_device"],jvp,counts)
    prepare=verified_score_preparer(prepared,expected_directions,report=args.output/"direction_binding.json")
    report=[]
    for point in work:
        rec={"route":point.route,"offset":point.offset,"context_tokens":len(point.history),"rounds":[],"status":"STARTED"}
        report.append(rec)
        try:
            require(len(point.history)<=model.config.max_position_embeddings,"QUALIFY_CONTEXT_LIMIT")
            source=torch.tensor([point.history],dtype=torch.long,device=budget.device)
            for _ in range(plan["no_grad_repeats"]):
                budget()
                counts["model_forwards"]+=1
                with torch.inference_mode():
                    logits=prefix_logits(model,source)
                    raw=cpu_logits(logits).tobytes()
                    require(len(raw)==151936*4,"QUALIFY_VOCABULARY_MISMATCH")
                    rec["rounds"].append({"logits_sha256":sha256(raw),"logp_bits":fp64_bits(float(logprobs(logits)[point.target]))})
            first,last=rec["rounds"]
            require(first==last and (point.expected_sha is None or first["logits_sha256"]==point.expected_sha)
                    and (point.expected_logp_bits is None or first["logp_bits"]==point.expected_logp_bits),
                    "QUALIFY_CANONICAL_REPEAT_OR_ARCHIVE_MISMATCH")
            if point.ad:
                counts["ad_primals"]+=1
                actual=prepare(point.route,point.offset,point.history,point.target)
                require(actual.history_sha256==history_sha256(point.history) and sha256(actual.logits_fp32_le)==first["logits_sha256"]
                        and actual.logp_bits==first["logp_bits"],"QUALIFY_ACTUAL_AD_PRIMAL_MISMATCH")
                counts["pullbacks"]+=1
                values=list(actual.pullback_all_directions())
                require(len(values)==64 and all(map(math.isfinite,values)),"QUALIFY_DIRECTION_PROJECTION_MISMATCH")
                rec["ad_primal_identical"],rec["direction_values"]=True,values
            rec["status"]="PASS"
        except Exception as error:
            rec.update(status="STOPPED",reason=type(error).__name__)
            raise
        finally:
            write(args.output/"probes.json",report,durable=True)
    budget()
    require(counts=={"model_forwards":54,"ad_primals":10,"pullbacks":10,"jvp_calls":20} and len(jvp)==20
            and len(checks)==10,"QUALIFICATION_ACTUAL_COUNT_MISMATCH")
    require(fingerprint(model,parameter)==weights["device_fp32_before"],"QUALIFICATION_WEIGHTS_CHANGED")
    write(args.output/"COMPLETE.json",{"status":"PASS","scope":"QUALIFICATION_ONLY","execution_commit":args.execution_commit,
          "design_sha256":digest_file(DESIGN),"gpu_uuid_sha256":approval["gpu_uuid_sha256"],
          "approval_sha256":digest_file(args.approval),"input_hashes":inputs,
          "reference_identity":actual_reference,"direction_sha256":prepared[1],
          "weight_sha256":actual_reference["weight_sha256"],"projection_checks":checks,
          "counts":dict(counts),"new_tokens":0,"jvp_checks":jvp,"probe_sha256":digest_file(args.output/"probes.json"),
          "resource":budget.snapshot()},durable=True)


def compare(directories):
    require(len(directories)==2,"TWO_DEVICE_QUALIFICATION_REQUIRED")
    expected_reference,expected_directions=approved_pilot_reference()
    types=[]
    for root in directories:
        meta,rows=read(root/"COMPLETE.json"),read(root/"probes.json")
        require(meta["status"]=="PASS" and meta["scope"]=="QUALIFICATION_ONLY"
                and len(rows)==27 and all(r["status"]=="PASS" for r in rows)
                and meta["counts"]=={"model_forwards":54,"ad_primals":10,"pullbacks":10,"jvp_calls":20}
                and meta["new_tokens"]==0 and len(meta["jvp_checks"])==20 and len(meta["projection_checks"])==10
                and meta["reference_identity"]==expected_reference and meta["direction_sha256"]==expected_directions
                and meta["probe_sha256"]==digest_file(root/"probes.json"),"INCOMPLETE_DEVICE")
        types.append((meta,rows))
    devices=[t[0]["gpu_uuid_sha256"] for t in types]
    require(len(devices)==len(set(devices)), "DUPLICATE_DEVICE_QUALIFICATION")
    first,template=types[0]
    for current,rows in types[1:]:
        require(all(first[k]==current[k] for k in ("execution_commit","design_sha256","input_hashes","weight_sha256",
                    "direction_sha256","reference_identity")) and first["resource"]["driver"]==current["resource"]["driver"],
                "CROSS_DEVICE_ASSET_OR_DRIVER_MISMATCH")
        for a,b in zip(template,rows,strict=True):
            require(all(a[k]==b[k] for k in ("route","offset","context_tokens","rounds")),"CROSS_DEVICE_RAW_PRIMAL_MISMATCH")
            va,vb=a.get("direction_values",()),b.get("direction_values",())
            require(all(abs(x-y)<=1e-4+0.01*max(abs(x),abs(y)) for x,y in zip(va,vb,strict=True)),
                    "CROSS_DEVICE_DIRECTION_MISMATCH")
    return {"status":"PASS","scope":"DEVICE_IDENTITY_ONLY","execution_commit":first["execution_commit"],
            "design_sha256":first["design_sha256"],"gpu_uuid_sha256":devices,
            "driver":first["resource"]["driver"],"weight_sha256":first["weight_sha256"],
            "reference_identity":first["reference_identity"],"direction_sha256":first["direction_sha256"],
            "device_receipt_sha256":[digest_file(f/"COMPLETE.json") for f in directories],"new_tokens":0}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    cmds=p.add_subparsers(dest="action",required=True)
    plan=cmds.add_parser("plan")
    for key in ("e001-source","pilot-run","output"):
        plan.add_argument("--"+key,type=Path,required=True)
    test=cmds.add_parser("device")
    for key in ("approval","e001-source","snapshot","pilot-run","output"):
        test.add_argument("--"+key,type=Path,required=True)
    test.add_argument("--execution-commit",required=True)
    group=cmds.add_parser("compare")
    group.add_argument("--device",type=Path,action="append",required=True)
    group.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.action=="device":
        qualify(a)
    elif a.action=="plan":
        write(a.output,cpu_plan(a.e001_source,a.pilot_run))
    else:
        write(a.output,compare(a.device))
