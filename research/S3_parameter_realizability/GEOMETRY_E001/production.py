"""Authorized G32 shard entry points and independent stage inventory collection."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import math
from pathlib import Path
import shutil
import time

from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import enclose_fast_h20
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import digest_file, read, require, write
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import history_sha256
from .access import DESIGN, ROOT, permit
from .coordinates import coordinates, fixed_shards
from .ledger import Ledger
from .path_pipeline import independent_replay, sample_path, validated_score
from .prefixes import load_frozen
from .reference_binding import approved_pilot_reference, identity, verified_score_preparer


SCOPES={"sample":"G32_GENERATE","replay":"G32_INDEPENDENT_REPLAY","score":"G32_PRODUCTION_SCORE"}
STAGES={"sample":"CERTIFIED_SAMPLING","replay":"INDEPENDENT_REPLAY","score":"PRODUCTION_SCORE"}
BEFORE={"sample":(),"replay":("sample",),"score":("sample","replay")}


def study_plan(run):
    path=run/"run_plan.json"
    plan=read(path)
    design=read(DESIGN)
    require(plan["approved_G"]==32 and plan["design_sha256"]==digest_file(DESIGN)
            and plan["prefix_manifest_sha256"]==design["data"]["sha256"],"FORMAL_PLAN_OUTSIDE_APPROVAL")
    devices=plan["qualified_gpu_uuid_sha256"]
    require(len(devices)==2 and len(set(devices))==len(devices) and all(
        len(x)==64 and all(c in "0123456789abcdef" for c in x) for x in devices),"INVALID_FORMAL_DEVICE_SET")
    cohort=run/"qualification.json"
    qual=read(cohort)
    require(qual.get("execution_commit")==plan["execution_commit"],"QUALIFICATION_EXECUTION_COMMIT_MISMATCH")
    expected_reference,expected_directions=approved_pilot_reference()
    require(qual["scope"]=="DEVICE_IDENTITY_ONLY" and qual["status"]=="PASS"
            and qual["design_sha256"]==plan["design_sha256"]
            and qual["gpu_uuid_sha256"]==devices and digest_file(cohort)==plan["qualification_sha256"],
            "FORMAL_QUALIFICATION_REQUIRED")
    require(qual.get("reference_identity")==expected_reference and qual.get("direction_sha256")==expected_directions,
            "QUALIFIED_REFERENCE_OR_DIRECTION_IDENTITY_MISMATCH")
    seconds=plan["stage_device_seconds"]
    require(set(seconds)==set(STAGES) and all(set(xs)==set(devices) for xs in seconds.values())
            and all(type(v) is int and v>0 for xs in seconds.values() for v in xs.values())
            and sum(sum(xs.values()) for xs in seconds.values())<=432000, "FORMAL_TOTAL_GPU_BUDGET_EXCEEDED")
    return plan,digest_file(path)


def passing(run,phase,plan,plan_sha):
    path=run/f"{phase}_COMPLETE.json"
    r=read(path)
    cohort=read(run/"qualification.json")
    require(r["status"]=="PASS" and r["stage"]==STAGES[phase] and r["execution_commit"]==plan["execution_commit"]
            and r["run_plan_sha256"]==plan_sha and r["approved_G"]==32
            and r.get("qualification_sha256")==plan["qualification_sha256"]
            and r.get("reference_identity")==cohort["reference_identity"]
            and r.get("qualified_gpu_uuid_sha256")==plan["qualified_gpu_uuid_sha256"]
            and set(r["paths"])=={x.uid for x in coordinates(32)},"FORMAL_PARENT_RECEIPT_INCOMPLETE")
    if phase=="score":
        require(r.get("direction_sha256")==cohort["direction_sha256"],"PRODUCTION_SCORE_DIRECTION_EVIDENCE_MISMATCH")
    return r


def route_folder(run,phase,device,route):
    return run/phase/device/route


def declared_result(run,phase,device,route,sha):
    f=route_folder(run,phase,device,route)/"result.json"
    require(digest_file(f)==sha,"PREREQUISITE_PATH_CHANGED")
    return read(f)


def bind(path,value):
    if path.exists():
        require(read(path)==value,"FORMAL_RESUME_BINDING_CHANGED")
    else:
        write(path,value,durable=True)


def run_shard(args):
    approval,deadline=permit(args.approval,SCOPES[args.phase],args.execution_commit,gpu=True)
    plan,plan_sha=study_plan(args.run)
    require(approval["execution_commit"]==plan["execution_commit"] and approval["run_plan_sha256"]==plan_sha
            and approval["approved_G"]==32,"APPROVAL_NOT_BOUND_TO_FORMAL_PLAN")
    device=approval["gpu_uuid_sha256"]
    cohort=read(args.run/"qualification.json")
    require(device in plan["qualified_gpu_uuid_sha256"] and approval["driver"]==cohort["driver"],
            "DEVICE_OR_DRIVER_OUTSIDE_FORMAL_COHORT")
    allow=plan["stage_device_seconds"][args.phase][device]
    previous={name:passing(args.run,name,plan,plan_sha) for name in BEFORE[args.phase]}
    seed=(args.run/"seed.bin").read_bytes()
    require(len(seed)==32 and hashlib.sha256(seed).hexdigest()==plan["seed_sha256"],"FORMAL_SEED_MISMATCH")
    seed_commit=read(args.seed_commitment)
    require(seed_commit["seed_sha256"]==plan["seed_sha256"]
            and digest_file(args.seed_commitment)==plan["seed_commitment_sha256"],"FORMAL_SEED_COMMITMENT_MISSING")
    shard=fixed_shards(32,plan["qualified_gpu_uuid_sha256"])[device]
    directory=args.run/args.phase/device
    directory.mkdir(parents=True,exist_ok=True,mode=0o700)
    from fcntl import LOCK_EX,LOCK_NB,flock
    with (directory/"process.lock").open("ab") as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        require(not (directory/"COMPLETE.json").exists(),"SHARD_ALREADY_COMPLETE")
        if args.phase=="sample":
            reservation=directory/"initial_disk_reservation.json"
            if not reservation.exists():
                free=shutil.disk_usage(args.run).free
                require(free>=read(DESIGN)["resource_candidates"]["restricted_disk_gib"]*1024**3,
                        "FORMAL_DISK_RESERVE_UNAVAILABLE")
                write(reservation,{"run_plan_sha256":plan_sha,"free_bytes_before_sampling":free},durable=True)
            else:
                require(read(reservation)["run_plan_sha256"]==plan_sha,"FORMAL_DISK_RESERVATION_CHANGED")
        claim=directory/"time_claims.json"
        claims=read(claim) if claim.exists() else []
        reserved=sum(x["charged_seconds"] for x in claims)
        require(reserved+approval["max_seconds"]<=allow,"PER_DEVICE_STAGE_GPU_BUDGET_EXCEEDED")
        used={"authorized_seconds":approval["max_seconds"],"charged_seconds":approval["max_seconds"],
              "approval_sha256":digest_file(args.approval)}
        claims.append(used)
        write(claim,claims,durable=True)
        start=time.monotonic()
        stage_status={"stage":STAGES[args.phase],"device":device,"status":"STARTED",
                      "run_plan_sha256":plan_sha}
        write(directory/"execution_status.json",stage_status,durable=True)
        try:
            execute(args,plan,plan_sha,seed,device,directory,shard,approval,deadline,previous)
            stage_status["status"]="PASS"
        except BaseException as error:
            stage_status.update(status="STOPPED",reason=str(error) if isinstance(error,ValueError) else type(error).__name__)
            raise
        finally:
            used["elapsed_seconds"]=time.monotonic()-start
            used["charged_seconds"]=min(used["charged_seconds"],math.ceil(used["elapsed_seconds"]))
            write(claim,claims,durable=True)
            stage_status["elapsed_seconds"]=used["elapsed_seconds"]
            write(directory/"execution_status.json",stage_status,durable=True)


def execute(args,plan,plan_sha,seed,device,directory,shard,approval,deadline,previous):
    import torch
    from research.S3_parameter_realizability.PRE02_EXEC01.forward import preflight
    from research.S3_parameter_realizability.PRE02_EXEC01.kernels import cpu_logits,logprobs,prefix_logits
    from research.S3_parameter_realizability.PRE02_EXEC01.runtime import Budget,fingerprint,load_reference
    from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.score_backend import make_vjp_preparer

    design=read(DESIGN)
    public=ROOT/design["data"]["manifest"]
    require(digest_file(public)==design["data"]["sha256"],"PREREGISTERED_PREFIX_MANIFEST_MISMATCH")
    expected={r["prefix_id"]:r for r in read(public)["prefixes"]}
    _,members=load_frozen(args.e001_source)
    prompts={route:tuple(row["prefix_token_ids"]) for route,_,row in members}
    require(all(history_sha256(ids)==expected[k]["prompt_history_sha256"] for k,ids in prompts.items()),
            "PROMPT_IDENTITY_MISMATCH")
    spec,assets,_=preflight(args.e001_source,args.snapshot)
    parameter=spec["score_validation"]["parameter"]
    budget=Budget(approval,deadline)
    model,weights=load_reference(args.snapshot,spec["reference"],parameter,budget)
    cohort=read(args.run/"qualification.json")
    actual_reference=identity(assets,weights)
    write(directory/"reference_identity.json",actual_reference,durable=True)
    require(actual_reference==cohort["reference_identity"],"FORMAL_QUALIFIED_REFERENCE_MISMATCH")
    require(all(len(ids)+1023<=model.config.max_position_embeddings for ids in prompts.values()),"MODEL_CONTEXT_LIMIT")
    binding={"execution_commit":args.execution_commit,"run_plan_sha256":plan_sha,
             "qualification_sha256":plan["qualification_sha256"],"reference_identity":actual_reference,
             "device":device,"seed_sha256":plan["seed_sha256"],"namespace":design["data"]["namespace"]}
    bind(directory/"binding.json",binding)
    outputs={}
    counts=Counter()
    phase_seconds=Counter()

    def forward(history):
        budget()
        counts["model_forwards"]+=1
        source=torch.tensor([history],dtype=torch.long,device=budget.device)
        with torch.inference_mode():
            raw=prefix_logits(model,source)
            return cpu_logits(raw).tobytes(),logprobs(raw)

    if args.phase=="score":
        offsets,projection_checks=[],[]
        final_offsets={}
        prepared=make_vjp_preparer(model,spec["score_validation"],budget.device,budget,final_offsets,
                                    projection_checks,phase_seconds,0,offsets,counts)
        prepare=verified_score_preparer(prepared,cohort["direction_sha256"],report=directory/"direction_binding.json")

        def counted_prepare(*items):
            counts["ad_primals"]+=1
            original=prepare(*items)

            def reverse():
                counts["pullbacks"]+=1
                return original.pullback_all_directions()
            return replace(original,pullback_all_directions=reverse)

    for coord in shard:
        budget()
        route=coord.uid
        place=route_folder(args.run,args.phase,device,route)
        place.mkdir(mode=0o700,exist_ok=True)
        file=place/"result.json"
        seal=place/"result_sha256.json"
        route_binding=binding | {"prefix_sha256":expected[coord.prefix]["prompt_history_sha256"],
                                 "batch":coord.batch,"index":coord.index}
        bind(place/"route_binding.json",route_binding)
        if file.exists():
            h=digest_file(file)
            require(seal.exists() and read(seal)["sha256"]==h,"UNSEALED_PREVIOUS_PATH_RESULT")
            outputs[route]=h
            continue
        def capture(i,raw,failure=True):
            if failure or (coord.index in (0,31) and i in audit_positions):
                (place/f"{i:04}.{'failure' if failure else 'replayed'}.f32").write_bytes(raw)
        audit_positions=set()
        start=time.perf_counter()
        if args.phase=="sample":
            with Ledger(place/"journal.sqlite",route_binding,prompts[coord.prefix],seed) as ledger:
                result=sample_path(ledger,forward,lambda raw:enclose_fast_h20(raw,budget.device),budget,
                                   approval["max_path_forward_attempts"],capture)
        else:
            sample=declared_result(args.run,"sample",device,route,previous["sample"]["paths"][route])
            T=len(sample["continuation"])
            audit_positions={0,(T-1)//2,T-1}
            if args.phase=="replay":
                result=independent_replay(route,route_binding,sample,seed,forward,budget,capture,workers=2,limit=4)
            else:
                replay=declared_result(args.run,"replay",device,route,previous["replay"]["paths"][route])
                final_offsets[route]=T-1
                score=validated_score(route,sample,replay,counted_prepare)
                result=score
        n=len(result["positions"]) if "positions" in result else result["positions_verified"]
        result["path_wall_seconds"]=time.perf_counter()-start
        result["max_context_tokens"]=len(prompts[coord.prefix])+n-1
        result["shard_peak_reserved_bytes_through_path"]=torch.cuda.max_memory_reserved(budget.device)
        write(file,result,durable=True)
        outputs[route]=digest_file(file)
        write(seal,{"sha256":outputs[route]},durable=True)
    budget()
    require(fingerprint(model,parameter)==weights["device_fp32_before"],"FORMAL_GPU_WEIGHTS_CHANGED")
    write(directory/"COMPLETE.json",{"status":"PASS","execution_commit":args.execution_commit,
          "run_plan_sha256":plan_sha,"device":device,"stage":STAGES[args.phase],"paths":outputs,
          "qualification_sha256":plan["qualification_sha256"],"inputs":assets,"reference_identity":actual_reference,
          "direction_sha256":prepared[1] if args.phase=="score" else None,"counts":dict(counts),
          "phase_seconds":dict(phase_seconds),
          "projection_checks":projection_checks if args.phase=="score" else None,
          "resource":budget.snapshot()},durable=True)


def collect(run,phase):
    plan,plan_sha=study_plan(run)
    cohort=read(run/"qualification.json")
    aggregated={}
    tokens=0
    for dev,shard in fixed_shards(32,plan["qualified_gpu_uuid_sha256"]).items():
        root=run/phase/dev
        part=read(root/"COMPLETE.json")
        require(part["status"]=="PASS" and part["execution_commit"]==plan["execution_commit"]
                and part["run_plan_sha256"]==plan_sha and part["stage"]==STAGES[phase] and part["device"]==dev
                and part.get("qualification_sha256")==plan["qualification_sha256"]
                and part.get("reference_identity")==cohort["reference_identity"]
                and set(part["paths"])=={c.uid for c in shard},"DEVICE_SHARD_INCOMPLETE")
        if phase=="score":
            require(part.get("direction_sha256")==cohort["direction_sha256"],"PRODUCTION_SCORE_DIRECTION_EVIDENCE_MISMATCH")
        for route,h in part["paths"].items():
            row=declared_result(run,phase,dev,route,h)
            if phase=="score":
                require(len(row["score"])==64 and len(row["position_ledger"])==row["positions_verified"],
                        "PRODUCTION_SCORE_INCOMPLETE")
                tokens+=row["positions_verified"]
            else:
                tokens+=len(row["positions"])
        aggregated.update(part["paths"])
    require(len(aggregated)==768 and 768<=tokens<=786432,"FORMAL_GLOBAL_DENOMINATOR_MISMATCH")
    for prior in BEFORE[phase]:
        require(passing(run,prior,plan,plan_sha)["tokens"]==tokens,"FORMAL_PAIRED_TOKEN_DENOMINATOR_MISMATCH")
    write(run/f"{phase}_COMPLETE.json",{"status":"PASS","stage":STAGES[phase],"execution_commit":plan["execution_commit"],
          "run_plan_sha256":plan_sha,"approved_G":32,"tokens":tokens,"paths":aggregated,
          "qualification_sha256":plan["qualification_sha256"],"qualified_gpu_uuid_sha256":plan["qualified_gpu_uuid_sha256"],
          "reference_identity":cohort["reference_identity"],
          "direction_sha256":cohort["direction_sha256"] if phase=="score" else None},durable=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    shard=sub.add_parser("shard")
    merge=sub.add_parser("collect")
    for item in (shard,merge):
        item.add_argument("phase",choices=tuple(SCOPES))
        item.add_argument("--run",type=Path,required=True)
    for key in ("approval","e001-source","snapshot","seed-commitment"):
        shard.add_argument("--"+key,type=Path,required=True)
    shard.add_argument("--execution-commit",required=True)
    args=parser.parse_args()
    if args.action=="shard":
        run_shard(args)
    else:
        collect(args.run,args.phase)
