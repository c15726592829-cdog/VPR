"""Run EXEC02 probes, then conditionally run all frozen canonical Score/FD items."""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

from research.S3_parameter_realizability.PRE02_EXEC01.forward import perf_io, preflight
from research.S3_parameter_realizability.PRE02_EXEC01.inputs import ROOT, check, digest, read, write
from research.S3_parameter_realizability.PRE02_EXEC01.kernels import (
    coordinates, cpu_logits, logprobs, offsets, prefix_logits, probe_metrics,
)
from research.S3_parameter_realizability.PRE02_EXEC01.runtime import (
    Budget, ResourceStop, fingerprint, load_reference, tensor_sha,
)

DESIGN = Path(__file__).with_name("design.json")
OLD = ROOT/"validation/RQ03_S3_PRE02_EXEC01"


def directions_for(spec, device):
    bank=np.load(ROOT/spec["direction_bank"],allow_pickle=False)
    check(bank.shape==(2,1536,64) and bank.dtype==np.dtype("<f8"), "Frozen directions format")
    return {i:torch.from_numpy(np.outer(bank[0,:,i-1],bank[1,:,i-1]).astype("<f4")).to(device)
            for i in spec["directions_one_based"]}


def make_sequence(record, device):
    return torch.tensor([record["prompt"]+record["suffix"]],device=device,dtype=torch.long)


def functional_logits(model, name, source):
    check(source.shape[0]==1 and source.shape[1]>=1, "Canonical exact sequence shape")
    kwargs=coordinates(source)|{"logits_to_keep":1,"use_cache":False}
    def evaluate(weight):
        check(weight.dtype==torch.float32, "Functional parameter must remain FP32")
        return torch.func.functional_call(model,{name:weight},(source,),kwargs,strict=False).logits[0,-1]
    return evaluate


def raw_sha(vector):
    import hashlib
    return hashlib.sha256(cpu_logits(vector).tobytes()).hexdigest()


def restricted_probe(model,name,base,directions,record,offset,budget):
    budget()
    seq=make_sequence(record,budget.device)
    P,T=len(record["prompt"]),len(record["suffix"])
    n=P+offset
    target=record["suffix"][offset]
    source=seq[:,:n]
    check(source.shape==(1,n), "Wrong predicted history")
    function=functional_logits(model,name,source)
    with torch.inference_mode():
        first=prefix_logits(model,source)
        values={"no_grad_first":first, "no_grad_repeat":prefix_logits(model,source)}
        changed=seq.clone()
        changed[:,n:]=15
        check(torch.equal(source,changed[:,:n]),"Future-tail control changed the history")
        values["future_tail_control"]=prefix_logits(model,changed[:,:n])
    with torch.enable_grad():
        enabled=function(base.detach().requires_grad_(True))
        values["autograd_functional_forward"]=enabled.detach()
        del enabled
        primal, pullback=torch.func.vjp(function,base)
        values["vjp_primal"]=primal.detach()
        del pullback,primal
        for index,direction in directions.items():
            primal,tangent=torch.func.jvp(function,(base,),(direction,))
            check(bool(torch.isfinite(tangent).all()), "Nonfinite JVP probe")
            values[f"jvp_primal_{index}"]=primal.detach()
            del primal,tangent
    expected=read(OLD/"round1"/f"{record['path_id']}.json")["modes"]["uncached_prefix"]["logit_row_sha256"][offset]
    comparisons = {mode:{"sha256":raw_sha(logits), **probe_metrics(first,logits,target)}
                   for mode,logits in values.items()}
    ok=all(row["sha256"]==expected for row in comparisons.values())
    return {"path":record["path_id"],"offset":offset,"prefix_length":n,"generated_length":T,
            "finish_reason":record["finish_reason"],"historical_sha256":expected,
            "primal_comparisons":comparisons,"passed":ok}


def target_function(model,name,source,label):
    function=functional_logits(model,name,source)
    def evaluate(weight):
        return logprobs(function(weight))[label]
    return evaluate


def autodiff_path(model,name,base,directions,record,budget):
    seq=make_sequence(record,budget.device)
    P=len(record["prompt"])
    rows=[]
    basis=[d.double() for d in directions.values()]
    old=read(OLD/"round1"/f"{record['path_id']}.json")["modes"]["uncached_prefix"]["token_logp"]
    for i,label in enumerate(record["suffix"]):
        budget()
        func=target_function(model,name,seq[:,:P+i],label)
        t=time.perf_counter()
        primal,pullback=torch.func.vjp(func,base)
        grad,=pullback(torch.ones_like(primal))
        vector=grad.double()
        vjps=[float((vector*d).sum()) for d in basis]
        vjp_primal=float(primal)
        del pullback,grad,vector
        back=time.perf_counter()-t
        jvps,primals,seconds=[],[],[]
        for direction in directions.values():
            budget()
            t=time.perf_counter()
            a,b=torch.func.jvp(func,(base,),(direction,))
            jvps.append(float(b)); primals.append(float(a))
            seconds.append(time.perf_counter()-t)
        check(all(math.isfinite(x) for x in [vjp_primal,*vjps,*jvps,*primals]),"Nonfinite Score")
        rows.append({"offset":i,"history_length":P+i,"vjp":vjps,"jvp":jvps,
                     "vjp_logp":vjp_primal,"jvp_logp":primals,"reference_logp":old[i],
                     "vjp_wall":back,"jvp_wall":seconds})
        if (i+1)%64==0 or i+1==len(record["suffix"]):
            print(f"AD path={record['path_id']} positions={i+1}/{len(record['suffix'])}",flush=True)
    return {"path":record["path_id"],"directions":list(directions),"positions":rows}


def path_logp(model,name,weight,record,seq,budget):
    P=len(record["prompt"])
    values=[]
    for i,label in enumerate(record["suffix"]):
        if i%16==0:
            budget()
        func=target_function(model,name,seq[:,:P+i],label)
        values.append(float(func(weight)))
    check(all(math.isfinite(x) for x in values),"Nonfinite FD path probability")
    return math.fsum(values)


def finite_pair(model,name,base,direction,record,h,budget):
    budget()
    time0=time.perf_counter()
    seq=make_sequence(record,budget.device)
    plus,minus=base+h*direction,base-h*direction
    compare=(plus.double()-minus.double())/(2*h)-direction.double()
    error=float(torch.linalg.vector_norm(compare)/torch.linalg.vector_norm(direction.double()))
    pcount=int((plus!=base).sum()); mcount=int((minus!=base).sum())
    plus_sha,minus_sha=tensor_sha(plus),tensor_sha(minus)
    fwd=time.perf_counter()
    with torch.no_grad():
        p=path_logp(model,name,plus,record,seq,budget)
        m=path_logp(model,name,minus,record,seq,budget)
    return {"h":h,"plus_logp":p,"minus_logp":m,"center_slope":(p-m)/(2*h),
            "positive_changed":pcount,"negative_changed":mcount,"center_relative_error":error,
            "plus_sha256":plus_sha,"minus_sha256":minus_sha,"restored_parameter_sha256":tensor_sha(model.get_parameter(name)),
            "calls":2*len(record["suffix"]),"forward_seconds":time.perf_counter()-fwd,
            "seconds":time.perf_counter()-time0}


def run(args):
    started=time.monotonic()
    stage=read(DESIGN)
    approval=stage["approval"]
    check(approval["approval"]=="APPROVED" and approval["gpu_count"]==1,"Resource envelope not approved")
    out=args.output
    out.mkdir(exist_ok=False)
    state={"baseline":stage["baseline"],"protocol_commit":args.protocol_commit,"execution_commit":args.execution_commit,
           "design_sha256":digest(DESIGN),"status":"STARTED","phase":"assets",
           "old_exec01":"STOPPED_REFERENCE_KERNEL_GATE_FAILED","batch_equivalence":"BATCH_EQUIVALENCE_FAILED",
           "reference_gate":"NOT_RUN","planned_probe_positions":18,"probe_positions":0,
           "score_status":"NOT_RUN","planned_ad_positions":624,"ad_positions":0,
           "planned_fd_pairs":144,"fd_pairs":0,"fd_forwards_completed":0,
           "new_generation_requests":0,"training_steps":0,"persistent_parameter_updates":0,"fisher":"NOT_RUN"}
    budget=None
    model=None
    weights=None
    try:
        spec,assets,ordered=preflight(args.source,args.snapshot)
        write(out/"validated_inputs.json",assets)
        rows={r["path_id"]:r for r in ordered}
        score=spec["score_validation"]
        check(score["path_ids"]==stage["score_paths"] and score["directions_one_based"]==stage["score_directions_one_based"],
              "Original Score design mismatch")
        name=score["parameter"]
        budget=Budget(approval,args.deadline)
        state["phase"]="reference"
        model,weights=load_reference(args.snapshot,spec["reference"],name,budget)
        expected=read(OLD/"reference_weight_manifest.json")["rounds"][0]
        check(weights["promoted_fp32"]==expected["promoted_fp32"] and weights["bf16_source"]==expected["bf16_source"],
              "Base weights differ from EXEC01")
        base=model.get_parameter(name).detach()
        base_hash=tensor_sha(base)
        ds=directions_for(score,budget.device)
        weights["direction_sha256"]={str(i):tensor_sha(d) for i,d in ds.items()}
        write(out/"reference_weight_manifest.json",weights)
        probes=[]
        print("EXEC02 reference loaded; beginning 18 canonical/AD primal probes",flush=True)
        for key in stage["probe_paths"]:
            record=rows[key]
            for i in offsets(len(record["suffix"])):
                probes.append(restricted_probe(model,name,base,ds,record,i,budget))
                state["probe_positions"]=len(probes)
                write(out/"restricted_reference.json",probes)
                print(f"probe {len(probes)}/18 {key} offset={i} passed={probes[-1]['passed']}",flush=True)
        check(tensor_sha(base)==base_hash,"Target mutated during reference probes")
        state["reference_gate"]="PASS" if len(probes)==18 and all(p["passed"] for p in probes) else "FAIL"
        write(out/"progress.json",state)
        if state["reference_gate"]!="PASS":
            state["status"]="RESTRICTED_REFERENCE_GATE_FAILED"
            return

        state["phase"]="score_autodiff"
        state["score_status"]="RUNNING"
        for key in score["path_ids"]:
            result=autodiff_path(model,name,base,ds,rows[key],budget)
            write(out/f"{key}.ad.json",result)
            state["ad_positions"]+=len(result["positions"])
            write(out/"progress.json",state)
        state["phase"]="score_finite_difference"
        for key in score["path_ids"]:
            for index,direction in ds.items():
                for tick,h in enumerate(score["fd_step_sizes"],3):
                    row=finite_pair(model,name,base,direction,rows[key],h,budget)
                    write(out/f"{key}.D{index}.h{tick}.fd.json",row)
                    check(row["restored_parameter_sha256"]==base_hash,"Parameter changed after functional pair")
                    state["fd_pairs"]+=1
                    state["fd_forwards_completed"]+=row["calls"]
                    write(out/"progress.json",state)
                    print(f"FD pair {state['fd_pairs']}/144 {key} dir={index} h=2^-{tick} seconds={row['seconds']:.3f}",flush=True)
        check((state["ad_positions"],state["fd_pairs"],state["fd_forwards_completed"])==(624,144,44928),
              "Frozen Score workload did not finish")
        state.update(status="SCORE_EXECUTED_AWAITING_NUMERICAL_GATE",score_status="EXECUTED_PENDING_AUDIT")
    except ResourceStop as ex:
        state.update(status="RESOURCE_BLOCKED", stop_reason=str(ex))
    except torch.cuda.OutOfMemoryError:
        state.update(status="RESOURCE_BLOCKED",stop_reason="CUDA_ALLOCATOR_OOM")
    except Exception as ex:
        state.update(status="EXECUTION_BLOCKED", error_type=type(ex).__name__)
        raise
    finally:
        if model is not None and weights is not None:
            weights["device_fp32_after"]=fingerprint(model,name)
            state["weights_unchanged"]=weights["device_fp32_after"]==weights["device_fp32_before"]
            write(out/"reference_weight_manifest.json",weights)
            if not state["weights_unchanged"]:
                if state["score_status"]=="NOT_RUN":
                    state.update(status="RESTRICTED_REFERENCE_GATE_FAILED",reference_gate="FAIL")
                else:
                    state.update(status="STOPPED_SCORE_GATE_FAILED",score_status="FAIL")
        state["wall_seconds"]=time.monotonic()-started
        state["io"]=perf_io()
        if budget:
            state["resource"]=budget.snapshot()
        write(out/"execution_status.json",state)
        print(state["status"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","snapshot","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("protocol-commit","execution-commit"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--deadline",type=float,required=True)
    run(p.parse_args())


if __name__=="__main__":
    main()
