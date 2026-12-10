"""Compare two score-only causal forwards, then conditionally collect fixed-bank scores."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import DynamicCache

from vpr.sampling import FrozenReference

from .inputs import prepare, public_keys

GIB = 1024**3
PARAMETER = "model.layers.27.self_attn.o_proj.weight"


def write(output, name, value):
    dest = output/name
    temp = dest.with_suffix(dest.suffix+".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(dest)


def ids(record, device):
    seq = record["prompt_ids"]+record["suffix_ids"]
    return torch.tensor([seq], device=device, dtype=torch.long)


def forward_kwargs(source):
    pos = torch.arange(source.shape[1], device=source.device)
    return {"attention_mask":torch.ones_like(source), "position_ids":pos[None, :], "cache_position":pos}


def chosen_logp(logits, labels):
    return F.log_softmax(logits.float(), dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def full_logp(model, sequence, T, supplied_weights=None):
    # The position before each observed suffix token supplies its probability.
    inputs = sequence[:, :-1]
    kw = forward_kwargs(inputs) | {"logits_to_keep":T, "use_cache":False}
    if supplied_weights is None:
        logits = model(inputs, **kw).logits
    else:
        logits = torch.func.functional_call(model, {PARAMETER:supplied_weights.to(torch.bfloat16)},
                                            (inputs,), kw, strict=False).logits
    return chosen_logp(logits, sequence[:, -T:])[0]


def cached_logp(model, sequence, T):
    device = sequence.device
    prefix = sequence.shape[1]-T
    cache = DynamicCache(config=model.config)
    out = []
    for i in range(T):
        pos = prefix+i-1
        x = sequence[:, :prefix] if i==0 else sequence[:, pos:pos+1]
        coords = torch.arange(prefix, device=device) if i==0 else torch.tensor([pos], device=device)
        y = model(x, attention_mask=torch.ones_like(sequence[:, :pos+1]),
                  position_ids=coords[None, :], cache_position=coords,
                  past_key_values=cache, use_cache=True, logits_to_keep=1)
        out.append(chosen_logp(y.logits, sequence[:,pos+1:pos+2]).reshape(()))
        cache = y.past_key_values
    return torch.stack(out)


def summarize_path(full, cached):
    delta = (full - cached).double().detach().cpu().numpy()
    vector = np.abs(delta)
    error = abs(float(full.sum(dtype=torch.float32))-float(cached.sum(dtype=torch.float32)))
    bound = 0.05+0.002*len(delta)
    if not np.isfinite(delta).all() or not math.isfinite(error):
        raise FloatingPointError("Nonfinite replay log-probability")
    return {"max_token_abs_nat":float(vector.max()), "token_abs_error_nat":vector.tolist(),
            "path_abs_nat":error, "path_limit_nat":bound,
            "teacher_forced_path_logprob":float(full.sum(dtype=torch.float32)),
            "cache_path_logprob":float(cached.sum(dtype=torch.float32)),
            "token_pass":bool(vector.max()<=0.02), "path_pass":bool(error<=bound)}


def check_budget(device, started):
    if time.monotonic()-started>=1200:
        raise RuntimeError("Authorized GPU window exhausted")
    available, _ = torch.cuda.mem_get_info(device)
    if available < 4*GIB:
        raise RuntimeError("Shared card available memory fell below 4 GiB; stopped")
    if torch.cuda.max_memory_reserved(device)>24*GIB:
        raise RuntimeError("GPU allocator peak exceeded 24 GiB")


def replay_gate(model, sentinel, device, started, output):
    items = []
    for item in sentinel:
        check_budget(device, started)
        seq = ids(item, device)
        T = len(item["suffix_ids"])
        with torch.inference_mode():
            tf = full_logp(model, seq, T)
            kv = cached_logp(model, seq, T)
            summary = summarize_path(tf, kv)
        items.append(public_keys(item) | summary)
        print(f"Replay sentinel {len(items)}/8: T={T}, max={summary['max_token_abs_nat']:.6g}, "
              f"path={summary['path_abs_nat']:.6g}", flush=True)
        write(output, "replay_progress.json", items)
    vector = np.concatenate([r["token_abs_error_nat"] for r in items])
    p99 = float(np.quantile(vector,0.99))
    passed = p99<=0.01 and all(x["token_pass"] and x["path_pass"] for x in items)
    report = {"status":"PASS" if passed else "FAIL", "sentinels":items, "p99_token_abs_nat":p99,
              "max_token_abs_nat":float(vector.max()), "token_count":len(vector),
              "p99_limit_nat":0.01, "token_limit_nat":0.02, "path_limit_rule":"0.05+0.002*T"}
    write(output, "replay_gate.json", report)
    (output / "replay_progress.json").unlink()
    return passed


def path_score(model, seq, T, weight, U, V):
    def target(value):
        return full_logp(model,seq,T,supplied_weights=value).sum(dtype=torch.float32)
    point = weight.detach().to(torch.float32).requires_grad_(True)
    logp = target(point)
    grad, = torch.autograd.grad(logp,point)
    # Contract using the canonical factors with FP64 accumulation.
    gradient = grad.detach().cpu().double().numpy()
    vector = np.sum(U*(gradient @ V), axis=0)
    if not np.isfinite(vector).all() or not np.isfinite(float(logp.detach())):
        raise FloatingPointError("Nonfinite score or path log-probability")
    return float(logp.detach()), vector, target, point.detach()


def row_key(item):
    return item["dataset"],item["question_sha256"],item["prefix"],item["batch"],item["rollout"]


def score_gate(model, sentinel, device, started, output, bank):
    weight = model.get_parameter(PARAMETER)
    U,V = bank
    scores = {}
    checks = []
    for item in sentinel:
        check_budget(device, started)
        T = len(item["suffix_ids"])
        seq = ids(item,device)
        logp, vector, target, point = path_score(model, seq, T, weight, U, V)
        scores[row_key(item)] = public_keys(item) | {"path_logprob":logp,"score":vector.tolist()}
        for i in (0,15):
            tangent = torch.as_tensor(np.outer(U[:,i],V[:,i]),dtype=torch.float32,device=device)
            # Forward AD through the same conditional sequence model used by VJP.
            _, observed = torch.func.jvp(target,(point,),(tangent,))
            jvp,vjp = float(observed),float(vector[i])
            tolerance = 1e-4+0.03*max(abs(jvp),abs(vjp))
            err = abs(jvp-vjp)
            checks.append(public_keys(item) | {"direction_one_based":i+1,"jvp":jvp,"vjp":vjp,
                                               "absolute_error":err,"tolerance":tolerance,
                                               "pass":math.isfinite(err) and err<=tolerance})
            write(output,"ad_progress.json",checks)
    passed = all(x["pass"] for x in checks)
    write(output,"ad_gate.json",{"status":"PASS" if passed else "FAIL","checks":checks,
                                "finite_difference":"NOT_AUTHORIZED_NOT_RUN"})
    (output/"ad_progress.json").unlink()
    return scores if passed else None


def collect(model, records, scores, device, started, output, bank):
    weight = model.get_parameter(PARAMETER)
    U,V = bank
    for item in records:
        key = row_key(item)
        if key not in scores:
            check_budget(device,started)
            seq = ids(item,device)
            path,vector,_,_ = path_score(model,seq,len(item["suffix_ids"]),weight,U,V)
            scores[key] = public_keys(item) | {"path_logprob":path,"score":vector.tolist()}
            if len(scores)%8==0:
                write(output,"scores_progress.json",list(scores.values()))
                print(f"Collected {len(scores)}/192 fixed-path scores",flush=True)
    write(output,"scores.json",[scores[row_key(item)] for item in records])
    (output/"scores_progress.json").unlink(missing_ok=True)
    return len(scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("source","snapshot","output"):
        p.add_argument(f"--{flag}",required=True,type=Path)
    p.add_argument("--execution-commit",required=True)
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()
    output = args.output
    started = time.monotonic()
    output.mkdir(exist_ok=False)
    state = {"execution_commit":args.execution_commit,"generated_requests":0,
             "training_steps":0,"finite_difference":"NOT_AUTHORIZED_NOT_RUN",
             "replay_gate":"NOT_RUN","ad_gate":"NOT_RUN","scores":0,"score_status":"NOT_RUN"}
    device = None
    try:
        model_cfg,records,sentinels,bank,metadata = prepare(args.source,args.snapshot)
        write(output,"inputs.json",metadata)
        if args.preflight_only:
            state["status"]="CPU_PREFLIGHT_PASS"
            return
        if torch.cuda.device_count()!=1:
            raise RuntimeError("Exactly one authorized visible CUDA device is required")
        device = torch.device("cuda:0")
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        if "H20" not in torch.cuda.get_device_name(device) or torch.cuda.mem_get_info(device)[0]<32*GIB:
            raise RuntimeError("Selected device is not a shared H20 with at least 32 GiB free")
        torch.cuda.set_per_process_memory_fraction(min(1.0,24*GIB/total_bytes),device)
        write(output,"runtime.json",{"device":torch.cuda.get_device_name(device),"visible_gpu_count":1,
                                     "physical_gpu_index":os.environ["VPR_GPU_INDEX"],
                                     "cuda_visible_devices":os.environ["CUDA_VISIBLE_DEVICES"],
                                     "initial_free_bytes":torch.cuda.mem_get_info(device)[0],
                                     "total_bytes":total_bytes,"allocator_limit_bytes":24*GIB,
                                     "transformers":transformers.__version__,"torch":str(torch.__version__),
                                     "torch_cuda":torch.version.cuda,"numpy":np.__version__})
        reference = FrozenReference(model_cfg,device,verified_local_snapshot=args.snapshot)
        model = reference.model
        if model.get_parameter(PARAMETER).shape != (1536,1536):
            raise ValueError("Frozen projection layer shape mismatch")
        if model.config.use_sliding_window:
            raise ValueError("Sliding-window condition differs from the replay implementation")
        write(output,"kernel.json",{"attention_implementation":model.config._attn_implementation,
                                    "dtype":str(model.dtype),"cache":"DynamicCache",
                                    "matmul_allow_tf32":torch.backends.cuda.matmul.allow_tf32})
        passed = replay_gate(model,sentinels,device,started,output)
        state["replay_gate"] = "PASS" if passed else "FAIL"
        if not passed:
            state["status"] = "STOPPED_REPLAY_GATE_FAILED"
            return
        scores = score_gate(model,sentinels,device,started,output,bank)
        state["ad_gate"] = "PASS" if scores is not None else "FAIL"
        if scores is None:
            state["status"] = "STOPPED_AD_GATE_FAILED"
            return
        state["scores"] = collect(model,records,scores,device,started,output,bank)
        state["score_status"] = "COMPLETE"
        state["status"] = "COMPLETE"
    except Exception as exc:
        state["status"] = "EXECUTION_ERROR"
        state["error_type"] = type(exc).__name__
        raise
    finally:
        state["elapsed_seconds"] = time.monotonic()-started
        if device is not None:
            state["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            state["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        write(output,"execution.json",state)
        print("Final status:",state["status"],flush=True)


if __name__=="__main__":
    main()
