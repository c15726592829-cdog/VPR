"""One child per H20, weights read-only, batch identities never reused."""
import os
import sys
import time

from e003 import (MODELS, OLD, P, PUBLIC, PRIVATE, GIB, check, encode, file_sha, now, obj,
                  save, schedule, sha, stream)
from worker import decode


def run(phase,slot,main,small):
    t=time.monotonic()
    import torch
    from transformers import AutoModelForCausalLM
    import gc
    dev=torch.device("cuda:0")
    info=obj(PUBLIC/f"{phase}_devices.json")["chosen"][slot]
    prop=torch.cuda.get_device_properties(dev)
    check("H20" in prop.name and torch.cuda.device_count()==1 and
          os.environ["CUDA_VISIBLE_DEVICES"]==str(info["index"]), "device")
    if hasattr(prop,"uuid"):
        uid=str(prop.uuid).removeprefix("GPU-")
        check(sha(("GPU-"+uid).encode())[:20]==info["fingerprint"],"CUDA UUID")
    torch.cuda.set_per_process_memory_fraction(P["allocator_gib"]*GIB/prop.total_memory,dev)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    prompts=obj(PRIVATE/"inputs.json")
    ledger=[]
    for name,folder in zip(MODELS,(main,small)):
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,
            dtype=torch.bfloat16,attn_implementation="sdpa").to(dev).eval()
        model.requires_grad_(False)
        check(model.config._attn_implementation=="sdpa" and model.dtype==torch.bfloat16, "kernel")
        check(model.generation_config.eos_token_id==OLD["eos"] and
              model.generation_config.pad_token_id==OLD["pad"], "stopping")
        with torch.inference_mode():
            for key,group,r,a in schedule(prompts,phase,slot,name):
                path=PRIVATE/(key+".json")
                ticket=PRIVATE/(key+".request")
                check(not path.exists() and not ticket.exists(),"duplicate request")
                xs=[row["inputs"][a//2] for row in group]
                rng=stream(key)
                save(ticket, dict(key=key, ids=[row["id"] for row in group],seed=rng,
                                  prompts_sha256=sha(encode(xs).encode()),utc=now()))
                torch.cuda.synchronize()
                b=time.monotonic()
                ys,steps,width=decode(model,xs,P["temperature"][a],rng,torch,dev)
                sec=time.monotonic()-b
                check(len(ys)==64 and max(map(len,ys))==steps<=1024,"denominator")
                save(path,ys)
                receipt=dict(key=key,model=name,slot=slot,r=r,a=a,seed=rng,
                       sha256=file_sha(path),request_sha256=file_sha(ticket),
                       n=len(ys),input=sum(map(len,xs)),out=sum(map(len,ys)),seconds=sec,
                       width=width,steps=steps,utc=now(),allocated=torch.cuda.max_memory_allocated(),
                       reserved=torch.cuda.max_memory_reserved(),since_load=time.monotonic()-start)
                save(PRIVATE/(key+".receipt"),receipt)
                ledger.append(receipt)
                print(key,receipt["out"],round(sec,3),now(),flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    check(len(ledger)==32,"worker incomplete")
    save(PUBLIC/f"{phase}_worker{slot}.json",dict(fingerprint=info["fingerprint"],
         slot=slot,phase=phase,ledger=ledger,wall_s=time.monotonic()-t,utc=now(),
         torch=torch.__version__,cuda=torch.version.cuda,tf32=torch.backends.cuda.matmul.allow_tf32))


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
