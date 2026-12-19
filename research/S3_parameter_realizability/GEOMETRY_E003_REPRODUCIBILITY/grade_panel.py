"""Grade a whole panel, commit AB forecasts, never condition sampling on labels."""
from concurrent.futures import ProcessPoolExecutor
import sys
import time

from e003 import (PUBLIC, PRIVATE, P, OLD, MODELS, check, encode, file_sha, load_table, now, obj,
                  predictions, save, schedule, seal, sha, stream)
from label import grade


def run(phase,model):
    from transformers import AutoTokenizer
    t=time.monotonic()
    check(obj(PUBLIC/f"{phase}_resources.json")["success"],"incomplete GPU stage")
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    keys=obj(PRIVATE/"keys.json")
    items=obj(PUBLIC/"roster.json")
    prompts=obj(PRIVATE/"inputs.json")
    public, decoded, tasks=[],[],[]
    for slot in range(4):
        ledger={x["key"]:x for x in obj(PUBLIC/f"{phase}_worker{slot}.json")["ledger"]}
        for name in MODELS:
            for k,group,r,a in schedule(prompts,phase,slot,name):
                stamp=ledger[k]
                path=PRIVATE/(k+".json")
                ticket=PRIVATE/(k+".request")
                check(file_sha(path)==stamp["sha256"] and file_sha(ticket)==stamp["request_sha256"]
                      and stamp==obj(PRIVATE/(k+".receipt")),"ledger")
                req=obj(ticket)
                check(req["ids"]==[i["id"] for i in group] and req["seed"]==stamp["seed"]==stream(k)
                      and sha(encode([i["inputs"][a//2] for i in group]).encode())==req["prompts_sha256"],
                      "input binding")
                for pos,(q,y) in enumerate(zip(group,obj(path),strict=True)):
                    check(0<len(y)<=1024 and not set(y[:-1]).intersection(OLD["eos"]),"early stop")
                    eos=y[-1] in OLD["eos"]
                    text=tok.decode(y[:-1] if eos else y,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                    tasks.append((q["ds"],text,keys[q["id"]]))
                    decoded.append(dict(batch=k,pos=pos,text=text))
                    public.append({"ds":q["ds"],"id":q["id"],"model":name,"r":r,"a":a,"slot":slot,
                              "batch":k,"pos":pos,"in":len(q["inputs"][a//2]),"out":len(y),
                              "stop":"eos" if eos else "length","token_sha256":sha(encode(y).encode())})
    check(len(public)==8192,"path count")
    save(PRIVATE/f"decoded_{phase}.json",decoded)
    with ProcessPoolExecutor(max_workers=P["verification_processes"]) as pool:
        for row,labels in zip(public,pool.map(grade,tasks,chunksize=8),strict=True):
            row.update(labels)
    tables={n:load_table(public,items,phase,n) for n in MODELS}
    save(PUBLIC/f"{phase}.json",public)
    if phase=="AB":
        save(PUBLIC/"predictions.json",{n:predictions(v,items) for n,v in tables.items()})
        save(PUBLIC/"commitment.json",seal())
    print(phase,"graded",len(public),round(time.monotonic()-t,3),now(),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
