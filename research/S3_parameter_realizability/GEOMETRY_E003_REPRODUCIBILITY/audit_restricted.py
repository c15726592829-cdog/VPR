"""Server-only read-only audit of both panels. Exports hashes and counts, never text."""
from pathlib import Path
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

from experiments.CAL01.verifier import verify_candidate
from vpr.verification import verify_answer


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):
            h.update(b)
    return h.hexdigest()


def data_sha(x):
    return hashlib.sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def dual(args):
    ds,text,truth,row=args
    for lab,call in (("v0",verify_answer),("v1",verify_candidate)):
        got=call(ds,text,truth)
        need(row[lab]==int(got.correct) and row[lab+"_status"]==got.verification_status,"label audit")
    return True


def verify(main,small):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(main,local_files_only=True)
    public,restricted=Path("export"),Path("restricted")
    pre=load(public/"preflight.json")
    model_hashes={}
    for name,root in (("main",Path(main)),("small",Path(small))):
        model_hashes[name]={k:digest(root/k) for k in pre["model_sha256"][name]}
    need(model_hashes==pre["model_sha256"],"post-run assets")
    for stem in ("inputs","keys"):
        need(digest(restricted/f"{stem}.json")==pre[stem],stem)
    questions={q["id"]:q for q in load(restricted/"inputs.json")}
    gold=load(restricted/"keys.json")
    slots=set()
    replay=[]
    checks=Counter()
    total=0
    labels={}
    for phase in ("AB","CD"):
        all_rows=load(public/f"{phase}.json")
        need(len(all_rows)==8192,"denominator")
        decoded=load(restricted/f"decoded_{phase}.json")
        texts={(x["batch"],x["pos"]):x["text"] for x in decoded}
        need(len(texts)==len(decoded)==8192,"text count")
        stamps={r["key"]:r for i in range(4) for r in load(public/f"{phase}_worker{i}.json")["ledger"]}
        need(len(stamps)==128,"batches")
        batches={}
        for key,record in stamps.items():
            raw=restricted/(key+".json")
            req=restricted/(key+".request")
            tick=load(req)
            need(digest(raw)==record["sha256"] and digest(req)==record["request_sha256"] and
                 record==load(restricted/(key+".receipt")),"fingerprints")
            need(tick["key"]==key and tick["seed"]==record["seed"],"request")
            ids=tick["ids"]
            ys=load(raw)
            need(len(ys)==len(set(ids))==len(ids)==64,"batch")
            xs=[questions[k]["inputs"][record["a"]//2] for k in ids]
            need(data_sha(xs)==tick["prompts_sha256"],"prompts")
            batches[key]=(ids,ys)
        for row in all_rows:
            key,i=row["batch"],row["pos"]
            ids,ys=batches[key]
            q=questions[ids[i]]
            y=ys[i]
            slot=(key,i)
            need(slot not in slots and q["id"]==row["id"] and q["ds"]==row["ds"],"duplicate")
            slots.add(slot)
            need(data_sha(y)==row["token_sha256"] and row["out"]==len(y) and
                 row["in"]==len(q["inputs"][row["a"]//2]),"cost or tokens")
            eos=[i for i,t in enumerate(y) if t in (151645,151643)]
            need(0<len(y)<=1024 and ((eos==[len(y)-1] and row["stop"]=="eos") or
                 (not eos and len(y)==1024 and row["stop"]=="length")),"stop")
            text=tok.decode(y[:-1] if eos else y,clean_up_tokenization_spaces=False)
            need(text==texts[slot],"decode")
            if i%8==0:
                replay.append((q["ds"],text,gold[q["id"]],row))
                checks[phase+"_"+row["model"]]+=1
            total+=len(y)
            labels[row["token_sha256"]]=1
    need(len(slots)==16384 and total<=16777216 and len(replay)==2048,"overall")
    with ProcessPoolExecutor(max_workers=4) as pool:
        need(all(pool.map(dual,replay,chunksize=8)),"sample")
    index=[dict(id=p.name,sha256=digest(p),bytes=p.stat().st_size) for p in sorted(restricted.glob("*"))]
    need(len(index)==772,"unexpected files")
    with (public/"audit_restricted.json").open("x",encoding="utf8") as f:
        json.dump(dict(verified_rows=len(slots),tokens=total,distinct_output_fingerprints=len(labels),
                  dual_rechecks=checks,model_assets_rehashed=True,private_index=index),f,sort_keys=True,
                  separators=(",",":"))
        f.write("\n")
    print("server audit PASS",len(slots),total,len(replay),len(index))


if __name__=="__main__":
    verify(*sys.argv[1:])
