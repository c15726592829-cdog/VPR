"""Exclude all discovery questions before any generation."""
import csv
import importlib.metadata as md
import sys
import platform

from e003 import (ROOT, DATA, BASE, OLD, P, PRIVATE, PUBLIC, check, code_fingerprint,
                  digest, file_sha, models, now, obj, save, sha, validate_plan)
from prepare import normalized
from experiments.E001.prepare_data import extract_truth, read_tables
from vpr.io import read_config


def build(main, small, data_root, commit):
    from transformers import AutoTokenizer
    from pathlib import Path
    check(len(commit)==40 and Path("source/.execution").read_text().strip()==commit, "commit")
    assets=models(main,small)
    pre=obj(ROOT/"validation/RQ01_PRE01/asset_preparation.json")
    old={r["question_id"] for r in pre["data"]["selected"]}
    with (ROOT/"validation/RQ01_E001/rollout_audit.csv").open() as f:
        old.update(r["question_id"] for r in csv.DictReader(f))
    prior={r["id"]:r["normalized_sha256"] for r in obj(BASE/"roster.json")}
    check(len(old)==36 and len(prior)==512 and not (old & set(prior)), "exclusions")
    old.update(prior)
    tables,shards=read_tables(read_config(ROOT/"experiments/E001/formal.yaml"),data_root)
    tok=AutoTokenizer.from_pretrained(main,local_files_only=True)
    check(sha(tok.chat_template.encode())==pre["model"]["chat_template_sha256"], "template")
    pool={d:[] for d in DATA}
    seen,found=set(),set()
    for (ds,shard),rows in tables.items():
        for i,row in enumerate(rows):
            key=f"{ds}:train:{shard.split('/')[0]}:{i}"
            question=row["question" if ds=="gsm8k" else "problem"]
            h=normalized(question)
            if key in old:
                check(key not in prior or prior[key]==h, "exclusion fingerprint")
                found.add(key)
                seen.add(h)
            pool[ds].append((digest("question",key), key, h, question, row))
    check(old==found, "unknown exclusion")
    inputs, truth, roster, counts = [], {}, [], {}
    for ds in DATA:
        n=0
        stats=dict(examined=0,overlap=0,missing=0,long=0)
        counts[ds]=stats
        for rank,key,h,q,record in sorted(pool[ds]):
            stats["examined"]+=1
            if h in seen:
                stats["overlap"]+=1
                continue
            target=extract_truth(ds,record)
            if not target.strip():
                stats["missing"]+=1
                continue
            ids=[tok.apply_chat_template([{"role":"user","content":prefix+q}],
                  tokenize=True,add_generation_prompt=True) for prefix in OLD["prompts"]]
            if max(map(len,ids))>512:
                stats["long"]+=1
                continue
            public=dict(ds=ds,id=key,norm=h,i=n,draw=rank,widths=list(map(len,ids)))
            seen.add(h)
            truth[key]=target
            inputs.append(dict(**public,inputs=ids))
            roster.append(public)
            n+=1
            if n==P["per_dataset"]:
                break
    validate_plan(roster)
    save(PUBLIC/"roster.json",roster)
    save(PRIVATE/"inputs.json",inputs)
    save(PRIVATE/"keys.json",truth)
    save(PUBLIC/"preflight.json",dict(run_id=P["run_id"],execution_commit=commit,utc=now(),
         python=platform.python_version(),model_sha256=assets,files=code_fingerprint(),
         data_sha256=shards,excluded_ids=len(found),excluded_unique_norms=len(seen)-len(roster),
         selection=counts,roster=file_sha(PUBLIC/"roster.json"),inputs=file_sha(PRIVATE/"inputs.json"),
         keys=file_sha(PRIVATE/"keys.json"),software={k:md.version(k) for k in (
             "torch","transformers","numpy","scipy","pyarrow","math-verify","PyYAML","tokenizers","safetensors")}))
    print("preflight",len(roster),counts,now())


if __name__=="__main__":
    build(*sys.argv[1:])
