"""Post-generation V0/V1 labels. Keep text, full ids and keys in restricted/."""
from collections import Counter
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from common import (CFG, PRIVATE, PUBLIC, check, encode, file_sha, now, obj, plan_batches,
                    save, seed, sha, table)
from experiments.CAL01.verifier import verify_candidate
from vpr.verification import verify_answer


def grade(args):
    ds, text, truth = args
    a = verify_answer(ds, text, truth)
    b = verify_candidate(ds, text, truth)
    return dict(v0=int(a.correct), v0_status=a.verification_status,
                v1=int(b.correct), v1_status=b.verification_status)


def label(model_dir, split):
    from transformers import AutoTokenizer
    t = time.monotonic()
    check(obj(PUBLIC / f"{split}_resources.json")["completed"], "GPU incomplete")
    questions = obj(PRIVATE / "questions.json")
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    public, private, tasks = [], [], []
    for rep in range(2):
        for key, group, a, template, _ in plan_batches(questions, split, rep):
            path = PRIVATE / (key + ".json")
            meta = obj(PUBLIC / path.name)
            check(file_sha(path) == meta["sha256"] and seed("batch", key) == meta["batch_seed"], "ledger")
            for pos, (item, row) in enumerate(zip(group, obj(path), strict=True)):
                check((item["id"], key, rep, a) == (row["id"], row["key"], row["rep"], row["a"]), "binding")
                ids = row["tokens"]
                check(not set(ids[:-1]).intersection(CFG["eos"]), "early EOS")
                eos = ids[-1] in CFG["eos"]
                text = tok.decode(ids[:-1] if eos else ids, skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False)
                tasks.append((item["ds"], text, item["truth"]))
                public.append(dict(split=split, ds=item["ds"], id=item["id"], rep=rep, a=a, key=key,
                                   pos=pos, input=len(item["inputs"][template]), out=len(ids),
                                   stop="eos" if eos else "length", token_sha256=sha(encode(ids).encode())))
                private.append(dict(key=key, pos=pos, text=text))
    save(PRIVATE / f"decoded_{split}.json", private)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row, labels in zip(public, pool.map(grade, tasks, chunksize=8), strict=True):
            row.update(labels)
    table(public, split)
    save(PUBLIC / f"{split}.json", public)
    save(PUBLIC / f"{split}_labels.json", dict(utc=now(), seconds=time.monotonic()-t,
         v0=Counter(row["v0_status"] for row in public), v1=Counter(row["v1_status"] for row in public),
         discordant=sum(row["v0"] != row["v1"] for row in public)))
    print("labels complete", split, len(public), now(), flush=True)


if __name__ == "__main__":
    label(*sys.argv[1:])
