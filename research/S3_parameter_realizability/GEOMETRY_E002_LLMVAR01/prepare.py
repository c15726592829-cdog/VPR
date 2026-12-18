"""No GPU. Build a text-free roster and a separate sealed question/key file."""
import csv
import importlib.metadata as metadata
import platform
import unicodedata
from pathlib import Path

from common import (CFG, DATA, PLAN, PRIVATE, PUBLIC, ROOT, check, digest, file_sha,
                    obj, save, sha, now)
from experiments.E001.prepare_data import extract_truth, read_tables
from vpr.io import read_config


def normalized(text):
    return sha(" ".join(unicodedata.normalize("NFKC", text).casefold().split()).encode())


def model_files(model_dir):
    manifest = obj(ROOT / "validation/RQ01_PRE01/asset_preparation.json")["model"]
    check(manifest["revision"] == CFG["model_revision"], "revision")
    hashes = {f: file_sha(Path(model_dir) / f) for f in manifest["files"]}
    check(all(v == manifest["files"][f]["sha256"] for f, v in hashes.items()), "asset SHA")
    return hashes


def prepare(model_dir, datasets, commit):
    from transformers import AutoTokenizer
    check(len(commit) == 40, "execution commit")
    model = model_files(model_dir)
    pre = obj(ROOT / "validation/RQ01_PRE01/asset_preparation.json")
    conf = read_config(ROOT / "experiments/E001/formal.yaml")
    check(conf["model"]["revision"] == CFG["model_revision"], "model revision")
    old = {x["question_id"] for x in pre["data"]["selected"]}
    with (ROOT / "validation/RQ01_E001/rollout_audit.csv").open() as f:
        old.update(row["question_id"] for row in csv.DictReader(f))
    check(len(old) == 36, "prior exclusion denominator")
    tables, checksums = read_tables(conf, datasets)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    check(sha(tok.chat_template.encode()) == pre["model"]["chat_template_sha256"], "chat template")
    groups = {d: [] for d in DATA}
    seen, found = set(), set()
    for (ds, file), records in tables.items():
        for pos, record in enumerate(records):
            key = f"{ds}:train:{file.split('/')[0]}:{pos}"
            question = record["question" if ds == "gsm8k" else "problem"]
            h = normalized(question)
            if key in old:
                seen.add(h)
                found.add(key)
            groups[ds].append((digest("question", key), key, h, question, record))
    check(old == found, "unmatched prior item")
    roster, audit, excluded = [], [], {}
    for ds in DATA:
        counts = {"examined": 0, "duplicate_or_prior": 0, "no_gold": 0, "too_long": 0}
        excluded[ds] = counts
        n = 0
        for order, key, h, question, record in sorted(groups[ds]):
            counts["examined"] += 1
            if h in seen:
                counts["duplicate_or_prior"] += 1
                continue
            gold = extract_truth(ds, record)
            if not gold.strip():
                counts["no_gold"] += 1
                continue
            prompts = [tok.apply_chat_template([{"role": "user", "content": prefix + question}],
                       tokenize=True, add_generation_prompt=True) for prefix in CFG["prompts"]]
            if max(map(len, prompts)) > CFG["prompt_limit"]:
                counts["too_long"] += 1
                continue
            seen.add(h)
            base = dict(ds=ds, id=key, normalized_sha256=h, draw=order, prompt_sizes=list(map(len, prompts)),
                        split="fit" if n < CFG["splits"]["fit"] else "test")
            audit.append(base)
            roster.append(dict(**base, inputs=prompts, truth=gold))
            n += 1
            if n == sum(CFG["splits"].values()):
                break
        check(n == sum(CFG["splits"].values()), "eligible count")
    save(PRIVATE / "questions.json", roster)
    save(PUBLIC / "roster.json", audit)
    save(PUBLIC / "preflight.json", dict(run_id=CFG["run_id"], execution_commit=commit, utc=now(),
         design_sha256=file_sha(PLAN), model_sha256=model, shards=checksums,
         software={pkg: metadata.version(pkg) for pkg in ("torch", "transformers", "numpy", "scipy",
             "pyarrow", "math-verify", "PyYAML", "tokenizers", "safetensors")},
         python=platform.python_version(), prior_ids_excluded=len(old), selection=excluded,
         roster_sha256=file_sha(PUBLIC / "roster.json"), private_sha256=file_sha(PRIVATE / "questions.json")))


if __name__ == "__main__":
    import sys
    prepare(*sys.argv[1:])
