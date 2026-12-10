"""Verify immutable inputs and select only the paths specified by the frozen inventory."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
BANK = ROOT / "validation/RQ03_T001_SUPPLEMENT01"
EVIDENCE = ROOT / "validation/RQ01_E001"
LOCK = ROOT / "research/S3_parameter_realizability/T001/e001_metadata_lock.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def anonymous(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def join_key(row):
    return row["dataset"], anonymous(row["question_id"]), row["prefix_id"]


def prepare(source, snapshot):
    lock = read(LOCK)
    expected = read(EVIDENCE / "environment.json")["preflight"]["model"]["files"]
    configuration = read(source / "run_manifest.json")
    identity = configuration["identity"]
    model = configuration["configuration"]["model"]
    if identity["run_id"] != lock["run"] or model["revision"] != lock["model_revision"]:
        raise ValueError("E001 run or model revision mismatch")
    hashed = {}
    for label in ("rollouts", "prefixes"):
        hashed[label] = digest(source / f"{label}.jsonl")
        if hashed[label] != lock["locked_sha256"][label]:
            raise ValueError(f"Archived {label} SHA-256 mismatch")
    weights = {name: digest(snapshot/name) for name in expected}
    if any(value != expected[name]["sha256"] for name, value in weights.items()):
        raise ValueError("Fixed model or tokenizer asset SHA-256 mismatch")
    bank_file = BANK / "S3_PRE01_DIRECTION_BANK.npy"
    bank_meta = read(BANK / "S3_PRE01_DIRECTION_BANK_MANIFEST.json")
    bank_sha = digest(bank_file)
    if bank_sha != bank_meta["bank_file_sha256"]:
        raise ValueError("Frozen direction factors SHA-256 mismatch")
    bank = np.load(bank_file, allow_pickle=False)
    if bank.shape != (2,1536,64) or bank.dtype != np.dtype("<f8"):
        raise ValueError("Direction bank dimensions or encoding mismatch")
    inventory_path = ROOT / "validation/RQ03_T001/candidate_replay_inventory.json"
    inventory = read(inventory_path)
    order = [(s["dataset"],s["question_id_sha256"],s["prefix"]) for s in inventory["selection"]]
    if len(set(order)) != 12:
        raise ValueError("Unexpected frozen prefix count")
    original_prefixes = {join_key(r): r["prefix_token_ids"] for r in jsonl(source/"prefixes.jsonl")}
    if len(original_prefixes) != lock["prefixes"]:
        raise ValueError("Unexpected original prefix coverage")
    selected, finish, count = {}, Counter(), 0
    for row in jsonl(source/"rollouts.jsonl"):
        count += 1
        finish[row["finish_reason"]] += 1
        key = join_key(row)
        route = row["batch_id"], row["rollout_id"]
        if key not in order or route[0] not in ("A","B") or not 0 <= route[1] < 8:
            continue
        src, suffix = row["prefix_token_ids"], row["generated_token_ids"]
        if (not src or not suffix or src != original_prefixes[key] or len(src) != row["prefix_tokens"]
                or len(suffix) != row["generated_tokens"] or row["model_revision"] != lock["model_revision"]
                or row["decoding_config"] != lock["decode"]):
            raise ValueError("Stored token layout or decoding configuration mismatch")
        eos = suffix[-1] in lock["eos_ids"]
        ended = "eos" if eos else "length"
        if (any(token in lock["eos_ids"] for token in suffix[:-1]) or ended != row["finish_reason"]
            or (not eos and len(suffix) != lock["decode"]["max_new_tokens"])):
            raise ValueError("Invalid original EOS or length-stop record")
        rec_id = key + route
        if rec_id in selected:
            raise ValueError("Duplicate selected rollout")
        selected[rec_id] = {"dataset": key[0], "question_sha256": key[1], "prefix": key[2],
                            "batch": route[0], "rollout": route[1], "prompt_ids": src, "suffix_ids": suffix,
                            "finish_reason": ended, "V0": row["verifiers"]["V0"]["correct"],
                            "V1": row["verifiers"]["V1"]["correct"]}
    if count != lock["rollouts"] or finish != {"eos":22117,"length":923}:
        raise ValueError("Original E001 coverage or termination counts mismatch")
    records = [selected[key+(batch,i)] for key in order for batch in ("A","B") for i in range(8)]
    if len(records)!=192 or sum(len(r["prompt_ids"])+len(r["suffix_ids"]) for r in records)!=inventory["teacher_forced_tokens_including_repeat_prefill"]:
        raise ValueError("Selected coverage or sequence-length inventory mismatch")
    marked = {key for dataset in ("gsm8k","math") for key in [k for k in order if k[0]==dataset][:2]}
    sentinel = [r for r in records if (r["dataset"],r["question_sha256"],r["prefix"]) in marked
                and r["batch"]=="A" and r["rollout"] in (0,1)]
    if len(sentinel)!=8:
        raise ValueError("Frozen sentinel count mismatch")
    metadata = {"source_run":lock["run"], "source_commit":identity["git_commit"],
                "model_revision":model["revision"], "archived_packages":identity["packages"],
                "archived_torch_cuda":identity["torch_cuda"], "source_sha256":hashed,
                "model_asset_sha256":weights,"direction_bank_sha256":bank_sha,"inventory_sha256":digest(inventory_path),
                "source_finish_counts":dict(finish),"selected_paths":len(records),
                "selected_finish_counts":dict(Counter(r["finish_reason"] for r in records)),
                "selected_new_tokens":sum(len(r["suffix_ids"]) for r in records),"sentinels":len(sentinel)}
    return model, records, sentinel, bank, metadata


def public_keys(record):
    return {key:record[key] for key in ("dataset","question_sha256","prefix","batch","rollout","finish_reason","V0","V1")} | {
        "prefix_tokens":len(record["prompt_ids"]), "generated_tokens":len(record["suffix_ids"])}
