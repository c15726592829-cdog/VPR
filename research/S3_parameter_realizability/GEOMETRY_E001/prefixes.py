"""Bind the twelve existing E001 prefixes and their source difficulty metadata."""
import argparse
import hashlib
from pathlib import Path

from research.S3_parameter_realizability.PRE01.inputs import digest, join_key, jsonl, read
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import history_sha256
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import write


ROOT = Path(__file__).resolve().parents[3]
INVENTORY = ROOT/"validation/RQ03_T001/candidate_replay_inventory.json"
LOCK = ROOT/"research/S3_parameter_realizability/T001/e001_metadata_lock.json"


def load_frozen(source):
    manifest = read(source/"run_manifest.json")
    lock = read(LOCK)
    config = manifest["configuration"]
    if (manifest["identity"]["run_id"] != lock["run"] or config["model"]["revision"] != lock["model_revision"]
            or digest(source/"prefixes.jsonl") != lock["locked_sha256"]["prefixes"]):
        raise ValueError("FROZEN_PREFIX_ASSET_MISMATCH")
    inventory = read(INVENTORY)
    ordered = [(r["dataset"],r["question_id_sha256"],r["prefix"]) for r in inventory["selection"]]
    raw = {}
    for r in jsonl(source/"prefixes.jsonl"):
        k = join_key(r)
        if k in raw:
            raise ValueError("DUPLICATE_E001_PREFIX")
        raw[k] = r
    if len(ordered) != 12 or len(set(ordered)) != 12 or len(raw) != 90 or any(k not in raw for k in ordered):
        raise ValueError("FROZEN_TWELVE_COVERAGE_MISMATCH")
    return config, [(f"X{i:02}",key,raw[key]) for i,key in enumerate(ordered)]


def public_prefixes(source, data_root):
    import pyarrow.parquet as pq

    config, items = load_frozen(source)
    files, result = {}, []
    for alias,key,r in items:
        dataset, qid, prefix = key
        shard, pos = r["source_shard"], r["source_row"]
        spec = config["datasets"][dataset]
        if r["dataset_revision"] != spec["revision"]:
            raise ValueError("DATASET_REVISION_MISMATCH")
        fkey = (dataset,shard)
        if fkey not in files:
            physical = data_root/dataset/shard
            if digest(physical) != spec["files"][shard]:
                raise ValueError("PINNED_SOURCE_SHARD_MISMATCH")
            files[fkey] = pq.read_table(physical)
        table = files[fkey]
        problem_column = "question" if dataset == "gsm8k" else "problem"
        if table[problem_column][pos].as_py() != r["question"]:
            raise ValueError("SOURCE_QUESTION_MISMATCH")
        difficulty = table["level"][pos].as_py() if "level" in table.column_names else None
        result.append({"prefix_id":alias,"dataset":dataset,"benchmark":spec["id"],"split":spec["split"],
                       "dataset_revision":r["dataset_revision"],"question_id_sha256":qid,
                       "question_text_sha256":hashlib.sha256(r["question"].encode()).hexdigest(),
                       "source_shard":shard,"source_row":pos,"source_shard_sha256":spec["files"][shard],
                       "prefix_type":prefix,"prompt_token_count":len(r["prefix_token_ids"]),
                       "prompt_history_sha256":history_sha256(r["prefix_token_ids"]),
                       "native_difficulty":difficulty, "difficulty_status":"PINNED_NATIVE" if difficulty is not None else "UNAVAILABLE",
                       "mixture_weight_numerator":1,"mixture_weight_denominator":12})
    if len({r["question_id_sha256"] for r in result}) != 12:
        raise ValueError("UNEXPECTED_PREFIX_CLUSTER_COUNT")
    return {"status":"CPU_IDENTITY_VERIFIED","source_run":"e001-g128-001",
            "candidate_inventory_sha256":digest(INVENTORY),"prefix_source_sha256":digest(source/"prefixes.jsonl"),
            "prefixes":result}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","data-root","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    write(a.output,public_prefixes(a.source,a.data_root))
