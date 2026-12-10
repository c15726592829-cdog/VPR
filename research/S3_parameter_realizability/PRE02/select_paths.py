"""Freeze PRE02 engineering paths from E001 length, identity and termination metadata only."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

from .audit_diag01 import PRE01, REVIEWED, git_blob


TABLE = "validation/RQ01_E001/rollout_audit.csv"
SENTINELS = "validation/RQ03_S3_PRE01/replay_gate.json"
DATASETS = ("gsm8k", "math")
STRATA = (
    ("SHORT_EOS", 1, 128, "eos", "min"),
    ("MID_EOS", 256, 511, "eos", "max"),
    ("LONG_EOS", 768, 1023, "eos", "min"),
    ("CAP_LOW_PREFIX", 1024, 1024, "length", "min"),
)
RULE = "PRE02_METADATA_ONLY_V1"


def identity(row):
    return row["dataset"], row["question_sha256"], row["prefix"], row["batch"], row["rollout"]


def parse(row):
    return {
        "dataset": row["dataset"],
        "question_sha256": hashlib.sha256(row["question_id"].encode()).hexdigest(),
        "prefix": row["prefix_id"], "batch": row["batch_id"], "rollout": int(row["rollout_id"]),
        "prefix_tokens": int(row["prefix_tokens"]), "generated_tokens": int(row["generated_tokens"]),
        "finish_reason": row["finish_reason"],
    }


def tie_break(row):
    text = "|".join(map(str, (RULE, *identity(row))))
    return hashlib.sha256(text.encode()).hexdigest()


def build():
    source = git_blob(REVIEWED, TABLE)
    inventory = list(map(parse, csv.DictReader(io.StringIO(source.decode("utf-8")))))
    by_key = {identity(row): row for row in inventory}
    if len(by_key) != len(inventory) or len(inventory) != 23040:
        raise ValueError("Unexpected complete E001 inventory")
    old = json.loads(git_blob(PRE01, SENTINELS))["sentinels"]
    existing = [by_key[identity(row)] for row in old]
    if any(existing[i] != {k: row[k] for k in existing[i]} for i, row in enumerate(old)):
        raise ValueError("Original sentinel metadata differs from E001")
    selected = [{"path_id": f"O{i}", "selection": "ORIGINAL_SENTINEL", **row}
                for i, row in enumerate(existing, 1)]
    taken = set(map(identity, existing))
    pool_counts = {}
    planned = [(dataset, *stratum) for dataset in DATASETS for stratum in STRATA
               if stratum[3] == "eos"]
    # The frozen source has no GSM8K cap hits. Both controls come from MATH,
    # with distinct questions and opposite preferences on prompt length.
    planned += [("math", *STRATA[-1]), ("math", "CAP_HIGH_PREFIX", 1024, 1024, "length", "max")]
    source_caps = {d: sum(r["dataset"] == d and r["finish_reason"] == "length" for r in inventory)
                   for d in DATASETS}
    cap_questions = set()
    for dataset, name, low, high, finish, preference in planned:
        key = f"{dataset}.{name}"
        pool = [row for row in inventory if row["dataset"] == dataset and identity(row) not in taken
                and row["finish_reason"] == finish and low <= row["generated_tokens"] <= high
                and (finish != "length" or row["question_sha256"] not in cap_questions)]
        if not pool:
            raise ValueError(f"Empty frozen stratum: {key}")
        pool_counts[key] = len(pool)
        sign = 1 if preference == "min" else -1
        found = min(pool, key=lambda r: (sign * r["prefix_tokens"], tie_break(r)))
        if finish == "length":
            cap_questions.add(found["question_sha256"])
        taken.add(identity(found))
        selected.append({"path_id": key, "selection": name, **found})
    caps = sum(x["finish_reason"] == "length" for x in selected)
    if len(selected) != 16 or caps != 2:
        raise ValueError("Unexpected selected coverage")
    return {
        "rule": RULE, "source_commit": REVIEWED, "audit_csv_sha256": hashlib.sha256(source).hexdigest(),
        "original_sentinel_commit": PRE01, "complete_e001_paths": len(inventory),
        "source_cap_counts": source_caps, "pool_counts": pool_counts, "by_finish_reason": dict(Counter(x["finish_reason"] for x in selected)),
        "selected_paths": selected,
        "calls_per_method_per_repeat": {
            "uncached_prefix": sum(x["generated_tokens"] for x in selected),
            "kv": sum(x["generated_tokens"] for x in selected),
            "teacher_forced": len(selected),
        },
        "context_tokens_through_uncached_prefix_per_repeat": sum(
            x["generated_tokens"] * x["prefix_tokens"]
            + x["generated_tokens"] * (x["generated_tokens"] - 1) // 2 for x in selected),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = build()
    args.output.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(f"{len(result['selected_paths'])} paths; termination: {result['by_finish_reason']}; "
          f"{result['calls_per_method_per_repeat']['uncached_prefix']} token scores per route and repeat")


if __name__ == "__main__":
    main()
