"""Recheck completed LEN01 pair checkpoints offline after a finish or protocol stop."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from jsonschema import Draft202012Validator
from transformers import AutoTokenizer

from experiments.CAL01.provenance import read_json
from experiments.E001.verify_dual import verify_with_context
from experiments.LEN01.prepare import PAIR_FIELDS, ROOT
from experiments.LEN01.run import check_pair, completion_index
from vpr.io import rows, write_json


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def check_ledgers(raw, record):
    cap = record["cap"]
    seed = record["pair_seed"]
    stem = raw / "request_ledger" / str(cap)
    request = read_json(stem / f"{seed}.request.json")
    stored = read_json(stem / f"{seed}.result.json")
    if request["identity"] != {
        "phase": "rollout", "seed": seed, "prefix": record["prefix_token_ids"],
        "decoding": record["decoding_config"],
    }:
        raise ValueError("Request identity differs from the verified paired record.")
    if stored["prefill"] != record["prefix_tokens"] or any(record[key] != value
                                                            for key, value in stored["result"].items()):
        raise ValueError("Ledger result and archived paired record differ.")


def recheck(raw, pre01, model):
    index = completion_index(raw)
    completion_file = raw / "completion.json"
    finished = completion_file.exists()
    if finished and read_json(completion_file)["files"] != index:
        raise ValueError("LEN01 run files differ from completion SHA-256 inventory.")
    plan = read_json(raw / "plan.json")
    manifest = read_json(raw / "run_manifest.json")
    prefixes = list(rows(pre01 / "prefixes.jsonl"))
    tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=False, local_files_only=True)
    validator = Draft202012Validator(read_json(ROOT / "results/E001/dual_verification.schema.json"))
    counts, changed, token_totals, prefill_totals, seconds = (Counter() for _ in range(5))
    sample, combined, paired = {}, [], []
    stops = []
    for item in plan["pairs"]:
        path = raw / "pairs" / (item["pair_id"] + ".json")
        if not path.exists():
            if finished:
                raise ValueError("A declared complete run is missing an original pair checkpoint.")
            continue
        materialized = read_json(path)
        if materialized["pair"] != item or [r["cap"] for r in materialized["rollouts"]] != plan["caps"]:
            raise ValueError("Materialized pair differs from the frozen plan.")
        rollouts = materialized["rollouts"]
        actual_pairing = check_pair(*rollouts)
        if actual_pairing != materialized["pairing"]:
            raise ValueError("Checkpoint coupling differs from independently compared token IDs.")
        if not actual_pairing["coupled"]:
            if finished:
                raise ValueError("A declared complete run contains an unaccepted pair.")
            short, long = rollouts
            decoding_difference = {k: [v, long["decoding_config"][k]] for k, v in short["decoding_config"].items()
                                   if v != long["decoding_config"][k]}
            position = actual_pairing["first_difference_1_based"]
            divergent_ids = [r["generated_token_ids"][position - 1] if position and
                             len(r["generated_token_ids"]) >= position else None for r in rollouts]
            stops.append(item | actual_pairing | {"divergent_token_ids": divergent_ids,
                "same_seed": short["pair_seed"] == long["pair_seed"],
                "same_prefix_ids": short["prefix_token_ids"] == long["prefix_token_ids"],
                "decoding_difference": decoding_difference, "root_cause": "UNRESOLVED"})
        combined.extend(rollouts)
        paired.append(item | actual_pairing)
        for saved, fresh in zip(rollouts, verify_with_context(rollouts, prefixes, tokenizer), strict=True):
            validator.validate(saved)
            check_ledgers(raw, saved)
            if any(saved[f] != fresh[f] for f in ("assistant_context", "verifiers", "correct",
                                                   "verification_status", "extracted_answer")):
                raise ValueError("Replay changes approved labels or full assistant context.")
            cap = str(saved["cap"])
            counts[cap] += 1
            changed[cap] += saved["verifiers"]["V0"]["correct"] != saved["verifiers"]["V1"]["correct"]
            token_totals[cap] += saved["generated_tokens"]
            prefill_totals[cap] += saved["prefix_tokens"]
            seconds[cap] += saved["elapsed_seconds"]
        key = (actual_pairing["coupled"], *(row["verifiers"]["V0"]["correct"] for row in rollouts))
        if key not in sample:
            sample[key] = {field: item[field] for field in ("pair_id", *PAIR_FIELDS, "pair_seed")} | {
                "by_cap": {str(r["cap"]): {"token_sequence_sha256": token_digest(r["generated_token_ids"]),
                           "generated_tokens": r["generated_tokens"], "finish_reason": r["finish_reason"],
                           "verifiers": {name: {k: label[k] for k in ("version", "correct", "verification_status")}
                                         for name, label in r["verifiers"].items()}}
                           for r in rollouts},
                "token_prefix_match": actual_pairing["token_prefix_match"],
                "early_eos_full_match": actual_pairing["early_eos_full_match"],
            }
    if finished and (list(rows(raw / "rollouts.jsonl")) != combined or list(rows(raw / "pairing.jsonl")) != paired):
        raise ValueError("Derived aggregate artifacts differ from verified pair checkpoints.")
    stages = {}
    for cap in map(str, plan["caps"]):
        directory = raw / "request_ledger" / cap
        stages[cap] = {"requests": len(list(directory.glob("*.request.json"))),
                       "completed": len(list(directory.glob("*.result.json"))),
                       "verified_paths": counts[cap], "new_tokens": token_totals[cap],
                       "prefill_tokens": prefill_totals[cap], "generation_seconds": seconds[cap],
                       "tokens_per_second": token_totals[cap] / seconds[cap] if seconds[cap] else None}
    return {"status": "PASS", "actual_run_commit": manifest["commit"], "config_sha256": manifest["config_sha256"],
        "generation_completed": finished, "raw_files_hashed_excluding_completion": len(index),
        "raw_logical_bytes_excluding_completion": sum(x["bytes"] for x in index.values()),
        "raw_inventory_basis": "completion.json" if finished else "post-stop immutable artifact snapshot",
        "contexts_verdicts_and_ledger_matches_by_cap": dict(counts),
        "automatic_binary_verdict_disagreements_by_cap": dict(changed), "observed_pairs": len(paired),
        "coupled_pairs": len(paired) - len(stops), "coupling_failures": stops, "observed_stage_performance": stages,
        "sample_selection": "First pair in frozen plan order for each observed coupling status and V0 transition",
        "text_free_real_samples": list(sample.values()),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("raw", "pre01", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or output.is_relative_to(args.raw.resolve()):
        parser.error("Hide all GPUs and keep the report outside the original run.")
    write_json(output, recheck(args.raw, args.pre01, args.model))
    print("LEN01 raw SHA-256, full assistant context, both verifier versions, and cap ledgers agree.")


if __name__ == "__main__":
    main()
