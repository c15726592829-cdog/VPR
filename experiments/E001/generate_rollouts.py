"""Generate independent batches from q0 and checkpoint each complete batch."""

import hashlib
from pathlib import Path

from vpr.io import rows, seed_for, write_rows


def generate_batch(config, run_id, prefix, batch, reference):
    if prefix["prefix_token_ids"] is None:
        return
    decode = config["generation"]
    decoding = {key: value for key, value in decode.items() if key != "rollouts_per_batch"}
    decoding |= {
        "eos_token_ids": config["model"]["eos_token_ids"],
        "pad_token_id": config["model"]["pad_token_id"],
        "repetition_penalty": 1.0,
    }
    for rollout_id in range(decode["rollouts_per_batch"]):
        seed = seed_for(config["base_seed"], "rollout", prefix["question_id"], prefix["prefix_id"], batch, rollout_id)
        record = reference(prefix["prefix_token_ids"], seed, decoding)
        yield record | {
            "experiment_id": config["experiment_id"],
            "run_id": run_id,
            "dataset": prefix["dataset"],
            "dataset_revision": prefix["dataset_revision"],
            "question_id": prefix["question_id"],
            "prefix_id": prefix["prefix_id"],
            "batch_id": batch,
            "rollout_id": rollout_id,
            "seed": seed,
            "model_revision": config["model"]["revision"],
            "prefix_token_ids": prefix["prefix_token_ids"],
            "ground_truth": prefix["ground_truth"],
            "generated_tokens": len(record["generated_token_ids"]),
            "prefix_tokens": len(prefix["prefix_token_ids"]),
            "decoding_config": decoding,
        }


def generate(config, run_id, prefixes, directory, reference):
    directory = Path(directory)
    for prefix in prefixes:
        if prefix["prefix_token_ids"] is None:
            continue
        name = hashlib.sha256(prefix["question_id"].encode()).hexdigest()
        for batch in ("A", "B"):
            part = directory / f"{name}-{prefix['prefix_id']}-{batch}.jsonl"
            if part.exists():
                existing = list(rows(part))
                if len(existing) != config["generation"]["rollouts_per_batch"] or any(
                    (row["run_id"], row["question_id"], row["prefix_id"], row["batch_id"], row["rollout_id"])
                    != (run_id, prefix["question_id"], prefix["prefix_id"], batch, index)
                    for index, row in enumerate(existing)
                ):
                    raise ValueError(f"Invalid completed batch: {part}")
            else:
                write_rows(part, generate_batch(config, run_id, prefix, batch, reference))
            yield part
