"""Read existing restricted E001 files and export counts, never token IDs or text."""

import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
import string


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _rows(path):
    with path.open(encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def _key(row):
    return row["dataset"], row["question_id"], row["prefix_id"]


def audit(rollouts, prefixes, settings):
    source_hashes = {"rollouts": sha256(rollouts), "prefixes": sha256(prefixes)}
    if source_hashes != settings["locked_sha256"]:
        raise ValueError("E001 source hash mismatch.")
    prefix = {}
    for row in _rows(prefixes):
        k = _key(row)
        if k in prefix:
            raise ValueError("Duplicate E001 prefix identifier.")
        prefix[k] = row["prefix_token_ids"]
    counts, by_batch = Counter(), Counter()
    seen = set()
    eos = set(settings["eos_ids"])
    required_labels = tuple(settings["verifiers"])
    revision = settings["model_revision"]
    decode = settings["decode"]
    maximum = 0
    for row in _rows(rollouts):
        key = _key(row)
        batch = row["batch_id"]
        i = row["rollout_id"]
        tokens = row["generated_token_ids"]
        pre = row["prefix_token_ids"]
        if (key not in prefix or pre != prefix[key] or not pre or not tokens
                or len(pre) != row["prefix_tokens"] or len(tokens) != row["generated_tokens"]
                or not all(type(t) is int and t >= 0 for t in tokens + pre)):
            raise ValueError("Missing or nonaligned token IDs in immutable E001 data.")
        if batch not in ("A", "B") or not 0 <= i < settings["G"] or (*key, batch, i) in seen:
            raise ValueError("Duplicate or invalid rollout identity.")
        seen.add((*key, batch, i))
        by_batch[(*key, batch)] += 1
        if row["run_id"] != settings["run"] or row["model_revision"] != revision or row["decoding_config"] != decode:
            raise ValueError("Frozen decoding or revision mismatch.")
        finish = row["finish_reason"]
        is_eos = tokens[-1] in eos
        cap = int(decode["max_new_tokens"])
        if (len(tokens) > cap or any(t in eos for t in tokens[:-1])
                or (finish, is_eos) not in {("eos", True), ("length", False)}
                or finish == "length" and len(tokens) != cap):
            raise ValueError("Inconsistent EOS or length cap.")
        if not all(type(row["verifiers"][v]["correct"]) is bool for v in required_labels):
            raise ValueError("Missing binary verifier tag.")
        counts[finish] += 1
        counts["stored_historical_scores"] += int(any(
            field in row for field in ("path_log_prob", "scores", "logits", "token_log_probs")
        ))
        maximum = max(maximum, len(pre) + len(tokens))
    if (len(prefix) != settings["prefixes"] or len(seen) != settings["rollouts"]
            or len(by_batch) != 2 * len(prefix) or set(by_batch.values()) != {settings["G"]}):
        raise ValueError("Unexpected E001 dataset coverage.")
    return {
        "status": "PASS", "run": settings["run"], "rollouts": len(seen), "prefixes": len(prefix),
        "complete_batches": len(by_batch), "aligned_prefix_and_generated_token_fields": len(seen),
        "valid_v0_v1_tags": len(seen), "finish_reason_counts": {k: counts[k] for k in ("eos", "length")},
        "stored_historical_score_or_logit_fields": counts["stored_historical_scores"],
        "max_sequence_tokens_including_prefix": maximum, "model_revision": revision, "decoding": decode,
        "source_sha256": source_hashes, "output_scope": "counts and fixed metadata only",
        "generation_or_model_compute": 0,
    }


def main(embedded=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollouts", type=Path, required=True)
    p.add_argument("--prefixes", type=Path, required=True)
    p.add_argument("--settings", type=Path)
    args = p.parse_args()
    if embedded is None and args.settings is None:
        p.error("Supply immutable source metadata.")
    metadata = embedded if embedded is not None else json.loads(args.settings.read_text(encoding="utf-8"))
    print(json.dumps(audit(args.rollouts, args.prefixes, metadata), indent=2))


if __name__ == "__main__":
    main()
