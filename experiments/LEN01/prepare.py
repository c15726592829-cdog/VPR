"""Verify the immutable PRE01 inputs and freeze the LEN01 pairing inventory."""

import csv
from collections import Counter
from pathlib import Path

from experiments.CAL01.provenance import read_json, verify_archive, verify_question_sources
from experiments.CAL01.replay import validate_inventory
from experiments.E001.verify_dual import verify_with_context
from experiments.PRE01.assets import verify_model
from vpr.io import read_config, rows, seed_for, sha256


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "experiments/LEN01/config.yaml"
PRE01 = ROOT / "validation/RQ01_PRE01"
BASELINE = ROOT / "experiments/E001/config.yaml"
PAIR_FIELDS = ("dataset", "question_id", "prefix_id")


def load_config(path=CONFIG):
    config = read_config(path)
    fixed = {
        "task": "VPR-RQ01-LEN01", "experiment_id": "VPR-LEN01", "pre01_run_id": "pre01-gpu-001",
        "pair_base_seed": 2026120712, "questions": 6, "planned_prefixes": 18, "pairs_per_prefix": 4,
        "caps": [512, 1024], "max_requests": 144, "max_new_tokens_total": 110592,
        "automatic_retries": 0, "conditional_kl_nats": [.01, .05, .1, .2],
    }
    if config != fixed:
        raise ValueError("The LEN01 design is fixed to the approved experiment scope.")
    return config


def planned_pairs(config, prefixes, forbidden=()):
    seen = set(forbidden)
    pairs = []
    inventory = set()
    for prefix in sorted(prefixes, key=lambda row: tuple(row[k] for k in PAIR_FIELDS)):
        key = tuple(prefix[k] for k in PAIR_FIELDS)
        if key in inventory or key[2] not in {"P0", "P1", "P2"} or not prefix["prefix_token_ids"]:
            raise ValueError("LEN01 requires exactly the original nonempty PRE01 prefix inventory.")
        inventory.add(key)
        for ordinal in range(config["pairs_per_prefix"]):
            seed = seed_for(config["pair_base_seed"], config["task"], "pair", *key, ordinal)
            if seed in seen:
                raise ValueError("LEN01 collides with a reserved or previous RNG seed.")
            seen.add(seed)
            pairs.append(dict(zip(PAIR_FIELDS, key)) | {"pair_id": f"len01-{seed:016x}",
                                                      "pair_seed": seed, "pair_index": ordinal})
    if (len(inventory) != config["planned_prefixes"]
            or len({(d, q) for d, q, _ in inventory}) != config["questions"]
            or Counter((d, q) for d, q, _ in inventory) != {key[:2]: 3 for key in inventory}
            or len(pairs) * len(config["caps"]) != config["max_requests"]
            or len(pairs) * sum(config["caps"]) != config["max_new_tokens_total"]):
        raise ValueError("LEN01 prefix, question, and request budgets do not match.")
    return pairs


def e001_reserved_seeds(baseline, manifest):
    for row in manifest["E001_preselected_order"]:
        qid = row["question_id"]
        for i in range(baseline["prefixes"]["reference_count"]):
            yield seed_for(baseline["base_seed"], "reference", qid, i)
        for prefix in ("P0", "P1", "P2"):
            for batch in ("A", "B"):
                for i in range(128):
                    yield seed_for(baseline["base_seed"], "rollout", qid, prefix, batch, i)


def verify_prefix_tokens(raw, prefixes, baseline, tokenizer):
    roots = {(p["dataset"], p["question_id"]): p["prefix_token_ids"] for p in prefixes
             if p["prefix_id"] == "P0"}
    for prefix in prefixes:
        root = roots[prefix["dataset"], prefix["question_id"]]
        prompt = baseline["prefixes"]["prompt"].format(question=prefix["question"])
        if tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                         add_generation_prompt=True) != root:
            raise ValueError("The offline tokenizer does not reconstruct the original P0.")
        expected = root
        if prefix["prefix_id"] != "P0":
            file = raw / "request_ledger" / f"{prefix['reference_seed']}.result.json"
            expected = root + read_json(file)["result"]["generated_token_ids"][:baseline["prefixes"]["cut_tokens"]]
        if prefix["prefix_token_ids"] != expected:
            raise ValueError("A retained prefix differs from the original reference tokens.")


def compare_historical_labels(records, prefixes, tokenizer):
    previous_v1 = ROOT / "validation/RQ01_CAL01/pre01_rollouts_audit.csv"
    fields = *PAIR_FIELDS, "batch_id", "rollout_id"
    identity = lambda row: tuple(str(row[k]) for k in fields)
    with previous_v1.open(encoding="utf-8", newline="") as file:
        expected = {identity(row): (row["V1_status"], row["V1_correct"] == "True") for row in csv.DictReader(file)}
    counts = Counter()
    for prior, verified in zip(records, verify_with_context(records, prefixes, tokenizer), strict=True):
        if verified["assistant_context"] != prior["assistant_context"]:
            raise ValueError("Joint decoding differs from historical PRE01 context.")
        if any(verified[name] != prior[name] for name in ("correct", "verification_status", "extracted_answer")):
            raise ValueError("Dual wiring failed to preserve V0.")
        v1 = verified["verifiers"]["V1"]
        if expected.pop(identity(prior)) != (v1["verification_status"], v1["correct"]):
            raise ValueError("Dual wiring differs from the archived V1 comparison.")
        counts["V0_correct"] += verified["correct"]
        counts["V1_correct"] += v1["correct"]
    if expected:
        raise ValueError("Historical V1 replay does not cover the archived inventory.")
    return {"status": "PASS", "source": "PRE01 real data, CPU replay",
            "paths": len(records), "identical_contexts": len(records), "independent_labels": dict(counts),
            "historical_records_modified": False}


def preflight(config, raw, datasets, model):
    identity, pre, baseline = verify_archive(raw, PRE01)
    if identity["run_id"] != config["pre01_run_id"]:
        raise ValueError("Unexpected PRE01 source.")
    data = verify_question_sources(raw, read_json(PRE01 / "asset_preparation.json")["data"], baseline, datasets)
    questions = list(rows(raw / "questions.jsonl"))
    prefixes = list(rows(raw / "prefixes.jsonl"))
    records = list(rows(raw / "rollouts.jsonl"))
    validate_inventory(records, questions, prefixes, identity, pre)
    from transformers import AutoTokenizer

    assets = verify_model(model, baseline["model"])
    if assets != read_json(raw / "run_manifest.json")["model_files"]:
        raise ValueError("The model assets differ from the PRE01 manifest.")
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    verify_prefix_tokens(raw, prefixes, baseline, tokenizer)
    old_seeds = set(e001_reserved_seeds(baseline, data))
    old_seeds.update(int(file.name.split(".", 1)[0]) for file in (raw / "request_ledger").glob("*.request.json"))
    pairs = planned_pairs(config, prefixes, old_seeds)
    result = {"PRE01": identity, "model": assets, "dataset_shards": data["source_sha256"],
              "question_count": len(questions), "prefix_count": len(prefixes), "pair_count": len(pairs),
              "reserved_seed_count_checked": len(old_seeds), "new_seed_collisions": 0,
              "verified_prefix_file_sha256": sha256(raw / "prefixes.jsonl")}
    return result, prefixes, pairs, baseline, compare_historical_labels(records, prefixes, tokenizer)
