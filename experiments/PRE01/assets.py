"""Validate public pinned assets and choose a non-overlapping development sample."""

import hashlib
import json
from pathlib import Path
import unicodedata

from experiments.E001.prepare_data import read_tables, select_questions
from vpr.io import rows, seed_for, sha256, write_json, write_rows


MODEL_FILES = {
    "LICENSE": (11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
    "config.json": (660, "f81ead14ab072d65a07817f83a3ee0e5a1890d10"),
    "generation_config.json": (242, "dfc11073787daf1b0f9c0f1499487ab5f4c93738"),
    "merges.txt": (1671839, "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"),
    "tokenizer.json": (7031645, "443909a61d429dff23010e5bddd28ff530edda00"),
    "tokenizer_config.json": (7305, "07bfe0640cb5a0037f9322287fbfc682806cf672"),
    "vocab.json": (2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
    "model.safetensors": (3087467144, "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"),
}


def verify_model(directory, config, *, require_weights=True):
    directory = Path(directory)
    evidence = {}
    for name, (size, upstream) in MODEL_FILES.items():
        path = directory / name
        if name == "model.safetensors" and not path.is_file() and not require_weights:
            evidence[name] = {"status": "PENDING", "published_sha256": upstream, "expected_bytes": size}
            continue
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Pinned model file missing or wrong size: {name}.")
        computed = sha256(path)
        if name == "model.safetensors":
            observed = computed
        else:
            observed = hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
        if observed != upstream:
            raise ValueError(f"Pinned model file digest mismatch: {name}.")
        evidence[name] = {"status": "VERIFIED", "sha256": computed, "bytes": size, "upstream_digest": upstream}
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(directory), trust_remote_code=False, local_files_only=True)
    generation = json.loads((directory / "generation_config.json").read_text(encoding="utf-8"))
    if (generation["eos_token_id"] != config["eos_token_ids"]
            or generation["pad_token_id"] != config["pad_token_id"]
            or tokenizer.pad_token_id != config["pad_token_id"]
            or tokenizer.eos_token_id not in config["eos_token_ids"]
            or not tokenizer.chat_template):
        raise ValueError("Pinned tokenizer, chat template, PAD or EOS does not match the reviewed model.")
    token_ids = tokenizer.apply_chat_template([{"role": "user", "content": "Tokenization preflight."}],
                                              tokenize=True, add_generation_prompt=True)
    if not token_ids:
        raise ValueError("Chat template produced no input IDs.")
    return {
        "model": config["id"], "revision": config["revision"], "model_inference": "NOT_RUN",
        "files": evidence, "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "eos_token_ids": generation["eos_token_id"], "pad_token_id": tokenizer.pad_token_id,
        "tokenizer_probe_input_tokens": len(token_ids),
    }


def normalized_question(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def content_hash(text):
    return hashlib.sha256(normalized_question(text).encode("utf-8")).hexdigest()


def question_key(question):
    return {"dataset": question["dataset"], "question_id": question["question_id"],
            "normalized_question_sha256": content_hash(question["question"])}


def select_pre01(config, baseline, tables, existing_confirmation=()):
    excluded = select_questions(baseline, tables)
    reservations = [question_key(question) for question in excluded] + list(existing_confirmation)
    blocked_ids = {item["question_id"] for item in reservations}
    blocked_contents = {item["normalized_question_sha256"] for item in reservations}
    eligible_config = config | {"datasets": {
        name: info | {"count": sum(len(tables[name, shard]) for shard in info["files"])}
        for name, info in config["datasets"].items()
    }}
    candidates = select_questions(eligible_config, tables)
    selected = []
    for dataset, spec in config["datasets"].items():
        group = sorted((q for q in candidates if q["dataset"] == dataset),
                       key=lambda q: seed_for(config["base_seed"], "pre01_question", q["question_id"]))
        for candidate in group:
            key = question_key(candidate)
            if key["question_id"] in blocked_ids or key["normalized_question_sha256"] in blocked_contents:
                continue
            if sum(q["dataset"] == dataset for q in selected) >= spec["count"]:
                break
            selected.append(candidate)
            blocked_ids.add(key["question_id"])
            blocked_contents.add(key["normalized_question_sha256"])
        if sum(q["dataset"] == dataset for q in selected) != spec["count"]:
            raise ValueError("Insufficient non-overlapping pinned questions.")
    return selected, {
        "selected": [question_key(question) for question in selected],
        "e001_planned_exclusions": [question_key(question) for question in excluded],
        "existing_confirmation_items_checked": len(reservations) - len(excluded),
        "future_confirmation_must_exclude": [question_key(question) for question in selected + excluded],
    }


def prepare_data(config, baseline, source, output, confirmation_manifest=None):
    data, checksums = read_tables(baseline, source)
    confirmation = json.loads(confirmation_manifest.read_text(encoding="utf-8")) if confirmation_manifest else []
    questions, manifest = select_pre01(config, baseline, data, confirmation)
    target = output / "questions.jsonl"
    if target.exists():
        if list(rows(target)) != questions:
            raise ValueError("Stored PRE01 question selection differs.")
    else:
        write_rows(target, questions)
    manifest |= {
        "experiment_id": "VPR-PRE01", "selection_seed": config["base_seed"],
        "dataset_revisions": {k: v["revision"] for k, v in config["datasets"].items()},
        "source_sha256": checksums, "questions_sha256": sha256(target),
        "gold_missing": sum(not q["ground_truth"] for q in questions),
    }
    save_checkpoint(output / "data_manifest.json", manifest)
    return questions, manifest


def save_checkpoint(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Checkpoint differs: {path.name}.")
    else:
        write_json(path, value)
