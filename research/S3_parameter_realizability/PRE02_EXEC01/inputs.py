"""Bind EXEC01 to the immutable PRE02 design, weights and E001 path inventory."""
import csv
import hashlib
import json
from pathlib import Path

from research.S3_parameter_realizability.PRE01.inputs import digest, jsonl, join_key


ROOT = Path(__file__).resolve().parents[3]
BASELINE = "97ac4868c6c7b87f3d8b07c3681e899e1dbf8783"
DESIGN = ROOT / "research/S3_parameter_realizability/PRE02/design.json"
SOURCE_RECORD = ROOT / "validation/RQ03_S3_PRE01_DIAG01/gpu_evidence/inputs.json"
LOCK = ROOT / "research/S3_parameter_realizability/T001/e001_metadata_lock.json"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    tmp.replace(path)


def check(value, message):
    if not value:
        raise ValueError(message)


def path_key(row):
    return row["dataset"], row["question_sha256"], row["prefix"], row["batch"], row["rollout"]


def csv_key(row):
    return join_key(row) + (row["batch_id"], int(row["rollout_id"]))


def asset_checks(source, snapshot, design):
    previous = read(SOURCE_RECORD)
    lock = read(LOCK)
    cfg = read(source / "run_manifest.json")
    identity = cfg["identity"]
    source_revision = cfg["configuration"]["model"]["revision"]
    revision = design["reference"]["revision"]
    check(revision == previous["model_revision"] == lock["model_revision"] == source_revision,
          "Frozen model revision mismatch")
    check(identity["run_id"] == lock["run"] and identity["git_commit"] == previous["source_commit"],
          "E001 source identity mismatch")
    archived = {name: digest(source / f"{name}.jsonl") for name in ("prefixes", "rollouts")}
    check(archived == lock["locked_sha256"] == previous["source_sha256"], "E001 source checksum mismatch")
    original_model = read(ROOT / "validation/RQ01_E001/environment.json")["preflight"]["model"]["files"]
    model = {name: digest(snapshot / name) for name in previous["model_asset_sha256"]}
    check(model == previous["model_asset_sha256"] == {n: v["sha256"] for n, v in original_model.items()},
          "Model/tokenizer asset checksum mismatch")
    score = design["score_validation"]
    bank = digest(ROOT / score["direction_bank"])
    check(bank == score["direction_bank_sha256"], "Direction bank digest mismatch")
    return {"e001_input_sha256": archived, "model_asset_sha256": model, "model_revision": revision,
            "direction_bank_sha256": bank, "design_sha256": digest(DESIGN), "base_commit": BASELINE}


def validate_routes(source, design):
    path_manifest = ROOT / design["kernel_validation"]["paths"]
    plan = read(path_manifest)
    frozen = plan["selected_paths"]
    check(len(frozen) == 16 and len({r["path_id"] for r in frozen}) == 16, "Wrong frozen path count")
    csv_path = ROOT / "validation/RQ01_E001/rollout_audit.csv"
    check(digest(csv_path) == plan["audit_csv_sha256"], "E001 audit CSV checksum mismatch")
    candidates = {path_key(r): r for r in frozen}
    check(len(candidates) == 16, "Nonunique raw path keys")
    labels = {}
    with csv_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = csv_key(row)
            if key in candidates:
                check(key not in labels, "Duplicate frozen path in audit CSV")
                labels[key] = (row["V0_correct"] == "True", row["V1_correct"] == "True")
    check(labels.keys() == candidates.keys(), "Missing original labels")
    prefix_rows = list(jsonl(source / "prefixes.jsonl"))
    prompts = {join_key(r): r["prefix_token_ids"] for r in prefix_rows}
    check(len(prompts) == len(prefix_rows) == 90, "Wrong E001 prefix inventory")
    lock = read(LOCK)
    eos = set(design["reference"]["eos_ids"])
    found = {}
    count = 0
    for row in jsonl(source / "rollouts.jsonl"):
        count += 1
        key = join_key(row) + (row["batch_id"], row["rollout_id"])
        if key not in candidates:
            continue
        check(key not in found, "Duplicate selected path in raw evidence")
        frozen = candidates[key]
        prompt, suffix = row["prefix_token_ids"], row["generated_token_ids"]
        check(prompt and suffix and prompt == prompts[key[:3]], "Raw prompt mismatch")
        check(len(prompt) == frozen["prefix_tokens"] == row["prefix_tokens"] and
              len(suffix) == frozen["generated_tokens"] == row["generated_tokens"], "Frozen lengths differ")
        check(row["model_revision"] == lock["model_revision"] and row["decoding_config"] == lock["decode"],
              "Historical identity/decoder mismatch")
        observed_labels = tuple(row["verifiers"][name]["correct"] for name in ("V0", "V1"))
        check(observed_labels == labels[key], "Historical verifier labels differ")
        stop = "eos" if suffix[-1] in eos else "length"
        check(stop == frozen["finish_reason"] == row["finish_reason"] and
              all(x not in eos for x in suffix[:-1]) and
              (stop == "eos" or len(suffix) == design["reference"]["max_new_tokens"]), "EOS/cap mismatch")
        found[key] = dict(frozen, prompt=prompt, suffix=suffix)
    check(count == plan["complete_e001_paths"] == 23040 and found.keys() == candidates.keys(),
          "Frozen E001 paths missing")
    records = [found[k] for k in candidates]
    check(sum(len(r["suffix"]) for r in records) == design["kernel_validation"]["canonical_steps_per_repeat"],
          "Target count mismatch")
    return records, digest(path_manifest)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()
