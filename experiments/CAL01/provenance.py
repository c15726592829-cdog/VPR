"""Validate PRE01 provenance and verify the preselected E001 questions."""

from collections import Counter
import json

from experiments.E001.prepare_data import read_tables, select_questions
from experiments.PRE01.assets import question_key
from experiments.PRE01.config import load_profile
from vpr.io import rows, sha256


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_archive(raw, archived):
    original = read_json(archived / "raw_data_index.json")
    configuration = read_json(archived / "asset_preparation.json")
    completion = read_json(raw / "completion.json")
    manifest = read_json(raw / "run_manifest.json")
    data = read_json(raw / "data_manifest.json")
    profile, config, baseline = load_profile()
    revisions = {dataset: spec["revision"] for dataset, spec in baseline["datasets"].items()}
    model = baseline["model"]["revision"]
    if (raw.name != original["run_id"] or manifest["experiment_id"] != profile["experiment_id"]
            or manifest["commit"] != original["tested_commit"]
            or manifest["commit"] != configuration["tested_commit"]
            or manifest["config_sha256"] != configuration["config_sha256"]
            or manifest["profile"] != profile or completion["formal_e001"] != "NOT_RUN"
            or manifest["model_files"] != configuration["model"]
            or manifest["model_files"]["revision"] != model
            or data["dataset_revisions"] != revisions or manifest["dataset_revisions"] != revisions
            or data["questions_sha256"] != manifest["question_sha256"]
            or manifest["question_sha256"] != sha256(raw / "questions.jsonl")):
        raise ValueError("PRE01 run/source/config identity mismatch.")
    indexed, completed = original["files"], completion["files"]
    if indexed.keys() != completed.keys() | {"completion.json"} or any(
        indexed[key] != entry for key, entry in completed.items()
    ):
        raise ValueError("PRE01 completion and Git archive inventories differ.")
    current = {f.relative_to(raw).as_posix(): f for f in raw.rglob("*") if f.is_file()}
    if set(current) != indexed.keys() or any(f.is_symlink() for f in current.values()):
        raise ValueError("Current PRE01 inventory differs or contains symbolic links.")
    for key, file in current.items():
        if indexed[key] != {"bytes": file.stat().st_size, "sha256": sha256(file)}:
            raise ValueError(f"PRE01 checksum or size mismatch at {key}.")
    return {
        "status": "PASS", "archive_commit": "11faecca1183c37ca0add04eabf2821517b4209d",
        "tested_commit": manifest["commit"], "run_id": raw.name,
        "model_revision": model, "dataset_revisions": revisions,
        "config_sha256": manifest["config_sha256"], "questions_sha256": manifest["question_sha256"],
        "checked_files": len(current), "logical_bytes": sum(i["bytes"] for i in indexed.values()),
        "checksums": {name: indexed[name] for name in ("completion.json", "run_manifest.json",
                       "rollouts.jsonl", "questions.jsonl", "prefixes.jsonl", "data_manifest.json")},
        "all_file_checksums": "../RQ01_PRE01/raw_data_index.json",
        "source": "$VPR_ROOT/results/PRE01/pre01-gpu-001 on model196 over authorized SSH",
    }, config, baseline


def verify_question_sets(development, e001, expected_dev, expected_e001, baseline):
    identities = "question_id", "normalized_question_sha256"
    for entries in (development, e001):
        if any(len({row[field] for row in entries}) != len(entries) for field in identities):
            raise ValueError("Non-unique question IDs or normalized question content.")
    for field in identities:
        if {row[field] for row in development} & {row[field] for row in e001}:
            raise ValueError(f"PRE01 and E001 overlap by {field}.")
    if development != expected_dev or e001 != expected_e001:
        raise ValueError("Question order or hashes differ from the PRE01 reservation manifest.")
    counts = Counter(row["dataset"] for row in e001)
    if counts != {name: item["count"] for name, item in baseline["datasets"].items()}:
        raise ValueError("Candidate dataset balance differs from the reviewed draft.")
    return {"status": "PASS", "PRE01_question_count": len(development),
            "E001_question_count": len(e001), "E001_by_dataset": dict(counts),
            "question_id_overlap": 0, "normalized_content_overlap": 0,
            "E001_preselected_order": e001}


def verify_question_sources(raw, archive, baseline, dataset_source):
    data = read_json(raw / "data_manifest.json")
    if any(data[key] != archive[key] for key in (
        "selected", "e001_planned_exclusions", "source_sha256", "dataset_revisions", "questions_sha256",
    )):
        raise ValueError("Raw and archived PRE01 dataset manifest differ.")
    development = [question_key(q) for q in rows(raw / "questions.jsonl")]
    tables, checksums = read_tables(baseline, dataset_source)
    if checksums != data["source_sha256"]:
        raise ValueError("Re-read E001 source shards differ from PRE01 checksums.")
    selected = select_questions(baseline, tables)
    return verify_question_sets(development, [question_key(q) for q in selected],
                                data["selected"], data["e001_planned_exclusions"], baseline) | {
                                    "source_sha256": checksums,
                                    "E001_gold_extraction_missing": sum(not q["ground_truth"] for q in selected),
                                }
