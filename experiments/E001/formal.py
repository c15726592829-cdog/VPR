"""Formal pilot freeze checks and CPU-only verification of approved inputs."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path

from experiments.CAL01.design import request_budget
from experiments.CAL01.provenance import verify_question_sets
from experiments.E001.prepare_data import read_tables, select_questions
from experiments.PRE01.assets import question_key, select_pre01, verify_model
from experiments.PRE01.authorization import checked_window
from experiments.PRE01.config import load_profile
from vpr.io import read_config, seed_for, sha256, write_json, write_rows
from vpr.verification import verify_answer


ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "experiments/E001/config.yaml"
FORMAL = ROOT / "experiments/E001/formal.yaml"
PROTOCOL = ROOT / "validation/RQ01_E001/APPROVED_PROTOCOL.md"
R1_REVIEW = "c63531fb11908df5d14fe6e1f00bbd7691240871"
TASK = "VPR-E001"


def validate_design(config):
    historical = read_config(BASELINE)
    g = config["generation"]["rollouts_per_batch"]
    if g not in (64, 128):
        raise ValueError("The formal pilot requires the owner's frozen G64 or G128.")
    historical["generation"].update(rollouts_per_batch=g, max_new_tokens=1024)
    historical.update(protocol_status=config["protocol_status"], primary_verifier="V0",
                      sensitivity_verifier="CAL01-V1.0", reviewed_predecessor=R1_REVIEW,
                      sampling_backend="transformers_serial_single_request")
    if config != historical:
        raise ValueError("The formal configuration differs from the reviewed E001 design.")
    if config["protocol_status"] not in {"approved", "draft"}:
        raise ValueError("Unexpected protocol status.")
    return request_budget(g, 1024, 30, 90, 4, 65)


def validate_resource(allocation, config, commit, config_sha, protocol_sha, run_id, now=None):
    validate_design(config)
    if config["protocol_status"] != "approved" or any(allocation.get(k) != expected for k, expected in {
        "freeze_commit": commit, "config_sha256": config_sha, "protocol_sha256": protocol_sha,
        "run_id": run_id, "rollouts_per_batch": config["generation"]["rollouts_per_batch"], "max_new_tokens": 1024,
    }.items()):
        raise PermissionError("The allocation is not bound to the approved E001 run, code, and budget.")
    gpu = checked_window(allocation, now, task=TASK)
    if datetime.fromisoformat(allocation["valid_until"]) - datetime.fromisoformat(allocation["valid_from"]) > timedelta(hours=120):
        raise PermissionError("The formal GPU window exceeds the owner's 120-hour limit.")
    return gpu


def json_from(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def audit_seeds(config, questions, development, profile, pre):
    keys = [q["question_id"] for q in questions]
    g = config["generation"]["rollouts_per_batch"]
    groups = {name: [] for name in ("references", "A", "B")}
    for qid in keys:
        groups["references"].extend(seed_for(config["base_seed"], "reference", qid, i) for i in range(4))
        for batch in ("A", "B"):
            groups[batch].extend(seed_for(config["base_seed"], "rollout", qid, p, batch, i)
                                 for p in ("P0", "P1", "P2") for i in range(g))
    reserved = []
    for q in development:
        qid = q["question_id"]
        reserved.extend(seed_for(pre["base_seed"], "reference", qid, i) for i in range(profile["reference_count"]))
        reserved.extend(seed_for(pre["base_seed"], "rollout", qid, p, batch, i)
                        for p in ("P0", "P1", "P2") for batch in ("A", "B")
                        for i in range(profile["rollouts_per_batch"]))
        reserved.append(seed_for(pre["base_seed"], "minimal", qid))
    import csv
    histories = ("validation/RQ01_LEN01/paired_rollouts_audit.csv",
                 "validation/RQ01_LEN01_R1/paired_rollouts_audit.csv")
    dev_keys = {q["question_id"] for q in development}
    for name in histories:
        with (ROOT / name).open(encoding="utf-8", newline="") as file:
            history = list(csv.DictReader(file))
        if {r["question_id"] for r in history} != dev_keys:
            raise ValueError("The LEN01 plan is not the reviewed PRE01 development set.")
        reserved.extend(int(r["pair_seed"]) for r in history)
    all_seeds = [seed for group in groups.values() for seed in group]
    if len(set(all_seeds)) != len(all_seeds) or set(all_seeds).intersection(reserved):
        raise ValueError("A frozen E001 seed overlaps another planned or development request.")
    return {"counts": {k: len(v) for k, v in groups.items()},
            "SHA256": {k: hashlib.sha256(json.dumps(v, separators=(",", ":")).encode()).hexdigest()
                       for k, v in groups.items()},
            "unique": len(all_seeds), "development_seed_inventory": len(set(reserved)), "overlap": 0}


def verify_inputs(config, dataset_source, model_source):
    limits = validate_design(config)
    profile, pre, historical = load_profile()
    archived = json_from("validation/RQ01_PRE01/asset_preparation.json")
    reserved = archived["data"]
    cal = json_from("validation/RQ01_CAL01/sampling_design.json")
    tables, hashes = read_tables(config, dataset_source)
    if hashes != reserved["source_sha256"] or hashes != cal["source_sha256"]:
        raise ValueError("The pinned shards differ from the reviewed development reservation.")
    questions = select_questions(config, tables)
    development, _ = select_pre01(pre, historical, tables)
    if cal["E001_preselected_order"] != reserved["e001_planned_exclusions"]:
        raise ValueError("The reviewed question manifests disagree.")
    question_check = verify_question_sets([question_key(q) for q in development], [question_key(q) for q in questions],
                                          reserved["selected"], cal["E001_preselected_order"], config)
    assets = verify_model(model_source, config["model"])
    if assets != archived["model"]:
        raise ValueError("The verified model and tokenizer differ from PRE01.")
    invalid = [q["question_id"] for q in questions
               if not q["ground_truth"] or not verify_answer(q["dataset"], r"\boxed{" + q["ground_truth"] + "}",
                                                            q["ground_truth"]).correct]
    return questions, {"status": "PASS", "model": assets, "dataset_shard_sha256": hashes, "questions": question_check,
                       "gold_self_checks": len(questions), "gold_self_check_failures": invalid,
                       "seed_streams": audit_seeds(config, questions, development, profile, pre),
                       "candidate_budget": limits, "new_GPU_requests": 0}


def persist_inputs(directory, questions, report):
    target = directory / "questions.jsonl"
    if target.exists():
        from vpr.io import rows
        if list(rows(target)) != questions:
            raise ValueError("Existing selected questions differ from the frozen selection.")
    else:
        write_rows(target, questions)
    expected = {"source_sha256": report["dataset_shard_sha256"], "selected_sha256": sha256(target),
                "questions": len(questions), "by_dataset": dict(Counter(q["dataset"] for q in questions))}
    path = directory / "data_manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != expected:
            raise ValueError("The saved data manifest differs from verified inputs.")
    else:
        write_json(path, expected)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=FORMAL)
    for key in ("datasets", "model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    config = read_config(args.config)
    _, report = verify_inputs(config, args.datasets, args.model)
    write_json(args.output, report | {"config_sha256": sha256(args.config), "protocol_sha256": sha256(PROTOCOL)})
    print("E001 asset and seed preflight PASS; no model generation invoked.")


if __name__ == "__main__":
    main()
