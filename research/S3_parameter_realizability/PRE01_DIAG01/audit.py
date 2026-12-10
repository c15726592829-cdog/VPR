"""Independent archived-artifact and source verification for S3-PRE01."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
E = ROOT / "validation/RQ03_S3_PRE01"
E001 = ROOT / "validation/RQ01_E001"
BASE = "76035519a114bbb0b76852787a8ba96bfd1c5153"
INV = ROOT / "validation/RQ03_T001/candidate_replay_inventory.json"
LOCK = ROOT / "research/S3_parameter_realizability/T001/e001_metadata_lock.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def key(row):
    identifier = hashlib.sha256(row["question_id"].encode()).hexdigest()
    return row["dataset"], identifier, row["prefix_id"]


def preflight():
    recorded = read(E / "inputs.json")
    lock = read(LOCK)
    model = read(E001 / "environment.json")["preflight"]["model"]["files"]
    assert recorded["source_commit"] == read(E001 / "raw_data_index.json")["actual_run_commit"]
    assert recorded["model_revision"] == lock["model_revision"]
    assert recorded["source_sha256"] == lock["locked_sha256"]
    assert recorded["model_asset_sha256"] == {n: row["sha256"] for n, row in model.items()}
    assert recorded["inventory_sha256"] == digest(INV)
    bank = ROOT / "validation/RQ03_T001_SUPPLEMENT01/S3_PRE01_DIRECTION_BANK.npy"
    assert recorded["direction_bank_sha256"] == digest(bank)
    inventory = read(INV)["selection"]
    slots = []
    for dataset in ("gsm8k", "math"):
        groups = [(s["dataset"], s["question_id_sha256"], s["prefix"]) for s in inventory
                  if s["dataset"] == dataset][:2]
        slots.extend(p + ("A", n) for p in groups for n in (0, 1))
    return recorded, lock, slots


def observe(row):
    return row["dataset"], row["question_sha256"], row["prefix"], row["batch"], row["rollout"]


def select_audit(slots):
    wanted = set(slots)
    with (E001 / "rollout_audit.csv").open(newline="", encoding="utf-8") as file:
        found = {}
        for r in csv.DictReader(file):
            slot = key(r) + (r["batch_id"], int(r["rollout_id"]))
            if slot in wanted:
                assert slot not in found
                found[slot] = r
    assert set(found) == wanted
    return found


def archive():
    recorded, _, slots = preflight()
    manifest = read(E / "artifact_manifest.json")
    for entry in manifest["files"]:
        blob = subprocess.check_output(
            ["git", "cat-file", "blob", f"{BASE}:{entry['path']}"], cwd=ROOT
        )
        assert len(blob) == entry["size_bytes"]
        assert hashlib.sha256(blob).hexdigest() == entry["sha256"]
    for line in (E / "remote_sha256.txt").read_text().splitlines():
        expected, filename = line.split("  ")
        assert digest(E / filename) == expected

    gate = read(E / "replay_gate.json")
    state = read(E / "execution.json")
    rows = gate["sentinels"]
    actual_keys = [observe(row) for row in rows]
    assert actual_keys == slots and len(set(actual_keys)) == recorded["sentinels"] == 8
    metadata = select_audit(slots)
    errors = []
    paths = []
    for n, row in enumerate(rows, 1):
        expected = metadata[observe(row)]
        T = int(expected["generated_tokens"])
        v = [Decimal(str(x)) for x in row["token_abs_error_nat"]]
        tf, kv = (Decimal(str(row[name])) for name in
                  ("teacher_forced_path_logprob", "cache_path_logprob"))
        signed = tf - kv
        limit = Decimal("0.05") + Decimal("0.002") * T
        assert row["generated_tokens"] == len(v) == T
        assert row["prefix_tokens"] == int(expected["prefix_tokens"])
        assert row["finish_reason"] == expected["finish_reason"]
        for verifier in ("V0", "V1"):
            assert row[verifier] == (expected[f"{verifier}_correct"].casefold() in {"1", "true"})
        assert all(x.is_finite() and x >= 0 for x in v)
        assert float(max(v)) == row["max_token_abs_nat"]
        assert math.isclose(float(abs(signed)), row["path_abs_nat"], abs_tol=1e-12)
        assert math.isclose(float(limit), row["path_limit_nat"], abs_tol=1e-12)
        assert row["path_pass"] == (abs(signed) <= limit)
        assert row["token_pass"] == (max(v) <= Decimal("0.02"))
        paths.append({
            "ordinal": n, "tokens": T, "path_signed_nat": float(signed),
            "path_absolute_nat": float(abs(signed)), "sum_token_absolute_nat": float(sum(v)),
            "max_token_absolute_nat": float(max(v)), "path_limit_nat": float(limit),
            "tokens_over_0_02": sum(x > Decimal("0.02") for x in v),
        })
        errors.extend(v)
    errors.sort()
    floor, r = divmod((len(errors) - 1) * 99, 100)
    p99 = (errors[floor] * (100 - r) + errors[floor + bool(r)] * r) / 100
    assert math.isclose(float(p99), gate["p99_token_abs_nat"], abs_tol=1e-12)
    assert len(errors) == gate["token_count"] and float(errors[-1]) == gate["max_token_abs_nat"]
    assert gate["p99_limit_nat"] == 0.01 and gate["token_limit_nat"] == 0.02
    assert gate["path_limit_rule"] == "0.05+0.002*T"
    fail_abs = sum(p["max_token_absolute_nat"] > .02 for p in paths)
    fail_path = sum(p["path_absolute_nat"] > p["path_limit_nat"] for p in paths)
    assert p99 > Decimal(".01") and fail_abs and fail_path and gate["status"] == "FAIL"
    assert state["execution_commit"] == manifest["execution_commit"]
    assert state["status"] == "STOPPED_REPLAY_GATE_FAILED" and state["replay_gate"] == "FAIL"
    assert state["ad_gate"] == state["score_status"] == "NOT_RUN"
    assert not any(state[k] for k in ("scores", "generated_requests", "training_steps"))
    downstream = ("ad_gate.json", "ad_progress.json", "scores.json", "scores_progress.json")
    assert not any((E / p).exists() for p in downstream)
    threshold_count = sum(x > Decimal(".02") for x in errors)
    previous = read(E / "independent_verification.json")
    assert previous["tokens"] == len(errors) and previous["token_errors_over_0_02"] == threshold_count
    return {"status": "VERIFIED", "baseline": BASE, "manifest_files": len(manifest["files"]),
            "sentinels": len(rows), "tokens": len(errors), "over_token_threshold": threshold_count,
            "paths_over_token_threshold": fail_abs, "paths_over_path_threshold": fail_path,
            "max_token_abs_nat": float(errors[-1]), "p99_token_abs_nat": float(p99),
            "path_rows": paths, "score_status": state["score_status"]}


def read_lines(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def raw_assets(source, snapshot, original_run):
    recorded, lock, slots = preflight()
    identity = read(source / "run_manifest.json")["identity"]
    assert identity["run_id"] == lock["run"] and identity["git_commit"] == recorded["source_commit"]
    model_hashes = {n: digest(snapshot / n) for n in recorded["model_asset_sha256"]}
    assert model_hashes == recorded["model_asset_sha256"]
    raw_hashes = {n: digest(source / f"{n}.jsonl") for n in recorded["source_sha256"]}
    assert raw_hashes == recorded["source_sha256"]
    prompts = {key(r): r["prefix_token_ids"] for r in read_lines(source / "prefixes.jsonl")}
    assert len(prompts) == lock["prefixes"]
    evidence = {observe(r): r for r in read(E / "replay_gate.json")["sentinels"]}
    found = set()
    for i, r in enumerate(read_lines(source / "rollouts.jsonl"), start=1):
        group = key(r)
        slot = group + (r["batch_id"], r["rollout_id"])
        if slot not in evidence:
            continue
        assert slot not in found and slot in slots
        found.add(slot)
        row = evidence[slot]
        prompt, suffix = r["prefix_token_ids"], r["generated_token_ids"]
        assert prompt == prompts[group] and len(prompt) == row["prefix_tokens"]
        assert len(suffix) == row["generated_tokens"] and r["decoding_config"] == lock["decode"]
        assert r["model_revision"] == lock["model_revision"]
        assert all(x not in lock["eos_ids"] for x in suffix[:-1])
        assert (suffix[-1] in lock["eos_ids"]) == (row["finish_reason"] == "eos")
    assert i == lock["rollouts"] and len(found) == len(slots)
    assert read(original_run / "evidence/execution.json") == read(E / "execution.json")
    assert (original_run / "wrapper_exit.txt").read_text().strip() == "0"
    for line in (E / "remote_sha256.txt").read_text().splitlines():
        expected, filename = line.split("  ")
        location = original_run if filename in {"gpu_inventory.csv", "wrapper_exit.txt"} else original_run / "evidence"
        assert digest(location / filename) == expected
    downstream = ("ad_gate.json", "ad_progress.json", "scores.json", "scores_progress.json")
    assert not any((original_run / "evidence" / p).exists() for p in downstream)
    return {"status": "VERIFIED", "sentinels_joined_to_raw": len(found), "source_rows": i,
            "model_asset_sha256": model_hashes, "source_sha256": raw_hashes,
            "archived_remote_hashes_matched": 7, "downstream_evidence_present": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--original-run", type=Path)
    opts = parser.parse_args()
    if any(vars(opts).values()):
        if not all(vars(opts).values()):
            parser.error("Raw audit requires source, snapshot and original-run")
        report = raw_assets(opts.source, opts.snapshot, opts.original_run)
    else:
        report = archive()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
