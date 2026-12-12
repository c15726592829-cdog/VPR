#!/usr/bin/env python3
"""Audit the frozen geometry run on CPU and write metadata-only research evidence."""
import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import sqlite3
import struct


EXECUTION = "f3b5b0ca616becf4457626e619c7dceda1265d8f"
EOS = {151643, 151645}
BIT_COUNTS = (24, 32, 40, 48, 56, 64, 80, 96, 128)
HISTORY_DOMAIN = b"VPR_CANONICAL_HISTORY_U32LE_V1\0"


def require(condition, error):
    if not condition:
        raise ValueError(error)


def read(path):
    return json.loads(path.read_bytes())


def write(base, name, value):
    path = base / name
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def hex_digest(value):
    return bool(re.fullmatch(r"[0-9a-f]{64}", value))


def history(tokens):
    return hashlib.sha256(HISTORY_DOMAIN + struct.pack("<I", len(tokens))
                          + struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def safe_reason(reason):
    if not reason:
        return None
    allowed = re.fullmatch(r"[A-Za-z0-9_. ():\-]{1,180}", reason)
    return reason if allowed else "DETAIL_RETAINED_IN_RESTRICTED_LOG"


def safe_result(result):
    return {k: safe_reason(v) if k in ("reason", "stop_reason") else v for k, v in result.items()}


def location_index(run):
    entries = []
    dirs = ("approval", "q", "supervision-preflight-001", "supervision", "sample", "replay", "score", "labels")
    paths = [node for folder in dirs for node in (run / folder).rglob("*") if node.is_file()]
    paths.extend(node for node in run.glob("*.json") if node.is_file())
    for path in sorted(paths):
        if path.is_symlink():
            continue
        entries.append({"artifact": path.relative_to(run).as_posix(), "bytes": path.stat().st_size,
                        "sha256": file_digest(path)})
    return {"availability": "RESTRICTED_ORIGINALS_METADATA_ONLY", "run_id": run.name, "files": entries}


class BitAudit:
    def __init__(self, seed, binding):
        parts = ["VPR_S3_REFERENCE_FP32_BITSTREAM_V1", binding["namespace"], binding["prefix_sha256"],
                 binding["batch"], binding["index"]]
        encoded = json.dumps(parts, ensure_ascii=True, separators=(",", ":")).encode()
        self.key = hmac.digest(seed, encoded, "sha256")
        self.stream = hmac.digest(self.key, b"checkpoint-v1", "sha256").hex()
        self.blocks = {}

    def block(self, index):
        if index not in self.blocks:
            self.blocks[index] = hmac.digest(self.key, b"bits-v1:" + index.to_bytes(16, "big"), "sha256")
        return self.blocks[index]

    def verify_cell(self, row, cursor):
        width = row["uniform_bits"]
        require(width in BIT_COUNTS and row["bit_start"] == cursor and row["bit_end"] == cursor + width
                and row["stream_sha256"] == self.stream, "RNG_COORDINATE_MISMATCH")
        block, offset = divmod(cursor, 256)
        pair = int.from_bytes(self.block(block) + self.block(block + 1), "big")
        observed = (pair >> (512 - offset - width)) % (2 ** width)
        require(row["uniform_numerator"] == observed, "RNG_BITS_MISMATCH")
        return width

    def verify_witness(self, word, cursor):
        record = word["certificate"]
        width = self.verify_cell(record, cursor)
        precision, method = record["weight_precision"], record["method"]
        require((width == 24 and (precision, method) == (30, "Q30"))
                or (width > 24 and precision == 2*width+32 and method == "FRACTION"), "CERTIFICATE_PRECISION")
        lower, upper = record["normalizer_lower"], record["normalizer_upper"]
        left, right = record["upper_left_numerator"], record["lower_right_numerator"]
        n, den = record["uniform_numerator"], 2**width
        require(2**precision <= lower <= upper and left >= 0 and 0 <= right <= upper
                and left * den <= n * lower and (n+1) * upper <= right * den
                and record["token_id"] == word["target"], "INVALID_CERTIFICATE_WITNESS")
        return width


def decode_logp(word):
    value, = struct.unpack("<d", bytes.fromhex(word["logp_bits"]))
    require(math.isfinite(value) and value <= 0.0, "INVALID_LOG_PROBABILITY")
    return value


def verify_sample(folder, plan, prefix, seed, row, original_prompt=None):
    db = folder / "journal.sqlite"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        identity, = connection.execute("SELECT binding FROM identity").fetchone()
        binding = json.loads(identity)
        require(binding["execution_commit"] == EXECUTION and binding["run_plan_sha256"] == plan["plan_sha256"]
                and binding["qualification_sha256"] == plan["qualification_sha256"]
                and binding["device"] == row["device_sha256"] and binding["batch"] == row["batch"]
                and binding["index"] == row["rollout_index"] and binding["seed_sha256"] == plan["seed_sha256"]
                and binding["namespace"] == plan["namespace"]
                and binding["prefix_sha256"] == prefix["prompt_history_sha256"], "LEDGER_BINDING_MISMATCH")
        positions = list(connection.execute("SELECT offset,record FROM tokens ORDER BY offset"))
        requests = [r[0] for r in connection.execute("SELECT offset FROM requests ORDER BY id")]
        pending = connection.execute("SELECT offset,logits_sha,cell,exhausted FROM pending").fetchall()
    n = len(positions)
    require(0 <= n <= 1024 and [i for i, _ in positions] == list(range(n))
            and requests == sorted(requests) and set(range(n)) <= set(requests) <= set(range(n+1)),
            "NONCONTIGUOUS_LEDGER")
    require(len(pending) <= 1, "MULTIPLE_PENDING_CELLS")
    stream = BitAudit(seed, binding)
    words = [json.loads(body) for _, body in positions]
    if original_prompt is not None:
        require(history(original_prompt) == prefix["prompt_history_sha256"], "AUDIT_ORIGINAL_PROMPT_IDENTITY")
        buffer = original_prompt + [w["target"] for w in words]
        require(all(history(buffer[:len(original_prompt)+i]) == w["history_sha256"]
                    for i,w in enumerate(words)), "AUDIT_LEDGER_HISTORY_CHAIN")
    bits = 0
    for i, word in enumerate(words):
        require(word["offset"] == i and 0 <= word["target"] < 151936
                and hex_digest(word["history_sha256"]) and hex_digest(word["logits_sha256"]), "LEDGER_INVALID_ROW")
        bits += stream.verify_witness(word, bits)
    row.update(sample_committed_tokens=n, sample_forward_attempts=len(requests),
               q30_tokens=sum(w["certificate"]["method"] == "Q30" for w in words),
               random_bits_consumed=bits, sampling_stream_sha256=stream.stream,
               pending_checkpoint=bool(pending), exhausted_draw=bool(pending and pending[0][3]))
    if pending:
        offset, sha, cell, exhausted = pending[0]
        require(offset == n and n in requests and hex_digest(sha), "UNSEALED_PENDING_CELL")
        row["pending_offset"] = offset
        row["pending_logits_sha256"] = sha
        if cell is not None:
            width = stream.verify_cell(json.loads(cell), bits)
            require(not exhausted or width == 128, "INVALID_EXHAUSTION_STATE")
            row["pending_verified_bits"] = width
    if not row["sample_result_sha256"]:
        if words:
            row["sample_status"] = "PARTIAL_COMMITTED"
            row["partial_log_probability"] = math.fsum(decode_logp(word) for word in words)
        return None

    sample = read(folder / "result.json")
    ids = sample["continuation"]
    require(sample["positions"] == words and ids == [w["target"] for w in words]
            and n >= 1 and not pending and sample["forward_attempts"] == len(requests)
            and len(sample["prompt"]) == prefix["prompt_token_count"]
            and history(sample["prompt"]) == prefix["prompt_history_sha256"], "SEALED_SAMPLE_LEDGER_MISMATCH")
    require(not set(ids[:-1]) & EOS and (ids[-1] in EOS or n == 1024), "PATH_STOP_MISMATCH")
    stop = "eos" if ids[-1] in EOS else "length"
    require(stop == sample["termination"], "TERMINATION_CLASS")
    saved = sample["prompt"] + ids
    logp = math.fsum(decode_logp(w) for w in words)
    require(struct.pack("<d", sample["path_logp"]) == struct.pack("<d", logp)
            and sample["max_context_tokens"] == len(saved)-1, "PATH_LOGP_OR_CONTEXT")
    require(all(history(saved[:len(sample["prompt"]) + i]) == word["history_sha256"]
                for i, word in enumerate(words)), "SEALED_PATH_HISTORY")
    row.update(sample_status="PASS", termination=stop, path_log_probability=logp,
               cost_tokens=n, max_context_tokens=sample["max_context_tokens"],
               sample_wall_seconds=sample["path_wall_seconds"],
               sample_peak_reserved_bytes_through_path=sample["shard_peak_reserved_bytes_through_path"])
    return sample


def verify_replay(replay, sample, audit_row):
    partial = ("offset", "history_sha256", "target", "logits_sha256", "logp_bits")
    a, b = sample["positions"], replay["positions"]
    require(replay["termination"] == sample["termination"] and replay["path_logp"] == sample["path_logp"]
            and len(a) == len(b) and all({k:x[k] for k in partial} == y for x,y in zip(a,b,strict=True)),
            "SAMPLE_REPLAY_PATH_MISMATCH")
    timing = replay["timing"]
    scalar = len({0,len(a)-1}) if audit_row["rollout_index"] in (0, 31) else 0
    require(timing["submitted"] == timing["accepted"] == len(a) and timing["max_inflight"] <= 4
            and timing["scalar_baseline_checks"] == scalar, "REPLAY_WORK_DENOMINATOR_MISMATCH")
    audit_row.update(replay_status="PASS", replay_tokens=len(b), replay_wall_seconds=replay["path_wall_seconds"],
                     replay_cpu_worker_service_seconds=timing["cpu_worker_service_seconds"],
                     replay_gpu_forward_and_value_wall_seconds=timing["gpu_forward_and_value_wall_seconds"],
                     replay_queue_wait_seconds=timing["queue_wait_seconds"], replay_scalar_checks=scalar,
                     replay_peak_reserved_bytes_through_path=replay["shard_peak_reserved_bytes_through_path"])


def verify_score(record, ref, audit_row):
    positions = record["position_ledger"]
    probability_fields = ("offset", "history_sha256", "logits_sha256", "logp_bits")
    require(len(positions) == len(ref["positions"]) == record["positions_verified"]
            and record["direction_ids"] == list(range(1,65)), "PRODUCTION_SCORE_COVERAGE")
    for x, y in zip(positions, ref["positions"], strict=True):
        require(all(x[k] == y[k] for k in probability_fields) and len(x["projection_values"]) == 64
                and all(map(math.isfinite, x["projection_values"])), "PRODUCTION_ORIGINAL_VALUE_OR_FINITE_GATE")
    expectation = [math.fsum(column) for column in zip(*(x["projection_values"] for x in positions), strict=True)]
    require(len(record["score"]) == 64
            and struct.pack("<64d", *expectation) == struct.pack("<64d", *record["score"]), "SCORE_SUM_MISMATCH")
    audit_row.update(score_status="PASS", score_positions=record["positions_verified"],
                     score_wall_seconds=record["path_wall_seconds"],
                     score_peak_reserved_bytes_through_path=record["shard_peak_reserved_bytes_through_path"])
    return record["score"]


def sealed_digest(folder, receipt, key):
    if not (folder / "result_sha256.json").is_file():
        return None
    sha = file_digest(folder / "result.json")
    require(sha == read(folder / "result_sha256.json")["sha256"], "PRODUCTION_PATH_SEAL_CHANGED")
    if receipt is not None:
        require(receipt["paths"][key] == sha, "COLLECTION_RESULT_MISMATCH")
    return sha


def stage_receipts(run, status, devices, plan):
    result = {}
    raw = {}
    for phase, letter in (("sample","A"),("replay","B"),("score","C")):
        file = run / f"{phase}_COMPLETE.json"
        if not file.is_file():
            result[phase] = None
            continue
        receipt = read(file)
        require(receipt["status"] == "PASS" and receipt["execution_commit"] == EXECUTION
                and receipt["qualification_sha256"] == plan["qualification_sha256"]
                and receipt["qualified_gpu_uuid_sha256"] == devices and receipt["approved_G"] == 32
                and receipt["run_plan_sha256"] == plan["plan_sha256"] and len(receipt["paths"]) == 768
                and 768 <= receipt["tokens"] <= 786432
                and status["stages"][letter]["complete_receipt_sha256"] == file_digest(file),
                "COLLECTED_DATASET_RECEIPT_INVALID")
        result[phase] = receipt
        raw[phase] = {"path": file.name, "sha256": file_digest(file), "paths":len(receipt["paths"]), "tokens":receipt["tokens"]}
    return result, raw


def frozen_anchors(run, manifest):
    """Verify the restricted E001 prefix and gold bindings without releasing them."""
    source = run.parents[1] / "E001" / manifest["source_run"] / "prefixes.jsonl"
    require(file_digest(source) == manifest["prefix_source_sha256"], "AUDIT_HISTORICAL_PREFIX_SOURCE_DIGEST")
    fields = {(a["dataset"],a["question_id_sha256"],a["prefix_type"]):a["prefix_id"] for a in manifest["prefixes"]}
    anchors = {}
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            old = json.loads(line)
            q = old["question_id"].encode()
            key = (old["dataset"],hashlib.sha256(q).hexdigest(),old["prefix_id"])
            if key in fields:
                alias = fields[key]
                require(alias not in anchors,"AUDIT_DUPLICATE_ORIGINAL_PREFIX")
                gold = hashlib.sha256(q+bytes(1)+old["ground_truth"].encode()).hexdigest()
                anchors[alias] = (old["prefix_token_ids"],gold)
    require(len(anchors) == 12,"AUDIT_RESTRICTED_PREFIX_COVERAGE")
    return anchors


def verify_blind_workpack(run, labels):
    """Verify fixed strata, hash selection and workpack field separation."""
    groups = {}
    for row in labels:
        length = sum(row["cost_tokens"]>threshold for threshold in (128,384))
        group = row["dataset"],row["V0"],row["V1"],length,row["stop"]
        location = row["prefix_id"],row["batch"],row["rollout_index"]
        digest = hashlib.sha256(repr(("VPR_S3_E001_BLIND_V1",location)).encode()).hexdigest()
        groups.setdefault(group,[]).append((digest,location))
    selected = {}
    for (dataset,v0,v1,length,stop),members in groups.items():
        for digest,location in sorted(members)[:4]:
            selected[digest] = {
                "path":list(location),
                "stratum":{"dataset":dataset,"V0":v0,"V1":v1,"length_index":length,"stop":stop,"denominator":len(members)},
                "human":"PENDING",
            }
    storage = run / "labels"
    actual = read(storage/"blind_admin_index.json")
    packets = read(storage/"blind_packets.json")
    require(len(actual) == len(packets) == len(selected) == read(storage/"COMPLETE.json")["blind_candidates"],
            "AUDIT_BLIND_DENOMINATOR")
    require({r["review_id"]:{k:v for k,v in r.items() if k!="review_id"} for r in actual} == selected,
            "AUDIT_BLIND_DRAW")
    require({p["review_id"] for p in packets} == set(selected)
            and all(set(p)=={"review_id","question","full_assistant_answer"} for p in packets),
            "AUDIT_BLIND_FIELDS")
    return {"human":"PENDING","nonempty_strata":len(groups),"blind_candidates":len(packets)}


def whole_run_rows(run, data, report, namespaces, anchors):
    stages, receipts = stage_receipts(run, report, data["qualified_gpu_uuid_sha256"], data)
    seed = (run / "seed.bin").read_bytes()
    require(len(seed) == 32 and hashlib.sha256(seed).hexdigest() == data["seed_sha256"], "SEED_COMMITMENT_CHANGED")
    label_path = run / "labels/labeled_score_dataset.json"
    labels = read(label_path) if label_path.exists() else []
    if labels:
        rec = read(run / "labels/COMPLETE.json")
        require(file_digest(label_path) == rec["labeled_dataset_sha256"] and len(labels) == rec["paths"] == 768,
                "LABEL_RECEIPT_DATA_CHANGED")
    labels_by_key = {(r["prefix_id"],r["batch"],r["rollout_index"]):r for r in labels}
    require(len(labels_by_key)==len(labels), "DUPLICATE_LABEL_COORDINATE")
    plan_rows = []
    for idx in range(32):
        for x in range(12):
            for batch in "AB":
                prefix = f"X{x:02}"
                key = f"{prefix}.{batch}.{idx:03}"
                gpu = data["qualified_gpu_uuid_sha256"][(x + idx) % 2]
                details = namespaces[prefix]
                row = {"route_id":key, "prefix_id":prefix, "batch":batch, "rollout_index":idx,
                       "dataset":details["dataset"], "device_sha256":gpu, "sample_status":"NOT_RUN",
                       "replay_status":"NOT_RUN", "score_status":"NOT_RUN", "label_status":"NOT_RUN"}
                places = {p:run/p/gpu/key for p in stages}
                for phase,place in places.items():
                    row[f"{phase}_result_sha256"] = sealed_digest(place, stages[phase], key)
                sample = verify_sample(places["sample"], data, details, seed, row, anchors[prefix][0]) if (places["sample"]/"journal.sqlite").exists() else None
                if row["sample_result_sha256"]:
                    require(sample is not None, "MISSING_SAMPLE_LEDGER")
                if row["replay_result_sha256"]:
                    require(sample is not None, "REPLAY_WITHOUT_SAMPLED_PATH")
                    verify_replay(read(places["replay"]/"result.json"), sample, row)
                if row["score_result_sha256"]:
                    require(row["replay_status"] == "PASS", "SCORE_WITHOUT_REPLAY")
                    vector = verify_score(read(places["score"]/"result.json"), sample, row)
                    label = labels_by_key.get((prefix,batch,idx))
                    if label is not None:
                        require(label["score"] == vector and label["device_sha256"] == gpu
                                and label["dataset"] == row["dataset"] and label["cost_tokens"] == row["cost_tokens"]
                                and label["stop"] == row["termination"] and label["human"] == "PENDING"
                                and type(label["V0"]) is type(label["V1"]) is bool
                                and (label["V0_version"],label["V1_version"]) == ("V0","CAL01-V1.0")
                                and label["gold_identity_sha256"] == anchors[prefix][1], "LABEL_PATH_OR_VERSION_MISMATCH")
                        for k in ("V0","V1","V0_status","V1_status","V0_version","V1_version","gold_identity_sha256","human"):
                            row[k] = label[k]
                        row["label_status"] = "PASS"
                plan_rows.append(row)
    streams = [r["sampling_stream_sha256"] for r in plan_rows if "sampling_stream_sha256" in r]
    require(len(streams) == len(set(streams)), "RNG_STREAM_REUSE")
    for phase in stages:
        count = sum(r[f"{phase}_status"] == "PASS" for r in plan_rows)
        receipt = stages[phase]
        if receipt:
            require(count == 768, "COVERAGE_DECLARATION_MISMATCH")
    return plan_rows, receipts, labels


def summary(rows):
    def count(key):
        return sum(r[key] == "PASS" for r in rows)

    committed = sum(r.get("sample_committed_tokens",0) for r in rows)
    q30 = sum(r.get("q30_tokens",0) for r in rows)
    return {"planned_paths":len(rows), "sample_complete_paths":count("sample_status"),
            "replay_complete_paths":count("replay_status"), "score_complete_paths":count("score_status"),
            "dual_label_paths":count("label_status"), "committed_tokens":committed,
            "sample_forward_attempts":sum(r.get("sample_forward_attempts",0) for r in rows),
            "sample_sealed_tokens":sum(r.get("cost_tokens",0) for r in rows),
            "replay_verified_tokens":sum(r.get("replay_tokens",0) for r in rows),
            "score_verified_positions":sum(r.get("score_positions",0) for r in rows),
            "replay_scalar_checks":sum(r.get("replay_scalar_checks",0) for r in rows),
            "q30_tokens":q30, "fraction_tokens":committed-q30,
            "fraction_rate":(committed-q30)/committed if committed else None,
            "mean_random_bits":sum(r.get("random_bits_consumed",0) for r in rows)/committed if committed else None,
            "exhausted_draws":sum(r.get("exhausted_draw",False) for r in rows),
            "pending_checkpoints":sum(r.get("pending_checkpoint",False) for r in rows),
            "seal_stop_counts":dict(Counter(r["termination"] for r in rows if "termination" in r)),
            "maximum_context":max((r.get("max_context_tokens",0) for r in rows),default=0)}


def save_csv(base, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (base / "rollout_audit.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(run, out, allow_running=False):
    job_status = read(run / "supervision/status.json")
    require(job_status["execution_commit"] == EXECUTION and job_status["run_id"] == run.name,
            "RUN_STATUS_IDENTITY_MISMATCH")
    require(allow_running or job_status["status"] in ("STOPPED", "EXECUTED_PENDING_REVIEW"), "RUN_ACTIVE")
    out.mkdir(mode=0o700)
    design = read(run / "source/research/S3_parameter_realizability/GEOMETRY_E001/design.json")
    path = run / "run_plan.json"
    data = read(path)
    data.update(plan_sha256=file_digest(path), namespace=design["data"]["namespace"])
    official = run / "source" / design["data"]["manifest"]
    require(file_digest(official) == data["prefix_manifest_sha256"] == design["data"]["sha256"],
            "FROZEN_PREFIX_MANIFEST")
    public = read(official)
    metadata = {r["prefix_id"]:r for r in public["prefixes"]}
    anchors = frozen_anchors(run, public)
    rows, receipts, labeled = whole_run_rows(run, data, job_status, metadata, anchors)
    blind = verify_blind_workpack(run,labeled) if labeled else {"human":"PENDING","status":"NOT_RUN"}
    totals = summary(rows)
    if "sample" in receipts:
        require(totals["sample_sealed_tokens"] == receipts["sample"]["tokens"], "SAMPLE_RECEIPT_TOKEN_COUNT")
    if "replay" in receipts:
        require(totals["replay_verified_tokens"] == receipts["replay"]["tokens"], "REPLAY_RECEIPT_TOKEN_COUNT")
    if "score" in receipts:
        require(totals["score_verified_positions"] == receipts["score"]["tokens"], "SCORE_RECEIPT_TOKEN_COUNT")
    save_csv(out, rows)
    stages = job_status["stages"]
    for stage in stages.values():
        stage.update(safe_result(stage))
    job_status.update(safe_result(job_status))
    job_status.update(totals=totals, receipts=receipts, human_calibration="PENDING",
                      G64_G128="NOT_RUN", training="NOT_RUN", persistent_update="NOT_RUN",
                      parameter_perturbation="NOT_RUN")
    commitment = read(run / "share/verified_github_publication.json")
    require(commitment["archive_commit"] == job_status["pre_sampling_archive_commit"]
            and commitment["seed_commitment_sha256"] == data["seed_commitment_sha256"],
            "AUDIT_PUBLIC_SEED_COMMITMENT_BINDING")
    job_status["verified_pre_sampling_publication"] = commitment
    job_status["stage_approvals"] = {
        f.stem:read(f) for f in sorted((run/"approval").glob("*.json")) if f.name!="decision.json"
    }
    previous = run/"supervision-preflight-001/status.json"
    if previous.exists():
        job_status["preflight_recovery"] = {
            "old_status":read(previous)["status"], "stop_utc":read(previous)["updated_utc"],
            "reason":"PowerShell RFC3339 fractional seconds exceeded the host Python ISO parser precision",
            "affected_scope":"Launcher parsing before GPU work", "new_tokens_before_fix":0,
            "plan_seed_and_execution_commit_unchanged":True, "prior_status_sha256":file_digest(previous)
        }
    write(out,"execution_status.json",job_status)
    write(out,"production_counts.json",totals)
    write(out,"independent_verification.json",{
        "scope":"CPU verification of preserved receipt, SQLite, PRNG, integer witness, path logp and Score evidence",
        "gpu_model_weights_recomputed":False, "independent_replay_rerun":False,
        "complete_receipts":receipts, "coverage":totals,
        "audited_rng_streams":sum("sampling_stream_sha256" in r for r in rows),
        "labeled_score_rows_verified":len(labeled), "blind_review_preparation":blind
    })
    if labeled:
        write(out,"labeled_score_dataset.json",labeled)
    science_path = run / "formal_analysis.json"
    if job_status["status"] == "EXECUTED_PENDING_REVIEW":
        require(len(labeled) == 768 and file_digest(science_path) == stages["S"]["analysis_sha256"], "FORMAL_H3_RECEIPT")
        write(out,"formal_analysis.json",read(science_path))
    if not allow_running:
        write(out,"raw_data_index.json",location_index(run))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.run.resolve(),args.output.resolve()),indent=2))
