"""Independently audit server receipts and export only text-free numeric evidence."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct

from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import enclose_fast_cpu, enclose_fraction
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import (
    APPROVAL, DESIGN, EXEC01_DESIGN, OLD, check_same_envelope, digest_file, read, require, stop_kind, write,
)
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.sampling_ledger import audit as audit_sampling


def maybe(path):
    return read(path) if path.is_file() else None


def scoped_receipts(run, exec01, approval):
    stages = {}
    clean = ("stage", "status", "counters", "phase_seconds", "certificate_counts", "elapsed_seconds",
             "wall_start_utc", "execution_commit", "design_sha256", "exec01_design_sha256", "authorization_sha256",
             "extra_jvp_max_calls", "approval_id", "prerequisites_sha256", "gpu_uuid_sha256", "resource",
             "preflight_host_available_bytes", "preflight_disk_available_bytes", "seed_sha256", "path_id", "offset")
    for stage, scope in APPROVAL.items():
        base = run/"stages"/stage
        ctl = run/f"launch_{stage}"
        launch = maybe(ctl/"launcher_result.json")
        state = maybe(base/"execution_status.json")
        complete = maybe(base/"COMPLETE.json")
        selected = maybe(ctl/"inventory.json")
        permit = maybe(ctl/"approval.json")
        report = {k: state[k] for k in clean if state and k in state}
        report.update(scope=scope, authorized=approval["scopes"].get(scope) == "APPROVED", stage=stage,
                      launcher=launch, status=(state or launch or {}).get("status", "NOT_RUN"),
                      gpu_inventory=selected, stage_limit_seconds=exec01["resource"]["max_gpu_seconds"][stage],
                      receipt_verified=False)
        if permit:
            report["approval_window"] = {k: permit[k] for k in ("not_before_utc", "expires_utc", "max_seconds",
                                       "allocator_gib", "initial_free_gib", "stop_free_gib", "extra_jvp_max_calls")}
            require(permit["scope"] == scope and permit["status"] == "APPROVED", "AUDIT_WRONG_APPROVAL")
        if state and state.get("reason"):
            reason = state["reason"]
            report["reason"] = reason if re.fullmatch("[A-Z0-9_]{1,100}", reason) else "SEE_RESTRICTED_FAILURE_LOG"
        if state and state.get("detail"):
            report["fail_detail"] = state["detail"]
        if complete:
            require(report["status"] == "PASS" and launch["exit_code"] == 0 and permit is not None,
                    "AUDIT_STAGE_RECEIPT_OR_EXIT_DISAGREES")
            require(complete["status"] == "PASS" and complete["execution_commit"] == approval["execution_commit"]
                    and complete["design_sha256"] == approval["design_sha256"] == digest_file(DESIGN)
                    and complete["exec01_design_sha256"] == approval["exec01_design_sha256"] == digest_file(EXEC01_DESIGN)
                    and complete["authorization_sha256"] == digest_file(ctl/"approval.json")
                    and complete["gpu_uuid_sha256"] == selected["selected"]["uuid_sha256"], "AUDIT_SCOPE_OR_DEVICE")
            for name, sha in complete["artifact_sha256"].items():
                require(digest_file(base/name) == sha, "AUDIT_COMPLETED_ARTIFACT_MISMATCH")
            for name, sha in complete["prerequisites_sha256"].items():
                require(digest_file(run/"stages"/name/"COMPLETE.json") == sha, "AUDIT_PREREQUISITE_MISMATCH")
            counters = complete["counters"]
            require(sum(counters[k] for k in ("training_steps", "persistent_parameter_updates")) == 0
                    and (stage == "sample" or counters["committed_generated_tokens"] == 0)
                    and (stage == "score" or counters["ad_primals"] == counters["pullbacks"] == counters["jvp_calls"] == 0),
                    "AUDIT_OUTSIDE_SCOPE")
            weights = read(base/"weights.json")
            require(weights["promoted_fp32"] == weights["device_fp32_before"] == weights["device_fp32_after"],
                    "AUDIT_WEIGHT_CHANGED")
            report.update(receipt_verified=True, receipt_sha256=digest_file(base/"COMPLETE.json"),
                          input_manifest=read(base/"inputs.json"), weights=weights)
        stages[stage] = report
    devices = {(s["resource"]["physical_index"], s["resource"]["driver"], s["gpu_uuid_sha256"])
               for s in stages.values() if s["receipt_verified"]}
    require(len(devices) <= 1, "AUDIT_STAGE_DEVICE_DIFFERS")
    return stages


def verify_c1(directory, spec, done):
    rows = maybe(directory/"certification.json") or []
    anchors = {(r["path"], r["offset"]): r["historical_sha256"]
               for r in read(OLD/"gpu/restricted_reference.json")}
    keys = [(r["path"], r["offset"]) for r in rows]
    require(len(set(keys)) == len(keys) and set(keys) <= anchors.keys(), "AUDIT_INVALID_ANCHOR_KEY")
    audited, fraction_checks = 0, 0
    results = []
    for r in rows:
        p = r["raw_logit_index"]
        raw = (directory/"restricted_logits"/p["restricted_basename"]).read_bytes()
        key = r["path"], r["offset"]
        sha = hashlib.sha256(raw).hexdigest()
        require(len(raw) == p["bytes"] == 4*spec["reference"]["vocabulary"] and
                sha == p["sha256"] == r["logits_sha256"] and r["expected_logits_sha256"] == anchors[key],
                "AUDIT_ANCHOR_BYTES_MISMATCH")
        if r["status"] == "PASS":
            require(sha == anchors[key] and r["q30_arrays_exact"], "AUDIT_CERTIFICATION_GATE_MISMATCH")
            cpu = enclose_fast_cpu(raw)
            require((cpu.lower[-1], cpu.upper[-1]) == (r["normalizer_lower"], r["normalizer_upper"]),
                    "AUDIT_C1_NORMALIZER_MISMATCH")
            n, bits = spec["certification"]["diagnostic_bit_cells_per_position"], spec["certification"]["diagnostic_uniform_bits"]
            decisions = [cpu.witness(((2*i+1) << bits) // (2*n), bits) is not None for i in range(n)]
            require(decisions == r["diagnostic_cells_status"] and sum(decisions) == r["cells_certified"]
                    and n-sum(decisions) == r["cells_unresolved"], "AUDIT_C1_DIAGNOSTIC_CELLS")
            if r["cpu_fraction_seconds"] is not None:
                require(key == ("O5", 0) and r["fraction_precision"] == 96
                        and r["fraction_weights_checked"] == spec["reference"]["vocabulary"],
                        "AUDIT_C1_FRACTION_SCOPE_MISMATCH")
                check_same_envelope(cpu, enclose_fraction(raw, 96))
                fraction_checks += r["fraction_weights_checked"]
            audited += 1
        public = {k: value for k, value in r.items() if k not in ("raw_logit_index", "reason")}
        public["raw_logits_sha256"] = p["sha256"]
        results.append(public)
    if done:
        require(audited == len(anchors) == spec["certification"]["positions"] and
                fraction_checks == spec["reference"]["vocabulary"], "AUDIT_INCOMPLETE_C1")
    return {"records": results, "independent_cpu_positions": audited, "independent_96_bit_weights": fraction_checks,
            "certified_cells": sum(r.get("cells_certified", 0) for r in rows),
            "unresolved_cells": sum(r.get("cells_unresolved", 0) for r in rows)}


def fp64_logp(record):
    return struct.unpack("<d", bytes.fromhex(record["logp_bits"]))[0]


def compare_paths(run, spec, stages):
    c2, c3 = run/"stages/sample", run/"stages/replay"
    plan = c2/"sampling_plan.json"
    ledger = audit_sampling(c2, (run/"seed.bin").read_bytes()) if plan.is_file() else None
    summary, methods, counts_by_bits = [], Counter(), Counter()
    planned = spec["pilot"]["path_order"]
    sample_total = replay_total = 0
    for i, key in enumerate(planned):
        item = {"path_id": key, "sampler_status": "NOT_RUN", "replay_status": "NOT_RUN"}
        if ledger:
            item.update(ledger["paths"][i])
            parts = [read(f) for f in sorted(c2.glob(f"{key}.step*.json"))]
            sample_total += len(parts)
            for row in parts:
                cert = row["certificate"]
                methods[cert["method"]] += 1
                counts_by_bits[cert["uniform_bits"]] += 1
            if parts:
                item.update(sampler_status="INCOMPLETE", bits_per_token=item["bits_committed"]/len(parts))
        f2, f3 = c2/f"{key}.json", c3/f"{key}.json"
        if f2.exists():
            raw = read(f2)
            total = math.fsum(fp64_logp(r) for r in raw["positions"])
            require(total == raw["path_logp"] and stop_kind(raw["continuation"]) == item["stop"] == raw["termination"],
                    "AUDIT_C2_LOGP_OR_TERMINATION")
            item.update(sampler_status="PASS", sample_sha256=digest_file(f2), path_logp=total,
                        logp_sum_recomputed=True, prefix_tokens=len(raw["prompt"]),
                        sampling_elapsed_seconds=raw["elapsed_seconds"], verifier_labels=raw["verifier_labels"])
        if f3.exists():
            replay = read(f3)
            require(item["sampler_status"] == "PASS" and item["sample_sha256"] == replay["sample_file_sha256"]
                    and replay["positions"] == raw["positions"] and
                    math.fsum(fp64_logp(r) for r in replay["positions"]) == replay["path_logp"] == item["path_logp"],
                    "AUDIT_C3_REPLAY_DISAGREEMENT")
            replay_total += len(replay["positions"])
            item.update(replay_status="PASS", replay_sha256=digest_file(f3),
                        replay_elapsed_seconds=replay["elapsed_seconds"])
        summary.append(item)
    if stages["sample"]["receipt_verified"]:
        require(all(r["sampler_status"] == "PASS" for r in summary)
                and sample_total == stages["sample"]["counters"]["committed_generated_tokens"],
                "AUDIT_C2_EXPECTED_COVERAGE")
    if stages["replay"]["receipt_verified"]:
        require(all(r["replay_status"] == "PASS" for r in summary)
                and replay_total == sample_total == stages["replay"]["counters"]["model_forwards"],
                "AUDIT_C3_EXPECTED_COVERAGE")
    active = maybe(c2/"inflight.json")
    pending = None
    if active and active["status"] == "PENDING":
        cell = active["uniform_cell"]
        pending = {k: active[k] for k in ("path_id", "offset", "history_sha256", "logits_sha256")}
        pending.update(bits=cell["uniform_bits"], bit_start=cell["bit_start"], bit_end=cell["bit_end"],
                       cell_sha256=hashlib.sha256(json.dumps(cell, sort_keys=True).encode()).hexdigest())
    disagreement = maybe(c3/"replay_mismatch.json")
    replay_failure = None
    if disagreement is not None:
        expected, actual = disagreement["expected"], disagreement["actual"]
        replay_failure = {"path_id": disagreement["path_id"], "offset": disagreement["offset"],
                          "hashes_match": expected["logits_sha256"] == actual["logits_sha256"],
                          "logp_bits_match": expected["logp_bits"] == actual["logp_bits"],
                          "witness_matches": expected["certificate"] == actual["certificate"]}
    return {"paths": summary, "committed_tokens": sample_total, "replayed_positions": replay_total,
            "certificate_methods": dict(methods), "bits_histogram": dict(sorted(counts_by_bits.items())),
            "mean_bits": (sum(steps*bits for bits, steps in counts_by_bits.items())/sample_total if sample_total else None),
            "ledger_audit_executed": ledger is not None, "pending": pending,
            "unresolved_record": (c2/"unresolved.json").is_file(), "replay_failure": replay_failure}


def verify_c4(run, stages, paths):
    score = run/"stages/score/production_score.json"
    if not stages["score"]["receipt_verified"]:
        return {"status": "NOT_ACCEPTED", "paths": {}, "jvp_checks": [],
                "unaccepted_file_retained_privately": score.exists()}
    data = read(score)
    directions = list(range(1, 65))
    checks = data["independent_projections"]
    by_path, endpoints = {}, set()
    for item in paths["paths"]:
        path_id = item["path_id"]
        got = data["paths"][path_id]
        reference = read(run/"stages/replay"/f"{path_id}.json")["positions"]
        ledger = got["position_ledger"]
        require(len(ledger) == got["positions_verified"] == item["tokens_committed"] and got["direction_ids"] == directions,
                "AUDIT_SCORE_POSITION_OR_DIRECTION_COVERAGE")
        for row, ref in zip(ledger, reference, strict=True):
            require(all(row[k] == ref[k] for k in ("offset", "history_sha256", "logits_sha256", "logp_bits"))
                    and len(row["projection_values"]) == 64 and all(map(math.isfinite, row["projection_values"])),
                    "AUDIT_SCORE_PRIMAL_OR_VECTOR")
        require([math.fsum(row["projection_values"][j] for row in ledger) for j in range(64)] == got["score"],
                "AUDIT_SCORE_SUM_MISMATCH")
        endpoints |= {(path_id, 0), (path_id, len(ledger)-1)}
        by_path[path_id] = {"positions_verified": len(ledger), "score": got["score"]}
    require(len(checks) == len(endpoints) and {(r["path_id"], r["offset"]) for r in checks} == endpoints
            and all(r["directions"] == 64 and math.isfinite(r["max_abs"]) for r in checks), "AUDIT_CPU_PROJECTION_SCOPE")
    jvp = data["jvp_checks"]
    expected = {(p, i, j) for p, i in endpoints for j in (8, 48)} if stages["score"]["extra_jvp_max_calls"] else set()
    require(len(jvp) == len(expected) == stages["score"]["counters"]["jvp_calls"] and
            {(r["path_id"], r["offset"], r["direction"]) for r in jvp} == expected, "AUDIT_JVP_SCOPE")
    for row in jvp:
        v, j = row["vjp"], row["jvp"]
        point = data["paths"][row["path_id"]]["position_ledger"][row["offset"]]
        require(v == point["projection_values"][row["direction"]-1] and row["logits_sha256"] == point["logits_sha256"]
                and abs(v-j) == row["abs_error"] <= row["tolerance"] == 1e-4+0.01*max(abs(v), abs(j)),
                "AUDIT_JVP_LOCAL_COMPARISON")
    return {"status": "PASS", "jvp_status": data["jvp_status"], "paths": by_path, "direction_ids": directions,
            "jvp_checks": jvp, "independent_projections": checks, "direction_hashes": data["direction_hashes"]}


def index_raw(run):
    for name in APPROVAL:
        file = run/f"{name}_launcher.log"
        if file.is_file():
            yield {"artifact": file.name, "bytes": file.stat().st_size, "sha256": digest_file(file)}
    for root in (run/"stages", run/"launch_certify", run/"launch_sample", run/"launch_replay", run/"launch_score"):
        if root.is_dir():
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    yield {"artifact": file.relative_to(run).as_posix(), "bytes": file.stat().st_size,
                           "sha256": digest_file(file)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    plan, exec01, approval = read(DESIGN), read(EXEC01_DESIGN), read(a.run/"authority.json")
    states = scoped_receipts(a.run, exec01, approval)
    c1 = verify_c1(a.run/"stages/certify", plan, states["certify"]["receipt_verified"])
    paths = compare_paths(a.run, plan, states)
    scores = verify_c4(a.run, states, paths)
    a.output.mkdir(mode=0o700, exist_ok=False)
    write(a.output/"numerical_results.json", {"run_id": a.run.name, "execution_commit": approval["execution_commit"],
          "stage_records": states, "c1_certification": c1, "c2_c3_paths": paths, "c4_score": scores})
    write(a.output/"raw_data_index.json", {"status": "RESTRICTED_METADATA_ONLY", "files": list(index_raw(a.run))})
    print("Independent numeric archive assembled; no model was loaded.")


if __name__ == "__main__":
    main()
