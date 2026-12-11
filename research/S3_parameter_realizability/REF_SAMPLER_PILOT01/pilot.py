"""Separately approved reference sampler pilot. Nothing executes on import."""
import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import time

from .certified_cdf import certified_draw, enclose_fast_cpu, enclose_fast_h20, enclose_fraction
from .primal_gate import Position, ScoreGateError, VerifiedPath, calculate_scores, fp64_bits, history_sha256


DESIGN = Path(__file__).with_name("design.json")
ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "validation/RQ03_S3_PRE02_EXEC02"
APPROVAL = {
    "certify": "ALLOW_CERTIFY_H20",
    "sample": "ALLOW_PILOT_GENERATE",
    "replay": "ALLOW_PILOT_REPLAY",
    "score": "ALLOW_PILOT_SCORE64",
}
PREREQUISITES = {"certify": (), "sample": ("certify",), "replay": ("sample",), "score": ("sample", "replay")}
MAX_TOKENS = 1024
EOS = {151645, 151643}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def read(path):
    return json.loads(path.read_bytes())


def write(path, contents):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((json.dumps(contents, indent=2, allow_nan=False) + "\n").encode())
    tmp.replace(path)


def digest_file(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest(reader)


def _digest(reader):
    result = hashlib.sha256()
    for block in iter(lambda: reader.read(1024 * 1024), b""):
        result.update(block)
    return result.hexdigest()


def approval_for(path, stage, commit, design_hash):
    record = read(path)
    require(record.get("status") == "APPROVED" and record.get("scope") == APPROVAL[stage],
            "APPROVAL_REQUIRED_FOR_THIS_STAGE")
    require(record["approval_id"] and record["design_sha256"] == design_hash
            and record["execution_commit"] == commit and re.fullmatch(r"[0-9a-f]{40}", commit),
            "APPROVAL_BINDING_MISMATCH")
    require(record["gpu_count"] == 1 and str(record["physical_gpu_index"]) == os.environ.get("CUDA_VISIBLE_DEVICES")
            and record["driver"] and record["driver"] == os.environ.get("EXEC01_DRIVER"),
            "APPROVED_DEVICE_MISMATCH")
    begin = datetime.fromisoformat(record["not_before_utc"].replace("Z", "+00:00"))
    expiry = datetime.fromisoformat(record["expires_utc"].replace("Z", "+00:00"))
    now = datetime.now(timezone.utc)
    require(begin.utcoffset() == expiry.utcoffset() == timedelta(0) and
            begin <= now < expiry, "OUTSIDE_APPROVED_WINDOW")
    require(record["max_seconds"] > 0 and record["initial_free_gib"] >= 32 and
            record["stop_free_gib"] >= 4 and record["allocator_gib"] > 0, "INVALID_APPROVED_LIMITS")
    return record, time.monotonic() + min(record["max_seconds"], (expiry-now).total_seconds())


def verify_checkout(commit):
    actual = subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()
    require(actual == commit, "APPROVED_CHECKOUT_MISMATCH")
    result = subprocess.run(("git", "diff", "--quiet", "HEAD", "--"), cwd=ROOT, check=False)
    require(result.returncode == 0, "TRACKED_EXECUTION_FILES_CHANGED")


def read_receipt(root, name, design_hash, commit):
    directory = root / name
    receipt = read(directory / "COMPLETE.json")
    require(receipt["stage"] == name and receipt["status"] == "PASS" and
            receipt["design_sha256"] == design_hash and receipt["execution_commit"] == commit,
            "PREREQUISITE_RECEIPT_MISMATCH")
    files = receipt["artifact_sha256"]
    payloads = {
        "certify": {"certification.json"},
        "sample": {f"{name}.json" for name in read(DESIGN)["pilot"]["path_order"]},
        "replay": {f"{name}.json" for name in read(DESIGN)["pilot"]["path_order"]},
    }
    require(set(files) == {"weights.json", "inputs.json"} | payloads[name],
            "PREREQUISITE_ARTIFACT_COVERAGE_MISMATCH")
    for filename, sha in files.items():
        require(re.fullmatch(r"[A-Za-z0-9_.-]+\.json", filename) and digest_file(directory/filename) == sha,
                "PREREQUISITE_ARTIFACT_MISMATCH")
    return receipt


def prefix_table(records):
    return {x["path_id"]: (tuple(x["prompt"]), tuple(x["suffix"])) for x in records}


def stop_kind(continuation):
    if not continuation or len(continuation) > MAX_TOKENS or any(x in EOS for x in continuation[:-1]):
        raise ValueError("INVALID_STOP_HISTORY")
    if continuation[-1] in EOS:
        return "eos"
    return "length" if len(continuation) == MAX_TOKENS else "pending"


def proof_row(offset, history, target, raw, logp, certificate):
    return {"offset": offset, "history_sha256": history_sha256(history),
            "target": target, "logits_sha256": hashlib.sha256(raw).hexdigest(),
            "logp_bits": fp64_bits(logp), "certificate": certificate}


def retain_logits(out, path_id, offset, data):
    raw = out / "restricted_logits"
    raw.mkdir(mode=0o700, exist_ok=True)
    name = f"{path_id}.{offset:04}.f32"
    target = raw / name
    temp = target.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(target)
    return {"offset": offset, "restricted_basename": name, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


def check_same_envelope(fast, fine):
    # Independent exact arithmetic can provide a tighter envelope. Compare each
    # term (not a float conversion of normalized masses).
    left, right = 1 << fast.precision, 1 << fine.precision
    for i in range(1, len(fast.lower)):
        require((fast.lower[i] - fast.lower[i-1]) * right <=
                (fine.lower[i] - fine.lower[i-1]) * left and
                (fine.upper[i] - fine.upper[i-1]) * left <=
                (fast.upper[i] - fast.upper[i-1]) * right, "FRACTION_ENVELOPE_NOT_CONTAINED")


def certify(ctx):
    # No bit stream and no token is emitted in this stage.
    design, out, budget = (ctx[k] for k in ("design", "out", "budget"))
    spec = design["certification"]
    results = []
    anchors = read(OLD / "gpu" / "restricted_reference.json")
    for route in spec["probes_in_order"]:
        prompt, suffix = ctx["prefixes"][route]
        for offset in (0, (len(suffix)-1)//2, len(suffix)-1):
            anchor, = (x for x in anchors if (x["path"], x["offset"]) == (route, offset))
            t = time.perf_counter()
            raw, _ = ctx["forward"]((prompt + suffix)[:len(prompt) + offset])
            model_time = time.perf_counter() - t
            require(hashlib.sha256(raw).hexdigest() == anchor["historical_sha256"], "EXEC02_ANCHOR_MISMATCH")
            t = time.perf_counter()
            cuda = enclose_fast_h20(raw, budget.device)
            cuda_time = time.perf_counter() - t
            budget()
            t = time.perf_counter()
            host = enclose_fast_cpu(raw)
            host_time = time.perf_counter() - t
            require(cuda == host, "H20_CPU_WORD_INTERVAL_MISMATCH")
            cells = spec["diagnostic_bit_cells_per_position"]
            bits = spec["diagnostic_uniform_bits"]
            witnesses = [cuda.witness(((2*i+1) << bits) // (2*cells), bits) for i in range(cells)]
            high_precision_seconds = None
            hi = spec["high_precision_position"]
            if (route, offset) == (hi["path"], hi["offset"]):
                t = time.perf_counter()
                check_same_envelope(cuda, enclose_fraction(raw, hi["precision_bits"], budget))
                high_precision_seconds = time.perf_counter() - t
            raw_index = retain_logits(out, route, offset, raw)
            results.append({"raw_logit_index": raw_index, "path": route, "offset": offset, "vocabulary": len(cuda.lower)-1,
                            "logits_sha256": anchor["historical_sha256"], "q30_arrays_exact": True,
                            "normalizer_lower": cuda.lower[-1], "normalizer_upper": cuda.upper[-1],
                            "cells_certified": sum(w is not None for w in witnesses),
                            "cells_unresolved": sum(w is None for w in witnesses),
                            "model_seconds": model_time, "h20_certificate_seconds": cuda_time,
                            "cpu_crosscheck_seconds": host_time, "cpu_fraction_seconds": high_precision_seconds})
            write(out/"certification.json", results)
    require(len(results) == spec["positions"], "INCOMPLETE_REAL_CERTIFICATION")
    return ["certification.json"]


def streams(ctx, seed_file):
    from research.S3_parameter_realizability.PRE02_EXEC02.certified_sampler import RandomBits

    seed = seed_file.read_bytes()
    seed_hash = hashlib.sha256(seed).hexdigest()
    require(len(seed) == 32 and seed_hash == ctx["approval"]["seed_sha256"], "SEED_BINDING_MISMATCH")
    for path_id in ctx["design"]["pilot"]["path_order"]:
        route, batch_and_index = path_id.split(".")
        prompt, _ = ctx["prefixes"][route]
        yield path_id, prompt, RandomBits(seed, ctx["design"]["task_id"], history_sha256(prompt),
                                         batch_and_index[0], int(batch_and_index[1:]))


def timed_draw(ctx, raw, stream, cursor, enclose, checkpoint=None):
    started = time.perf_counter()
    kwargs = {} if checkpoint is None else {"checkpoint": checkpoint}
    try:
        proof = certified_draw(raw, stream, cursor, enclose, ctx["budget"], **kwargs)
    finally:
        ctx["phase_seconds"]["certificate_total"] += time.perf_counter() - started
    kind = proof.get("method", "UNRESOLVED")
    ctx["certificate_counts"][kind] += 1
    return proof


def generate(ctx):
    artifacts = []
    for path_id, prompt, stream in streams(ctx, ctx["seed_file"]):
        private_path = ctx["out"] / f"{path_id}.json"
        suffix, evidence, retained, cursor = [], [], [], 0
        for offset in range(MAX_TOKENS):
            hist = prompt + tuple(suffix)
            raw, logps = ctx["forward"](hist)
            def pending(cell):
                write(ctx["out"] / "inflight.json", {"status": "PENDING", "path_id": path_id,
                      "offset": offset, "history_sha256": history_sha256(hist),
                      "logits_sha256": hashlib.sha256(raw).hexdigest(), "uniform_cell": cell})

            proof = timed_draw(ctx, raw, stream, cursor,
                               lambda row: enclose_fast_h20(row, ctx["budget"].device),
                               checkpoint=pending)
            if "token_id" not in proof:
                write(ctx["out"] / "unresolved.json", {"path_id": path_id, "offset": offset,
                      "history_sha256": history_sha256(hist), "proof": proof})
                raise ValueError("UNRESOLVED_DRAW_NO_RESAMPLING")
            target = proof["token_id"]
            row = proof_row(offset, hist, target, raw, float(logps[target]), proof)
            write(ctx["out"] / f"{path_id}.step{offset:04}.json", row)
            ctx["counters"]["committed_generated_tokens"] += 1
            write(ctx["out"] / "inflight.json", {"status": "COMMITTED", "path_id": path_id, "offset": offset})
            suffix.append(target)
            evidence.append(row)
            if offset == 0:
                retained.append(retain_logits(ctx["out"], path_id, offset, raw))
            cursor = proof["bit_end"]
            if target in EOS:
                break
        if len(suffix)>1:
            retained.append(retain_logits(ctx["out"], path_id, len(suffix)-1, raw))
        write(private_path, {"path_id": path_id, "prompt": prompt, "continuation": suffix,
                             "raw_logit_index": retained,
                             "positions": evidence, "termination": stop_kind(suffix),
                             "path_logp": math.fsum(struct.unpack("<d", bytes.fromhex(x["logp_bits"]))[0]
                                                   for x in evidence),
                             "verifier_labels": "PENDING_SEPARATE_CPU_ANNOTATION"})
        artifacts.append(private_path.name)
    return artifacts


def replay(ctx):
    artifacts = []
    for path_id, prompt, stream in streams(ctx, ctx["seed_file"]):
        old = read(ctx["root"]/"sample"/f"{path_id}.json")
        T = len(old["continuation"])
        require(tuple(old["prompt"]) == prompt and T == len(old["positions"]) and
                stop_kind(old["continuation"]) == old["termination"] in {"eos", "length"},
                "RECORDED_STOP_OR_PREFIX_MISMATCH")
        positions, retained, cursor = [], [], 0
        for i, target in enumerate(old["continuation"]):
            hist = prompt + tuple(old["continuation"][:i])
            raw, logps = ctx["forward"](hist)
            proof = timed_draw(ctx, raw, stream, cursor, enclose_fast_cpu)
            require(proof.get("token_id") == target, "REPLAY_DRAW_MISMATCH")
            actual = proof_row(i, hist, target, raw, float(logps[target]), proof)
            require(actual == old["positions"][i], "REPLAY_PRIMAL_OR_PROOF_MISMATCH")
            cursor = proof["bit_end"]
            positions.append(actual)
            if i in {0, (T-1)//2, T-1}:
                retained.append(retain_logits(ctx["out"], path_id, i, raw))
        path_logp = math.fsum(struct.unpack("<d", bytes.fromhex(x["logp_bits"]))[0] for x in positions)
        require(fp64_bits(path_logp) == fp64_bits(old["path_logp"]), "REPLAY_PATH_LOGP_MISMATCH")
        name = f"{path_id}.json"
        write(ctx["out"]/name, {"path_id": path_id, "positions": positions, "path_logp": path_logp,
                               "sample_file_sha256": digest_file(ctx["root"]/"sample"/name),
                               "raw_logit_index": retained})
        artifacts.append(name)
    return artifacts


def bindings(rows):
    return tuple(Position(row["offset"], row["history_sha256"], row["logits_sha256"],
                          row["target"], row["logp_bits"]) for row in rows)


def score(ctx):
    from .score_backend import make_vjp_preparer

    plan, checks, paths = ctx["design"]["pilot"]["path_order"], [], []
    for path_id in plan:
        file = ctx["root"]/"sample"/f"{path_id}.json"
        fresh = read(ctx["root"]/"replay"/file.name)
        require(fresh["sample_file_sha256"] == digest_file(file) and fresh["path_id"] == path_id,
                "REPLAY_SAMPLE_BINDING_MISMATCH")
        live = read(file)
        paths.append(VerifiedPath(live["path_id"], tuple(live["prompt"]), tuple(live["continuation"]),
                                  bindings(live["positions"]), bindings(fresh["positions"])))
    final_offsets = {p.path_id: len(p.continuation)-1 for p in paths}
    prepare, hashes = make_vjp_preparer(ctx["model"], ctx["score_spec"], ctx["budget"].device,
                                        ctx["budget"], final_offsets, checks, ctx["phase_seconds"])
    maximum = sum(len(p.continuation) for p in paths)
    def counted_prepare(*args):
        require(ctx["counters"]["ad_primals"] < maximum <= 4096, "AD_POSITION_BUDGET_EXCEEDED")
        ctx["counters"]["ad_primals"] += 1
        prepared = prepare(*args)

        def reverse():
            ctx["counters"]["pullbacks"] += 1
            return prepared.pullback_all_directions()

        return replace(prepared, pullback_all_directions=reverse)
    values = calculate_scores(paths, plan, counted_prepare)
    require(len(checks) == sum(min(2, len(p.continuation)) for p in paths), "MISSING_INDEPENDENT_PROJECTIONS")
    # Defer publication, including completed paths, until the final weight check.
    ctx["unpublished_score"] = {"paths": values, "direction_hashes": hashes, "independent_projections": checks}
    return ["production_score.json"]


WORK = {"certify": certify, "sample": generate, "replay": replay, "score": score}


def run(args):
    design_hash = digest_file(DESIGN)
    record, deadline = approval_for(args.authorization, args.stage, args.execution_commit, design_hash)
    verify_checkout(args.execution_commit)
    parent_hashes = {}
    for name in PREREQUISITES[args.stage]:
        parent = read_receipt(args.result_root, name, design_hash, args.execution_commit)
        inherited = parent["resource"]
        require(inherited["physical_index"] == record["physical_gpu_index"]
                and inherited["driver"] == record["driver"], "PILOT_REFERENCE_DEVICE_DIFFERS")
        parent_hashes[name] = digest_file(args.result_root/name/"COMPLETE.json")
    # The seed is required only for sampling and replay, and is bound in both approvals.
    if args.stage in ("sample", "replay"):
        require(args.seed_file is not None and digest_file(args.seed_file) == record["seed_sha256"],
                "FROZEN_PRIVATE_SEED_REQUIRED")
    if args.stage == "replay":
        sample = read(args.result_root/"sample"/"COMPLETE.json")
        require(sample["seed_sha256"] == record["seed_sha256"], "REPLAY_SEED_DIFFERS_FROM_SAMPLE")

    # No model or GPU libraries are imported before checking stage-specific authorization.
    import torch
    from research.S3_parameter_realizability.PRE02_EXEC01.forward import preflight
    from research.S3_parameter_realizability.PRE02_EXEC01.kernels import cpu_logits, logprobs, prefix_logits
    from research.S3_parameter_realizability.PRE02_EXEC01.runtime import Budget, ResourceStop, fingerprint, load_reference

    started = time.monotonic()
    out = args.result_root / args.stage
    out.mkdir(mode=0o700, exist_ok=False)
    counters = {"model_forwards": 0, "ad_primals": 0, "pullbacks": 0,
                "committed_generated_tokens": 0, "training_steps": 0, "persistent_parameter_updates": 0}
    phase_seconds, certificate_counts = Counter(), Counter()
    budget = None
    receipt = {"stage": args.stage, "status": "STARTED", "design_sha256": design_hash,
               "authorization_sha256": digest_file(args.authorization),
               "execution_commit": args.execution_commit, "approval_id": record["approval_id"],
               "prerequisites_sha256": parent_hashes,
               "phase_seconds": phase_seconds, "certificate_counts": certificate_counts}
    try:
        spec, assets, records = preflight(args.e001_source, args.model_snapshot)
        write(out / "inputs.json", assets)
        name = spec["score_validation"]["parameter"]
        budget = Budget(record, deadline)
        model, weights = load_reference(args.model_snapshot, spec["reference"], name, budget)
        old = read(OLD/"gpu"/"reference_weight_manifest.json")
        require(weights["bf16_source"] == old["bf16_source"] and
                weights["promoted_fp32"] == old["promoted_fp32"], "FP32_REFERENCE_CHANGED")
        require(all(len(row["prompt"]) + MAX_TOKENS - 1 <= model.config.max_position_embeddings
                    for row in records if row["path_id"] in ("O1", "O5")), "PILOT_CONTEXT_WINDOW_EXCEEDED")
        write(out / "weights_before.json", weights)
        maximum = 18 if args.stage == "certify" else 4096

        def forward(history):
            budget()
            require(counters["model_forwards"] < maximum, "FORWARD_BUDGET_EXCEEDED")
            began = time.perf_counter()
            source = torch.tensor([history], dtype=torch.long, device=budget.device)
            counters["model_forwards"] += 1
            with torch.inference_mode():
                raw = prefix_logits(model, source)
                require(raw.ndim == 1 and len(raw) == 151936, "UNEXPECTED_VOCABULARY")
                byte_row, logp = cpu_logits(raw).tobytes(), logprobs(raw)
                torch.cuda.synchronize(budget.device)
            phase_seconds["canonical_forward_and_logp"] += time.perf_counter() - began
            return byte_row, logp

        context = dict(design=read(DESIGN), budget=budget, out=out, root=args.result_root, approval=record,
                       seed_file=args.seed_file, model=model, prefixes=prefix_table(records), forward=forward,
                       score_spec=spec["score_validation"], counters=counters,
                       phase_seconds=phase_seconds, certificate_counts=certificate_counts)
        files = WORK[args.stage](context)
        budget()
        weights["device_fp32_after"] = fingerprint(model, name)
        budget()
        write(out/"weights.json", weights)
        require(weights["device_fp32_after"] == weights["device_fp32_before"], "WEIGHTS_CHANGED")
        if args.stage == "score":
            write(out/"production_score.json", context["unpublished_score"])
        if args.stage in ("sample", "replay"):
            receipt["seed_sha256"] = record["seed_sha256"]
        if args.stage == "sample":
            require(counters["committed_generated_tokens"] == sum(len(read(out/f)["continuation"]) for f in files),
                    "COMMITTED_GENERATION_COUNTER_MISMATCH")
        receipt.update(status="PASS", artifact_sha256={f:digest_file(out/f) for f in [*files,"weights.json","inputs.json"]})
        receipt.update(counters=counters, elapsed_seconds=time.monotonic()-started,
                       resource=budget.snapshot())
        write(out/"COMPLETE.json", receipt)
    except ResourceStop as error:
        receipt.update(status="RESOURCE_BLOCKED", reason=str(error))
        raise
    except torch.cuda.OutOfMemoryError:
        receipt.update(status="RESOURCE_BLOCKED", reason="CUDA_ALLOCATOR_OOM")
        raise
    except ScoreGateError as error:
        receipt.update(status="STOPPED_SCORE_GATE_FAILED", reason=error.code,
                       path_id=error.path_id, offset=error.offset)
        raise
    except Exception as error:
        receipt.update(status="STOPPED", reason=str(error) if isinstance(error, ValueError) else type(error).__name__)
        raise
    finally:
        receipt.update(counters=counters, elapsed_seconds=time.monotonic()-started,
                       resource=budget.snapshot() if budget else None)
        write(out/"execution_status.json", receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=tuple(WORK))
    for field in ("authorization", "result-root", "e001-source", "model-snapshot"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--execution-commit", required=True)
    p.add_argument("--seed-file", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
