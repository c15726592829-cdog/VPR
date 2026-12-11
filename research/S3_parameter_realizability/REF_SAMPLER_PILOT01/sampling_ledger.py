"""Audit a completed or interrupted private C2 ledger without running a model."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

from research.S3_parameter_realizability.PRE02_EXEC02.certified_sampler import RandomBits

from .certified_cdf import BIT_SCHEDULE, VOCAB_LIMIT
from .primal_gate import history_sha256


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def bit_prefix(stream, start, bits):
    value = 0
    for i in range(start, start + bits):
        value = (value << 1) | stream.bit(i)
    return value


def verify_cell(cell, stream, cursor):
    bits = cell["uniform_bits"]
    require(bits in BIT_SCHEDULE and cell["bit_start"] == cursor and cell["bit_end"] == cursor + bits
            and cell["stream_sha256"] == stream.identity
            and cell["uniform_numerator"] == bit_prefix(stream, cursor, bits), "LEDGER_STREAM_OR_CURSOR_MISMATCH")


def verify_witness(row):
    cert = row["certificate"]
    bits = cert["uniform_bits"]
    n, denominator = cert["uniform_numerator"], 1 << bits
    lo, hi = cert["normalizer_lower"], cert["normalizer_upper"]
    left, right = cert["upper_left_numerator"], cert["lower_right_numerator"]
    mode, precision = cert["method"], cert["weight_precision"]
    require((bits == BIT_SCHEDULE[0] and mode == "Q30" and precision == 30) or
            (bits in BIT_SCHEDULE[1:] and mode == "FRACTION" and precision == 2 * bits + 32),
            "LEDGER_CERTIFICATE_PRECISION_MISMATCH")
    require(type(row["target"]) is int and 0 <= row["target"] < VOCAB_LIMIT and row["target"] == cert["token_id"]
            and lo >= 1 << precision and hi >= lo and left >= 0 and 0 <= right <= hi
            and 0 <= n < denominator and left * denominator <= n * lo
            and (n+1) * hi <= right * denominator, "LEDGER_INVALID_COMMITTED_CERTIFICATE")


def verify_step(row, prompt, tokens, offset, stream, cursor):
    require(row["offset"] == offset and row["history_sha256"] == history_sha256(prompt + tuple(tokens))
            and re.fullmatch(r"[0-9a-f]{64}", row["logits_sha256"]), "LEDGER_HISTORY_OR_LOGITS_MISMATCH")
    logp = struct.unpack("<d", bytes.fromhex(row["logp_bits"]))[0]
    require(float("-inf") < logp <= 0, "LEDGER_INVALID_LOGP")
    verify_cell(row["certificate"], stream, cursor)
    verify_witness(row)


def audit(directory, seed):
    plan = read(directory / "sampling_plan.json")
    require(len(seed) == 32 and hashlib.sha256(seed).hexdigest() == plan["seed_sha256"], "LEDGER_SEED_MISMATCH")
    inflight = read(directory / "inflight.json") if (directory / "inflight.json").exists() else None
    unresolved = read(directory / "unresolved.json") if (directory / "unresolved.json").exists() else None
    stop, limit = set(plan["eos"]), plan["max_tokens_per_path"]
    seen, paths, found_inflight = set(), [], False
    prior_complete = True
    for route in plan["paths"]:
        path_id, prompt = route["path_id"], tuple(route["prompt"])
        batch = path_id.partition(".")[2]
        stream = RandomBits(seed, plan["namespace"], history_sha256(prompt), batch[0], int(batch[1:]))
        require(stream.identity == route["stream_sha256"], "LEDGER_STREAM_IDENTITY_MISMATCH")
        tokens, positions, cursor = [], [], 0
        cursors = [cursor]
        for step in sorted(directory.glob(f"{path_id}.step*.json")):
            offset = len(tokens)
            require(prior_complete and step.name == f"{path_id}.step{offset:04}.json" and offset < limit
                    and (not tokens or tokens[-1] not in stop), "LEDGER_COMMITTED_SEQUENCE_MISMATCH")
            seen.add(step.name)
            row = read(step)
            verify_step(row, prompt, tokens, offset, stream, cursor)
            tokens.append(row["target"])
            positions.append(row)
            cursor = row["certificate"]["bit_end"]
            cursors.append(cursor)
        complete = bool(tokens) and (tokens[-1] in stop or len(tokens) == limit)
        prior_complete = prior_complete and complete
        manifest_path = directory / f"{path_id}.json"
        if manifest_path.exists():
            manifest = read(manifest_path)
            require(complete and manifest["path_id"] == path_id and tuple(manifest["prompt"]) == prompt
                    and manifest["continuation"] == tokens and manifest["positions"] == positions,
                    "LEDGER_PATH_MANIFEST_MISMATCH")
        if inflight is not None and inflight["path_id"] == path_id:
            found_inflight = True
            offset = inflight["offset"]
            require(0 <= offset <= len(tokens), "LEDGER_ACTIVE_OFFSET_MISMATCH")
            if inflight["status"] == "PENDING":
                history = prompt + tuple(tokens[:offset])
                require(inflight["history_sha256"] == history_sha256(history)
                        and re.fullmatch(r"[0-9a-f]{64}", inflight["logits_sha256"]), "LEDGER_ACTIVE_HISTORY_MISMATCH")
                verify_cell(inflight["uniform_cell"], stream, cursors[offset])
                if offset < len(positions):
                    cert = positions[offset]["certificate"]
                    require(inflight["logits_sha256"] == positions[offset]["logits_sha256"]
                            and all(inflight["uniform_cell"][key] == cert[key] for key in inflight["uniform_cell"]),
                            "LEDGER_STALE_MARKER_MISMATCH")
                if unresolved is not None:
                    require(offset == len(tokens) and unresolved["path_id"] == path_id and unresolved["offset"] == offset
                            and unresolved["history_sha256"] == inflight["history_sha256"]
                            and unresolved["proof"]["status"] == "UNRESOLVED"
                            and all(unresolved["proof"][key] == value for key, value in inflight["uniform_cell"].items()),
                            "LEDGER_UNRESOLVED_MARKER_MISMATCH")
            else:
                require(inflight["status"] == "COMMITTED" and offset == len(tokens) - 1,
                        "LEDGER_COMMITTED_MARKER_MISMATCH")
        paths.append({"path_id": path_id, "tokens_committed": len(tokens), "bits_committed": cursor,
                      "current_history_sha256": history_sha256(prompt + tuple(tokens)),
                      "stop": "eos" if tokens and tokens[-1] in stop else "length" if complete else "incomplete",
                      "has_final_path_manifest": manifest_path.exists()})
    require(seen == {x.name for x in directory.glob("*.step*.json")} and
            (inflight is None or found_inflight), "LEDGER_UNREGISTERED_EVIDENCE")
    state = directory / "execution_status.json"
    return {"paths": paths, "total_committed_tokens": len(seen),
            "pending_record_exists": inflight is not None and inflight["status"] == "PENDING",
            "unresolved_record_exists": unresolved is not None, "stage_state_available": state.exists(),
            "model_calls": 0, "generation_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", required=True, type=Path)
    parser.add_argument("--private-seed", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.sample_dir, args.private_seed.read_bytes())
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
