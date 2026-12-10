"""Materialize REVIEW01's blind queue inside the authorized E001 storage boundary."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile


IDENTITY = ("run_id", "dataset", "question_id", "prefix_id", "batch_id", "rollout_id")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        yield from map(json.loads, source)


def queue(entries, verified_rollouts, question_rows):
    by_key = {tuple(entry["rollout_key"]): entry["review_id"] for entry in entries}
    if len(by_key) != len(entries) or len(set(by_key.values())) != len(entries):
        raise ValueError("Duplicate sample entry or review ID.")
    questions = {}
    for question in question_rows:
        key = question["dataset"], question["question_id"]
        if key in questions:
            raise ValueError("Duplicate private question.")
        questions[key] = question["question"]
    output = {}
    for rec in verified_rollouts:
        k = tuple(rec[field] for field in IDENTITY)
        if k not in by_key:
            continue
        review_id = by_key[k]
        if review_id in output:
            raise ValueError("Duplicate private rollout.")
        question = questions[k[1:3]]
        response = rec["assistant_context"]["assistant_full_text"]
        if not all(isinstance(x, str) and x.strip() for x in (question, response)):
            raise ValueError("Missing private question or full assistant response.")
        output[review_id] = {"review_id": review_id, "question": question, "assistant_response": response}
    if len(output) != len(entries):
        raise ValueError("Incomplete blind queue.")
    return [output[entry["review_id"]] for entry in entries]


def save_private(path, records):
    directory = path.parent
    directory.mkdir(mode=0o700, exist_ok=True)
    s = directory.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or stat.S_IMODE(s.st_mode) != 0o700:
        raise PermissionError("Destination must be an owner-only private directory.")
    with tempfile.NamedTemporaryFile(dir=directory, mode="wb") as scratch:
        for record in records:
            scratch.write((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        scratch.flush()
        generated = digest(Path(scratch.name))
        try:
            os.link(scratch.name, path)
        except FileExistsError:
            s = path.lstat()
            if (not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid()
                    or stat.S_IMODE(s.st_mode) != 0o600 or digest(path) != generated):
                raise
        os.fsync(scratch.fileno())
    s = path.stat()
    return {"private_packet_sha256": generated, "bytes": s.st_size,
            "directory_mode": "0700", "file_mode": "0600"}


def main(embedded=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--private-rollouts", type=Path, required=True)
    parser.add_argument("--private-questions", type=Path, required=True)
    parser.add_argument("--rollouts-sha256", required=True)
    parser.add_argument("--questions-sha256", required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    if args.sample is None and embedded is None:
        parser.error("Supply the archived text-free sampling manifest.")
    if (digest(args.private_rollouts) != args.rollouts_sha256
            or digest(args.private_questions) != args.questions_sha256):
        raise ValueError("Frozen E001 private source digest mismatch.")
    source = embedded if embedded is not None else json.loads(args.sample.read_text(encoding="utf-8"))
    if "sample" not in source or source["human_labels"] != "PENDING":
        raise ValueError("Expected the frozen E001 human-review candidate.")
    output = args.private_output
    if output.parent.resolve() == args.private_rollouts.resolve().parent:
        raise ValueError("Reviewer packet must be separated from immutable E001 source evidence.")
    records = queue(source["sample"], read_rows(args.private_rollouts), read_rows(args.private_questions))
    info = save_private(output, records)
    print(json.dumps(info | {"status": "PRIVATE_BLIND_PACKET_PREPARED", "records": len(records),
                             "human_labels": "PENDING", "raw_source_hashes_match": True,
                             "reviewer_fields": ["review_id", "question", "assistant_response"]}))


if __name__ == "__main__":
    main()
