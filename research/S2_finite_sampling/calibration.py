"""Generate a text-free sampling manifest and optionally build private reviewer packets."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .e001 import ROOT


IDENTITY = ("run_id", "dataset", "question_id", "prefix_id", "batch_id", "rollout_id")
VERDICTS = ("correct", "incorrect", "indeterminate")


def identity(row):
    return tuple(row[field] for field in IDENTITY[:-1]) + (int(row["rollout_id"]),)


def sample(rows, settings):
    groups = defaultdict(list)
    for row in rows:
        v0, v1 = (row[label + "_correct"] == "True" for label in ("V0", "V1"))
        verdict = "both_correct" if v0 and v1 else ("V0_only" if v0 else "V1_only" if v1 else "neither")
        length = int(np.searchsorted(settings["length_upper_bounds"], row["generated_tokens"], side="left"))
        stratum = row["dataset"], verdict, length, row["finish_reason"] != "eos"
        groups[stratum].append(row)
    strata = sorted(groups)
    allocations = {s: min(len(groups[s]), settings["min_per_nonempty_stratum"]) for s in strata}
    target = min(settings["target"], len(rows))
    if sum(allocations.values()) > target:
        raise ValueError("Candidate target is smaller than the total minimum allocation.")
    while sum(allocations.values()) < target:
        s = max((s for s in strata if allocations[s] < len(groups[s])),
                key=lambda s: np.sqrt(len(groups[s])) / (1 + allocations[s]))
        allocations[s] += 1
    rng = np.random.default_rng(settings["seed"])
    linkage = []
    for s in strata:
        group = sorted(groups[s], key=identity)
        size, take = len(group), allocations[s]
        for index in rng.choice(size, take, replace=False):
            row = group[index]
            k = identity(row)
            digest = hashlib.sha256(json.dumps([settings["seed"], *k]).encode()).hexdigest()
            linkage.append({
                "review_id": digest[:24], "rollout_key": k, "stratum": s, "population": size, "sample": take,
                "inclusion_probability": take / size, "generated_tokens": row["generated_tokens"],
                "finish_reason": row["finish_reason"], "verifier_status": {
                    v: row[v + "_verification_status"] for v in ("V0", "V1")
                },
            })
    rng.shuffle(linkage)
    if len({item["review_id"] for item in linkage}) != target:
        raise ValueError("Repeated review identifier.")
    frame = [{"stratum": s, "population": len(groups[s]), "sample": allocations[s]} for s in strata]
    return {"status": "CANDIDATE_PENDING_REVIEW", "human_labels": "PENDING", "design": settings,
            "frame": frame, "sample": linkage}


def materialize(entries, records, questions):
    """Join only requested source rows and whitelist what a blinded reviewer sees."""
    lookup = {tuple(e["rollout_key"]): e["review_id"] for e in entries}
    question_text = {(row["dataset"], row["question_id"]): row["question"] for row in questions}
    packet = {}
    for row in records:
        k = identity(row)
        if k not in lookup:
            continue
        review_id = lookup[k]
        if review_id in packet:
            raise ValueError("Duplicate selected rollout in the private source.")
        text = row["assistant_context"]["assistant_full_text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Selected rollout lacks full assistant text.")
        packet[review_id] = {
            "review_id": review_id, "question": question_text[(row["dataset"], row["question_id"])],
            "assistant_response": text,
        }
    if len(packet) != len(entries):
        raise ValueError("Selected rollout missing from the private source.")
    return [packet[e["review_id"]] for e in entries]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--private-rollouts", type=Path, required=True)
    parser.add_argument("--private-questions", type=Path, required=True)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    output = args.private_output.resolve()
    if output.is_relative_to(ROOT):
        parser.error("Reviewer packets must be written outside the research checkout.")
    selected = json.loads(args.sample.read_text(encoding="utf-8"))["sample"]
    with args.private_rollouts.open(encoding="utf-8") as a, args.private_questions.open(encoding="utf-8") as b:
        packet = materialize(selected, map(json.loads, a), map(json.loads, b))
    with output.open("x", encoding="utf-8") as saved:
        for row in packet:
            saved.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
