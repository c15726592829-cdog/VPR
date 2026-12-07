"""Draw a blinded calibration sample from an existing verified rollout inventory."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from vpr.io import read_config, rows, seed_for, write_rows
from vpr.statistics import numeric_band


ROOT = Path(__file__).resolve().parents[2]


def verdict_band(record):
    status = record["verification_status"]
    if status == "correct":
        return "auto_correct"
    if status == "gold_unparseable":
        return "gold_unparseable"
    if status == "answer_missing":
        return "missing_answer"
    if record["dataset"] == "math" and status in {
        "incorrect", "answer_unparseable", "verification_timeout", "verification_error",
    }:
        return "math_symbolic_failure"
    return "auto_incorrect" if status == "incorrect" else "parse_failure"


def draw_calibration_sample(config, questions, records):
    """Sample uniformly in disjoint strata by a precommitted pseudorandom rank."""
    options = config["verifier_calibration"]
    base_seed = config["base_seed"]
    full_questions = {}
    for question in questions:
        key = question["dataset"], question["question_id"]
        if key in full_questions:
            raise ValueError(f"Duplicate calibration question: {key}.")
        full_questions[key] = question["question"]
    strata = defaultdict(list)
    seen = set()
    for record in records:
        key = tuple(record[field] for field in ("run_id", "dataset", "question_id", "prefix_id", "batch_id", "rollout_id"))
        if key in seen or key[1:3] not in full_questions:
            raise ValueError(f"Duplicate rollout or unknown calibration question: {key}.")
        seen.add(key)
        length = numeric_band(record["generated_tokens"], options["length_breaks_tokens"])
        stratum = (record["dataset"], length, verdict_band(record), record["finish_reason"])
        strata[stratum].append((key, record))
    if options["per_stratum"] <= 0:
        raise ValueError("The calibration stratum sample size must be positive.")

    blind, linkage, ids = [], [], set()
    for stratum, group in sorted(strata.items()):
        size = len(group)
        selected = sorted(group, key=lambda item: (seed_for(base_seed, "review_draw", *item[0]), item[0]))
        sampled = min(size, options["per_stratum"])
        for key, record in selected[:sampled]:
            review_id = f"{seed_for(base_seed, 'review_id', *key):016x}"
            if review_id in ids:
                raise ValueError("Calibration review ID collision.")
            ids.add(review_id)
            blind.append({
                "review_id": review_id, "question": full_questions[key[1:3]],
                "response_text": record["response_text"], "ground_truth": record["ground_truth"],
            })
            linkage.append({
                "review_id": review_id,
                "rollout_key": list(key),
                "stratum": list(stratum),
                "generated_tokens": record["generated_tokens"],
                "automatic_status": record["verification_status"],
                "automatic_correct": record["correct"],
                "population_count": size, "sample_count": sampled,
                "inclusion_probability": sampled / size,
                "sampling_weight": size / sampled,
            })
    blind.sort(key=lambda row: seed_for(base_seed, "review_queue_order", row["review_id"]))
    return blind, linkage


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--blinded-dir", type=Path, required=True)
    parser.add_argument("--restricted-dir", type=Path, required=True)
    args = parser.parse_args()
    blinded, restricted = args.blinded_dir.resolve(), args.restricted_dir.resolve()
    if blinded == restricted or any(path.is_relative_to(ROOT) for path in (blinded, restricted)):
        parser.error("Use distinct reviewer and restricted data directories outside the Git repository.")
    queue, linkage = draw_calibration_sample(read_config(args.config), rows(args.questions), rows(args.rollouts))
    write_rows(blinded / "review_queue.jsonl", queue)
    write_rows(restricted / "review_linkage.jsonl", linkage)
