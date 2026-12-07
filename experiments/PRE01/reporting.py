"""Produce descriptive PRE01 summaries and a reproducible bounded audit sample."""

from collections import Counter
from statistics import mean

from experiments.E001.coverage import ESTIMANDS, coverage_report
from vpr.io import seed_for


def summarize(config, questions, prefix_estimates, records):
    options = config["analysis"]
    coverage = {}
    for index, budget in enumerate(options["conditional_kl_nats"]):
        entries = [(row, row["frontier"][index]) for row in prefix_estimates]
        coverage[str(budget)] = {name: coverage_report(entries, name, options) for name in ESTIMANDS}
    grouped = {}
    for status in (True, False):
        sizes = [row["generated_tokens"] for row in records if row["correct"] == status]
        grouped["correct" if status else "incorrect"] = {
            "count": len(sizes), "mean_generated_tokens": mean(sizes) if sizes else None,
            "minimum": min(sizes) if sizes else None, "maximum": max(sizes) if sizes else None,
        }
    counts = grouped["correct"]["count"]
    by_question = []
    for question in questions:
        qid = question["question_id"]
        subset = [row for row in records if row["question_id"] == qid]
        by_question.append({"question_id": qid, "dataset": question["dataset"], "rollouts": len(subset),
                            "correct": sum(row["correct"] for row in subset),
                            "prefixes": [row for row in prefix_estimates if row["question_id"] == qid]})
    return {
        "experiment_id": "VPR-PRE01", "kind": "engineering_descriptives", "formal_e001": "NOT_RUN",
        "generated_rollouts": len(records), "correct_rollouts": counts,
        "observed_accuracy": counts / len(records) if records else None, "costs": grouped,
        "verification_status_counts": dict(Counter(row["verification_status"] for row in records)),
        "e001_quality_filters": "diagnostic_only",
        "hypothesis_tests": {"status": "NOT_RUN", "reason": "Six development questions; no confirmatory inference."},
        "cross_question_regression_and_ci": {"value": None, "reason": "Six development questions."},
        "coverage_by_conditional_kl": coverage, "by_question": by_question,
    }


def audit_rollouts(config, records):
    checks = {
        "correct": lambda r: r["correct"],
        "incorrect": lambda r: r["verification_status"] == "incorrect",
        "parse_failure": lambda r: r["verification_status"] not in {"correct", "incorrect"},
        "length_truncated": lambda r: r["finish_reason"] == "length",
    }
    chosen, status = {}, {}
    for category, qualifies in checks.items():
        available = sorted((r for r in records if qualifies(r)),
                           key=lambda r: (seed_for(config["base_seed"], "public_audit", category, r["seed"]), r["seed"]))
        status[category] = {"status": "OBSERVED" if available else "NOT_OBSERVED",
                            "eligible": len(available), "selected": min(2, len(available))}
        for record in available[:2]:
            seed = record["seed"]
            if seed not in chosen:
                chosen[seed] = {
                    key: record[key] for key in (
                        "dataset", "question_id", "prefix_id", "batch_id", "rollout_id", "response_text",
                        "generated_tokens", "finish_reason", "verification_status", "correct",
                        "ground_truth", "extracted_answer",
                    )
                } | {"assistant_prefix_text": record["assistant_context"]["assistant_prefix_text"],
                     "assistant_full_text": record["assistant_context"]["assistant_full_text"], "categories": []}
            chosen[seed]["categories"].append(category)
    return list(chosen.values()), status
