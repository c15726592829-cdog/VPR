"""Compute grouped pilot effect sizes and predictive comparisons at each KL budget."""

from collections import defaultdict

import numpy as np

from vpr.io import seed_for
from vpr.statistics import clustered_summary, cross_validated_predictions


def analyze(config, estimates):
    options = config["analysis"]
    estimates = list(estimates)
    if not estimates:
        raise ValueError("No planned prefixes.")
    question_groups = defaultdict(set)
    for row in estimates:
        question_groups[row["dataset"]].add(row["question_id"])
    fold_by_question = {
        question: index % options["folds"]
        for dataset, group in question_groups.items()
        for index, question in enumerate(sorted(group, key=lambda q: seed_for(config["base_seed"], "fold", dataset, q)))
    }
    summaries = {}
    for budget_index, delta in enumerate(options["conditional_kl_nats"]):
        rng = np.random.default_rng(seed_for(config["base_seed"], "cluster_ci", delta))
        summaries[str(delta)] = analyze_budget(options, estimates, budget_index, fold_by_question, rng)
    return {
        "analysis_type": "exploratory_pilot",
        "primary_conditional_kl_nats": options["primary_kl_nats"],
        "question_folds": fold_by_question,
        "by_conditional_kl_nats": summaries,
    }


def analyze_budget(options, estimates, budget_index, fold_by_question, rng):
    def summarize(items, **kwargs):
        return clustered_summary(items, options["clustered_bootstrap_repetitions"], options["confidence"], rng, **kwargs)

    common, candidates, pairs, excluded, unexplained = [], [], defaultdict(dict), defaultdict(int), []
    for row in estimates:
        dataset, qid, pid = row["dataset"], row["question_id"], row["prefix_id"]
        point = row["frontier"][budget_index]
        base = (dataset, qid)
        common.append((*base, point["eligible"]))
        for flag in point["flags"]:
            excluded[flag] += 1
        if not point["eligible"]:
            continue
        fit, validation = point["fit_A"], point["validation_B"]
        a, b = row["A"], row["B"]
        observed = validation["gain"]
        relative = validation["relative_gain"]
        candidates.append({
            "dataset": dataset, "question_id": qid, "prefix_id": pid,
            "cap": row["remaining_budget"], "mean": a["mean_success"],
            "success_probability": a["success_probability"], "variance": a["variance_success"],
            "observed": observed, "relative_gain": relative,
            "gain_gap": validation["relative_gain_gap_B_minus_A"],
            "low_mass": b["low_cost_success_conditional_mass"],
            "recurring_low_tail": (
                a["low_cost_success_count"] >= 2 and b["low_cost_success_count"] >= 2
                and b["low_cost_success_conditional_mass"] >= options["meaningful_low_cost_conditional_mass"]
                and relative >= options["meaningful_relative_gain"]
            ),
            "analytic": {
                "Sample-Min": a["empirical_sample_min_gain"],
                "Local-Asymptotic": fit["local_asymptotic_gain"],
                "Exact-Empirical-Frontier": fit["gain"],
                "Reference-Zero": 0.,
            },
        })
        pairs[base][pid] = (row["prefix_tokens"], row["remaining_budget"], fit["gain"], observed)
    for (dataset, qid), pair in pairs.items():
        if {"P1", "P2"} <= pair.keys():
            p1, p2 = pair["P1"], pair["P2"]
            if p1[:2] != p2[:2] or p1[2] == p2[2]:
                continue
            unexplained.append((dataset, qid, float(np.sign(p1[2] - p2[2])) * (p1[3] - p2[3])))
    predicted = cross_validated_predictions(candidates, fold_by_question)
    loss, with_variance = defaultdict(list), []
    for row in predicted:
        base = row["dataset"], row["question_id"]
        values = row["analytic"] | row["predictions"]
        errors = {name: (value - row["observed"]) ** 2 for name, value in values.items() if value is not None}
        for name, error in errors.items():
            loss[name].append((*base, error))
        if {"Controls", "Controls+Variance"} <= errors.keys():
            with_variance.append((*base, errors["Controls"] - errors["Controls+Variance"]))

    def observations(key):
        return [(row["dataset"], row["question_id"], row[key]) for row in candidates]

    return {
        "planned_prefixes": len(estimates),
        "sampled_prefixes": sum(row["present"] for row in estimates),
        "eligible_prefixes": len(candidates),
        "unestimable_prefixes": sum(row["frontier"][budget_index]["validation_B"] is None for row in estimates),
        "unestimable_fraction": sum(row["frontier"][budget_index]["validation_B"] is None for row in estimates) / len(estimates),
        "excluded_reason_counts": dict(excluded),
        "usable_fraction_all_planned": summarize(common),
        "H1_1_relative_gain_B": summarize(observations("relative_gain")),
        "H1_1_low_success_cost_conditional_mass_B": summarize(observations("low_mass")),
        "H1_1_joint_threshold_rate_eligible": summarize(observations("recurring_low_tail")),
        "gap_B_minus_A_relative_gain": summarize(observations("gain_gap")),
        "H1_2_between_question_variance_of_gain_B": summarize(observations("observed"), variance=True),
        "H1_2_gain_prediction_MSE": {name: summarize(values) for name, values in loss.items()},
        "H1_2_delta_MSE_with_variance": summarize(with_variance),
        "H1_3_A_signed_matched_B_difference": summarize(unexplained),
        "experimental_conclusion": None,
    }
