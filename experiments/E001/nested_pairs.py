"""Paired cross-G changes on planned prefixes with shared question bootstrap draws."""

from collections import defaultdict
import hashlib
from itertools import combinations

import numpy as np

from vpr.io import seed_for
from vpr.statistics import interval


METRICS = {
    "A_success_cost_variance": ("A", "variance_success"),
    "B_success_cost_variance": ("B", "variance_success"),
    "u_A": ("fit_A", "frozen_u"),
    "u_B_independent": ("independent_frontier_B", "finite_tilt_u_B"),
    "fixed_tilt_B_KL_drift": ("fixed_tilt_B", "kl_drift_B_minus_A"),
    "fixed_tilt_B_ESS": ("fixed_tilt_B", "ess"),
    "independent_B_ESS": ("independent_frontier_B", "ess"),
    "same_budget_gain_A": ("fit_A", "gain"),
    "same_budget_gain_B": ("independent_frontier_B", "gain"),
    "same_budget_relative_gain_A": ("fit_A", "relative_gain"),
    "same_budget_relative_gain_B": ("independent_frontier_B", "relative_gain"),
}


def prefix_key(row):
    return row["dataset"], row["question_id"], row["prefix_id"]


def question_bootstrap_index(prefixes, repetitions, seed):
    questions = sorted({key[:2] for key in prefixes})
    groups = defaultdict(list)
    for index, (dataset, _) in enumerate(questions):
        groups[dataset].append(index)
    rng = np.random.default_rng(seed)
    indices = np.concatenate([rng.choice(group, (repetitions, len(group)), replace=True)
                              for group in groups.values()], axis=1)
    return questions, indices, all(len(group) >= 2 for group in groups.values())


def point_values(prefix, index):
    lookup = prefix["frontier"][index] | {"A": prefix["A"], "B": prefix["B"]}
    return {name: lookup[section].get(metric) if lookup[section] else None
            for name, (section, metric) in METRICS.items()}


def summarize_changes(old, new, keys, questions, draws, strata_ok, confidence):
    across_questions = defaultdict(list)
    paired = []
    for key in keys:
        before, after = old[key], new[key]
        if before is None or after is None:
            continue
        delta = after - before
        across_questions[key[:2]].append(delta)
        paired.append({"dataset": key[0], "question_id": key[1], "prefix_id": key[2], "delta": delta})
    values = np.array([float(np.mean(across_questions[key])) if key in across_questions else np.nan
                       for key in questions])
    num = int(np.isfinite(values).sum())
    samples = values[draws]
    counts = np.isfinite(samples).sum(axis=1)
    means = np.nansum(samples[counts > 0], axis=1) / counts[counts > 0]
    covered_by_dataset = defaultdict(int)
    for key in across_questions:
        covered_by_dataset[key[0]] += 1
    reported_ci = (interval(means, confidence) if strata_ok and num >= 2
                   and all(count >= 2 for count in covered_by_dataset.values()) and len(means) else None)
    n = len(keys)
    return {
        "low_available": sum(v is not None for v in old.values()),
        "high_available": sum(v is not None for v in new.values()),
        "common_prefixes": len(paired), "planned_prefixes": n, "common_questions": num,
        "low_plan_coverage": sum(v is not None for v in old.values()) / n if n else None,
        "high_plan_coverage": sum(v is not None for v in new.values()) / n if n else None,
        "paired_plan_coverage": len(paired) / n if n else None,
        "equal_question_mean_high_minus_low": float(np.nanmean(values)) if num else None,
        "question_cluster_ci": reported_ci, "bootstrap_draws_with_any_pair": int(len(means)),
        "per_prefix": paired,
    }


def compare_nested(config, per_scale):
    scales = sorted(per_scale)
    if len(scales) < 2:
        return {"comparisons": {}, "independent_replicates": False}
    options = config["analysis"]
    index = {g: {prefix_key(row): row for row in per_scale[g]} for g in scales}
    planned = sorted(index[scales[0]])
    if not planned or any(len(index[g]) != len(per_scale[g]) or sorted(index[g]) != planned for g in scales):
        raise ValueError("All nested sizes need the same unique planned-prefix inventory.")
    seed = seed_for(config["base_seed"], "cross_G_cluster_bootstrap")
    questions, draws, strata_ok = question_bootstrap_index(planned, options["clustered_bootstrap_repetitions"], seed)
    results = {}
    for low, high in combinations(scales, 2):
        budgets = {}
        for k, budget in enumerate(options["conditional_kl_nats"]):
            before = {key: point_values(index[low][key], k) for key in planned}
            after = {key: point_values(index[high][key], k) for key in planned}
            budgets[str(budget)] = {
                name: summarize_changes({key: before[key][name] for key in planned},
                                        {key: after[key][name] for key in planned},
                                        planned, questions, draws, strata_ok, options["confidence"])
                for name in METRICS
            }
        results[f"{low}_to_{high}"] = budgets
    return {"estimand": "higher minus lower G, equal question weight over common prefixes",
            "independent_replicates": False, "largest_G_is_empirical": True,
            "bootstrap": {"unit": "question stratified by dataset", "seed": seed, "common_draws": True,
                          "repetitions": len(draws), "question_order": questions,
                          "index_sha256": hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()},
            "comparisons": results}
