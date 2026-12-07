"""Describe coverage and estimate separate pilot effects for the two estimands."""

from collections import Counter, defaultdict
from functools import partial
import math

import numpy as np

from experiments.E001.coverage import ESTIMANDS, coverage_report, fraction
from vpr.io import seed_for
from vpr.statistics import clustered_summary, cross_validated_predictions, dual_batch_coverage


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
    samples_per_batch = config["generation"]["rollouts_per_batch"]
    minimum = options["min_success_per_batch"]
    return {
        "analysis_type": "exploratory_pilot",
        "primary_conditional_kl_nats": options["primary_kl_nats"],
        "question_folds": fold_by_question,
        "theoretical_dual_batch_success_count": {
            "samples_per_batch": samples_per_batch, "min_success_per_batch": minimum,
            "scope": "i.i.d. identical success probability and independent batches; count threshold only",
            "grid": [
                {"p": p, "probability_both_meet_count": dual_batch_coverage(p, samples_per_batch, minimum)}
                for p in options["coverage_success_grid"]
            ],
        },
        "by_conditional_kl_nats": {
            str(delta): analyze_budget(options, estimates, index, fold_by_question, config["base_seed"], delta)
            for index, delta in enumerate(options["conditional_kl_nats"])
        },
    }


def _column(records, field):
    return [(row["dataset"], row["question_id"], row[field]) for row in records]


def _predict(records, folds, summarize, *, relative):
    unit = "relative_gain" if relative else "gain"
    inputs = []
    for row in records:
        target = row[unit]
        if target is None:
            continue
        analytic = row["analytic_gain"]
        if relative:
            analytic = {key: value / row["mean"] if row["mean"] else None for key, value in analytic.items()}
        inputs.append(row | {"observed": target, "analytic": analytic})
    loss, improvement = defaultdict(list), []
    for row in cross_validated_predictions(inputs, folds):
        base = row["dataset"], row["question_id"]
        predictions = row["analytic"] | row["predictions"]
        errors = {key: value - row["observed"] for key, value in predictions.items() if value is not None}
        for key, error in errors.items():
            loss[key].append((*base, error))
        if {"Controls", "Controls+Variance"} <= errors.keys():
            improvement.append((*base, errors["Controls"] ** 2 - errors["Controls+Variance"] ** 2))
    return {
        "prefixes": len(inputs),
        "between_question_variance": summarize(_column(inputs, "observed"), variance=True),
        "errors": {
            key: {"MAE": summarize([(d, q, abs(e)) for d, q, e in values]),
                  "MSE": summarize([(d, q, e ** 2) for d, q, e in values])}
            for key, values in loss.items()
        },
        "delta_MSE_controls_minus_controls_plus_variance": summarize(improvement),
    }


def analyze_prefix_pairs(entries, options, analysis, unit, summarize, *, require_quality):
    pairs = defaultdict(dict)
    for row, point in entries:
        pairs[(row["dataset"], row["question_id"])][row["prefix_id"]] = (row, point)
    field = ESTIMANDS[analysis]
    reasons = Counter()
    effects, directions, ties_a, ties_b = [], [], 0, 0
    for (dataset, qid), prefixes in pairs.items():
        missing = [pid for pid in ("P1", "P2") if pid not in prefixes]
        if missing:
            reasons.update(f"{pid}_not_in_plan" for pid in missing)
            continue
        p1, p2 = prefixes["P1"], prefixes["P2"]
        failures = []
        for pid, (row, point) in (("P1", p1), ("P2", p2)):
            if not row["present"]:
                failures.append(f"{pid}_not_constructed")
            elif not row["fully_sampled"]:
                failures.append(f"{pid}_sampling_incomplete")
            elif point["fit_A"] is None or point[field] is None:
                failures.append(f"{pid}_frontier_unestimable")
            elif require_quality and not point["quality"][analysis]["passed"]:
                failures.extend(f"{pid}_{reason}" for reason in point["quality"][analysis]["exclusion_reasons"])
        if failures:
            reasons.update(failures)
            continue
        if (p1[0]["prefix_tokens"], p1[0]["remaining_budget"]) != (p2[0]["prefix_tokens"], p2[0]["remaining_budget"]):
            reasons["prefix_length_or_remaining_budget_mismatch"] += 1
            continue
        a1, a2 = (p[1]["fit_A"]["relative_gain"] for p in (p1, p2))
        b1, b2 = (p[1][field][unit] for p in (p1, p2))
        if None in (a1, a2, b1, b2):
            reasons["undefined_gain"] += 1
            continue
        tolerance = options["prefix_tie_tolerance"]
        if math.isclose(a1, a2, abs_tol=tolerance, rel_tol=0.):
            ties_a += 1
            continue
        difference = (b1 - b2) * (1. if a1 > a2 else -1.)
        tied_b = math.isclose(difference, 0., abs_tol=tolerance, rel_tol=0.)
        effects.append((dataset, qid, difference))
        directions.append((dataset, qid, not tied_b and difference > 0))
        ties_b += int(tied_b)
    return {
        "planned_question_pairs": len(pairs), "valid_pairs": len(effects),
        "A_tied_pairs": ties_a, "B_tied_pairs": ties_b,
        "B_direction_replication": fraction(sum(success for _, _, success in directions), len(effects)),
        "direction_replication_clustered": summarize(directions),
        "signed_B_paired_effect": summarize(effects),
        "missing_or_excluded_reasons": dict(sorted(reasons.items())),
    }


def _analyze_estimand(options, entries, analysis, folds, summarize):
    field = ESTIMANDS[analysis]
    candidates = []
    for row, point in entries:
        fit, observed = point["fit_A"], point[field]
        if fit is None or observed is None:
            continue
        a, b = row["A"], row["B"]
        relative = observed["relative_gain"]
        candidates.append({
            "dataset": row["dataset"], "question_id": row["question_id"],
            "cap": row["remaining_budget"], "mean": a["mean_success"],
            "success_probability": a["success_probability"], "variance": a["variance_success"],
            "gain": observed["gain"], "relative_gain": relative,
            "quality_pass": point["quality"][analysis]["passed"],
            "gain_gap": observed["gain_gap_B_minus_A"],
            "relative_gain_gap": observed["relative_gain_gap_B_minus_A"],
            "low_mass": b["low_cost_success_conditional_mass"],
            "low_mass_unconditional": b["low_cost_success_full_mass"],
            "recurring_low_tail": (
                a["low_cost_success_count"] >= 2 and b["low_cost_success_count"] >= 2
                and b["low_cost_success_conditional_mass"] >= options["meaningful_low_cost_conditional_mass"]
                and relative >= options["meaningful_relative_gain"]
            ) if relative is not None else None,
            "analytic_gain": {
                "Sample-Min": a["empirical_sample_min_gain"],
                "Local-Asymptotic": fit["local_asymptotic_gain"],
                "Exact-Empirical-Frontier": fit["gain"],
                "Reference-Zero": 0.,
            },
        })
    passed = [row for row in candidates if row["quality_pass"]]
    # Preserve diagnostics both before and after the quality filters.
    return {
        "coverage": coverage_report(entries, analysis, options),
        "effect_and_prediction_by_cohort": {
            name: {
                "relative_gain_B": summarize(_column(cohort, "relative_gain")),
                "low_cost_success_mass_B_conditional": summarize(_column(cohort, "low_mass")),
                "low_cost_success_mass_B_unconditional": summarize(_column(cohort, "low_mass_unconditional")),
                "joint_meaningful_gain_and_recurring_low_tail": summarize(_column(cohort, "recurring_low_tail")),
                "gain_gap_B_minus_A_tokens": summarize(_column(cohort, "gain_gap")),
                "gain_gap_B_minus_A_relative": summarize(_column(cohort, "relative_gain_gap")),
                "prediction_tokens": _predict(cohort, folds, summarize, relative=False),
                "prediction_relative": _predict(cohort, folds, summarize, relative=True),
            }
            for name, cohort in (("frontier_estimable", candidates), ("quality_pass", passed))
        },
        "H1_3_pairs": {
            name: {
                "relative_gain": analyze_prefix_pairs(entries, options, analysis, "relative_gain", summarize,
                                                       require_quality=gate),
                "absolute_gain_tokens": analyze_prefix_pairs(entries, options, analysis, "gain", summarize,
                                                               require_quality=gate),
            }
            for name, gate in (("quality_pass", True), ("frontier_estimable", False))
        },
    }


def analyze_budget(options, estimates, budget_index, fold_by_question, base_seed, delta):
    entries = [(row, row["frontier"][budget_index]) for row in estimates]
    return {
        analysis: _analyze_estimand(
            options, entries, analysis, fold_by_question,
            partial(clustered_summary, repetitions=options["clustered_bootstrap_repetitions"],
                    confidence=options["confidence"],
                    rng=np.random.default_rng(seed_for(base_seed, "cluster_ci", delta, analysis))),
        )
        for analysis in ESTIMANDS
    } | {"H1_3_primary": "independent_frontier.H1_3_pairs.quality_pass.relative_gain",
         "experimental_conclusion": None}
