"""Estimate fixed-tilt validation and same-budget frontiers on disjoint batches."""

from collections import defaultdict
import math

import numpy as np

from vpr.frontier import SuccessCosts
from vpr.io import seed_for
from vpr.statistics import conditional_intervals, wilson


def describe(batch, low_cost_cutoff, confidence):
    count = len(batch)
    success = [row["generated_tokens"] for row in batch if row["correct"]]
    failed = [row["generated_tokens"] for row in batch if not row["correct"]]
    eos = sum(row["finish_reason"] == "eos" for row in batch)
    parse_failed = sum(row["verification_status"] not in {"correct", "incorrect"} for row in batch)
    low_count = sum(cost <= low_cost_cutoff for cost in success) if low_cost_cutoff is not None else None
    return {
        "sample_count": count,
        "correct_count": len(success),
        "incorrect_count": len(failed),
        "success_probability": len(success) / count if count else None,
        "success_probability_ci": wilson(len(success), count, confidence),
        "answer_parse_failure_fraction": parse_failed / count if count else None,
        "gold_unparseable_count": sum(row["verification_status"] == "gold_unparseable" for row in batch),
        "eos_fraction": eos / count if count else None,
        "length_fraction": (count - eos) / count if count else None,
        "mean_all": float(np.mean(success + failed)) if count else None,
        "mean_success": float(np.mean(success)) if success else None,
        "mean_failure": float(np.mean(failed)) if failed else None,
        "variance_success": float(np.var(success)) if len(success) >= 2 else None,
        "minimum_success": min(success) if success else None,
        "maximum_success": max(success) if success else None,
        "quantiles_success": np.quantile(success, [.1, .25, .5, .75, .9]).tolist() if success else None,
        "empirical_sample_min_gain": float(np.mean(success) - min(success)) if len(success) >= 2 else None,
        "low_cost_cutoff": low_cost_cutoff,
        "low_cost_success_count": low_count,
        "low_cost_success_conditional_mass": low_count / len(success) if low_count is not None and success else None,
        "low_cost_success_full_mass": low_count / count if low_count is not None and count else None,
        "low_cost_success_conditional_mass_ci": wilson(low_count, len(success), confidence)
        if low_count is not None else None,
    }, success


def fixed_tilt_validation(options, reference_a, reference_b, fit_a, p_b, rng):
    """Analysis A. Accept a frozen tilt from A and do not call the B solver."""
    u_a = fit_a.frozen_u
    _, kl_a, gain_a = reference_a.tilt(u_a)
    weights, kl_b, gain_b = reference_b.tilt(u_a)
    ess = 1. / float(weights @ weights)
    rho_a = gain_a / reference_a.mean if reference_a.mean else None
    rho_b = gain_b / reference_b.mean if reference_b.mean else None
    return {
        "frozen_u_A": u_a,
        "actual_conditional_kl_A": kl_a,
        "actual_conditional_kl_B": kl_b,
        "kl_drift_B_minus_A": kl_b - kl_a,
        "full_path_kl_B": kl_b * p_b,
        "gain_A_at_frozen_u": gain_a,
        "relative_gain_A_at_frozen_u": rho_a,
        "gain": gain_b,
        "gain_gap_B_minus_A": gain_b - gain_a,
        "relative_gain": rho_b,
        "relative_gain_gap_B_minus_A": rho_b - rho_a if rho_b is not None and rho_a is not None else None,
        "ess": ess,
        "relative_ess": ess / len(weights),
        "intervals_conditional_on_fit_and_success_count": conditional_intervals(
            reference_b.cost, u_a, options["conditional_bootstrap_repetitions"], options["confidence"], rng,
        ),
    }


def independent_frontier(reference_b, delta, fit_a, p_b):
    """Analysis B. Refit only to measure empirical repeatability at the same KL budget."""
    fit_b = reference_b.solve(delta)
    weights = reference_b.frontier_weights(fit_b)
    ess = 1. / float(weights @ weights)
    return {
        "status": fit_b.status,
        "finite_tilt_u_B": fit_b.frozen_u,
        "conditional_kl": fit_b.conditional_kl,
        "saturation_kl": fit_b.saturation_kl,
        "full_path_kl_B": p_b * fit_b.conditional_kl,
        "gain": fit_b.gain,
        "relative_gain": fit_b.relative_gain,
        "gain_gap_B_minus_A": fit_b.gain - fit_a.gain if fit_a is not None else None,
        "relative_gain_gap_B_minus_A": fit_b.relative_gain - fit_a.relative_gain
        if fit_a is not None and fit_b.relative_gain is not None and fit_a.relative_gain is not None else None,
        "ess": ess,
        "relative_ess": ess / len(weights),
    }


def _quality(options, common, fit_a, result, *, fixed, delta):
    flags = list(common)
    if fit_a is not None and fit_a.relative_gain is None:
        flags.append("undefined_relative_gain_A")
    if result is not None:
        if result["relative_gain"] is None:
            flags.append("undefined_relative_gain_B")
        if result["ess"] < options["min_ess"] or result["relative_ess"] < options["min_relative_ess"]:
            flags.append("low_ess")
        if fixed:
            tolerance = max(options["kl_abs_tolerance"], options["kl_relative_tolerance"] * delta)
            if abs(result["kl_drift_B_minus_A"]) > tolerance or result["actual_conditional_kl_B"] > delta + tolerance:
                flags.append("validation_kl_drift")
    return {"passed": fit_a is not None and result is not None and not flags, "exclusion_reasons": flags}


def evaluate_point(options, a, b, a_stats, b_stats, delta, rng, *, unavailable=()):
    common = list(unavailable)
    for name, costs in (("A", a), ("B", b)):
        if f"{name}_incomplete" in unavailable or "not_constructed" in unavailable:
            continue
        if len(costs) < 2:
            common.append(f"{name}_{'no_success' if not costs else 'one_success'}")
        if len(costs) < options["min_success_per_batch"]:
            common.append(f"{name}_low_success_count")
    if a_stats["gold_unparseable_count"] or b_stats["gold_unparseable_count"]:
        common.append("gold_unparseable")
    ref_a = SuccessCosts(a) if len(a) >= 2 else None
    ref_b = SuccessCosts(b) if len(b) >= 2 else None
    fit = ref_a.solve(delta) if ref_a is not None else None
    fit_a = fit.to_dict() | {
        "full_path_kl": fit.conditional_kl * a_stats["success_probability"],
        "local_asymptotic_gain": math.sqrt(2. * delta * ref_a.variance),
    } if fit is not None else None
    # These analyses share reference data. Only the second calls the B solver.
    fixed = fixed_tilt_validation(options, ref_a, ref_b, fit, b_stats["success_probability"], rng) \
        if fit is not None and ref_b is not None else None
    independent = independent_frontier(ref_b, delta, fit, b_stats["success_probability"]) if ref_b is not None else None
    notes = []
    if fit is not None and fit.status == "saturated":
        notes.append("finite_proxy_for_saturated_A")
    if fit is not None and fit.status == "constant_cost":
        notes.append("constant_A_cost")
    if ref_a is not None and ref_b is not None and ref_b.minimum < ref_a.minimum:
        notes.append("B_minimum_below_A_support")
    return {
        "target_conditional_kl_nats": delta,
        "fit_A": fit_a,
        "fixed_tilt_B": fixed,
        "independent_frontier_B": independent,
        "quality": {
            "fixed_tilt": _quality(options, common, fit, fixed, fixed=True, delta=delta),
            "independent_frontier": _quality(options, common, fit, independent, fixed=False, delta=delta),
        },
        "notes": notes,
    }


def estimate(config, prefixes, records, *, require_complete=False):
    options = config["analysis"]
    expected = config["generation"]["rollouts_per_batch"]
    by_key = defaultdict(list)
    seeds, planned = set(), set()
    for row in records:
        key = row["question_id"], row["prefix_id"], row["batch_id"]
        if row["seed"] in seeds:
            raise ValueError(f"Duplicate RNG seed at {key}.")
        by_key[key].append(row)
        seeds.add(row["seed"])
    for prefix in prefixes:
        qid, pid = prefix["question_id"], prefix["prefix_id"]
        if (qid, pid) in planned:
            raise ValueError(f"Duplicate planned prefix: {qid}/{pid}.")
        planned.add((qid, pid))
        a = by_key.pop((qid, pid, "A"), [])
        b = by_key.pop((qid, pid, "B"), [])
        present = prefix["prefix_token_ids"] is not None
        if not present and (a or b):
            raise ValueError(f"Rollouts exist for a missing prefix: {qid}/{pid}.")
        for batch in (a, b):
            ids = {row["rollout_id"] for row in batch}
            if len(ids) != len(batch) or not all(0 <= index < expected for index in ids):
                raise ValueError(f"Invalid or repeated rollout: {qid}/{pid}.")
        complete_a, complete_b = len(a) == expected, len(b) == expected
        complete = present and complete_a and complete_b
        if require_complete and present and not complete:
            raise ValueError(f"Incomplete batch: {qid}/{pid}.")
        unavailable = []
        if present:
            if not complete_a:
                unavailable.append("A_incomplete")
            if not complete_b:
                unavailable.append("B_incomplete")
        else:
            unavailable.append("not_constructed")
        a_success = [row["generated_tokens"] for row in a if row["correct"]]
        cutoff = options["low_cost_mean_fraction"] * float(np.mean(a_success)) if complete_a and a_success else None
        stats_a, costs_a = describe(a, cutoff, options["confidence"])
        stats_b, costs_b = describe(b, cutoff, options["confidence"])
        points = [
            evaluate_point(options, costs_a if complete_a else [], costs_b if complete_b else [],
                           stats_a, stats_b, delta,
                           np.random.default_rng(seed_for(config["base_seed"], "conditional_ci", qid, pid, delta)),
                           unavailable=unavailable)
            for delta in options["conditional_kl_nats"]
        ]
        yield {
            "dataset": prefix["dataset"], "question_id": qid, "prefix_id": pid,
            "present": present, "fully_sampled": complete, "A_complete": complete_a, "B_complete": complete_b,
            "prefix_tokens": len(prefix["prefix_token_ids"]) if present else None,
            "remaining_budget": config["generation"]["max_new_tokens"],
            "A": stats_a, "B": stats_b, "frontier": points,
        }
    if by_key:
        raise ValueError("Unexpected question/prefix/batch in rollout input.")
