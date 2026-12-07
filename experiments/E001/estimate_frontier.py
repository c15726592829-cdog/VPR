"""Compare an empirical Batch A frontier with a fixed-tilt Batch B estimate."""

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
    }, success


def evaluate_point(config, a, b, a_stats, b_stats, delta, rng):
    result = {"target_conditional_kl_nats": delta, "fit_A": None, "validation_B": None, "eligible": False}
    short = []
    for name, costs in (("A", a), ("B", b)):
        if len(costs) < 2:
            short.append(f"{name}_{'no_success' if not costs else 'one_success'}")
    if len(a) >= 2:
        prop = SuccessCosts(a)
        fit = prop.solve(delta)
        result["fit_A"] = fit.to_dict() | {
            "full_path_kl": fit.conditional_kl * a_stats["success_probability"],
            "local_asymptotic_gain": math.sqrt(2. * delta * prop.variance),
        }
    if short:
        return result | {"flags": short}
    assessment = SuccessCosts(b)
    weights, kl, gain = assessment.tilt(fit.frozen_u)
    ess = 1. / float(weights @ weights)
    relative = gain / assessment.mean if assessment.mean else None
    result["validation_B"] = {
        "frozen_u": fit.frozen_u,
        "conditional_kl": kl,
        "full_path_kl": kl * b_stats["success_probability"],
        "gain": gain,
        "relative_gain": relative,
        "ess": ess,
        "relative_ess": ess / len(b),
        "intervals_conditional_on_fit_and_success_count": conditional_intervals(
            b, fit.frozen_u, config["conditional_bootstrap_repetitions"], config["confidence"], rng,
        ),
        "relative_gain_gap_B_minus_A": relative - fit.relative_gain
        if relative is not None and fit.relative_gain is not None else None,
    }
    flags = []
    if min(len(a), len(b)) < config["min_success_per_batch"]:
        flags.append("low_success_count")
    if ess < config["min_ess"] or ess / len(b) < config["min_relative_ess"]:
        flags.append("low_ess")
    tolerance = max(config["kl_abs_tolerance"], config["kl_relative_tolerance"] * delta)
    if abs(kl - fit.applied_fit_kl) > tolerance or kl > delta + tolerance:
        flags.append("validation_kl_drift")
    if relative is None:
        flags.append("undefined_relative_gain")
    if a_stats["gold_unparseable_count"] or b_stats["gold_unparseable_count"]:
        flags.append("gold_unparseable")
    notes = []
    if fit.status == "saturated":
        notes.append("finite_proxy_for_saturated_A")
    if assessment.minimum < prop.minimum:
        notes.append("B_minimum_below_A_support")
    if fit.status == "constant_cost":
        notes.append("constant_A_cost")
    return result | {"eligible": not flags, "flags": flags, "notes": notes}


def estimate(config, prefixes, records):
    options = config["analysis"]
    expected = config["generation"]["rollouts_per_batch"]
    by_key = defaultdict(list)
    seeds = set()
    for row in records:
        key = row["question_id"], row["prefix_id"], row["batch_id"]
        if row["seed"] in seeds:
            raise ValueError(f"Duplicate RNG seed at {key}.")
        by_key[key].append(row)
        seeds.add(row["seed"])
    for prefix in prefixes:
        qid, pid = prefix["question_id"], prefix["prefix_id"]
        a = by_key.pop((qid, pid, "A"), [])
        b = by_key.pop((qid, pid, "B"), [])
        present = prefix["prefix_token_ids"] is not None
        for batch in (a, b):
            if len(batch) != (expected if present else 0) or {r["rollout_id"] for r in batch} != set(range(len(batch))):
                raise ValueError(f"Incomplete or repeated batch: {qid}/{pid}.")
        a_success = [r["generated_tokens"] for r in a if r["correct"]]
        cutoff = options["low_cost_mean_fraction"] * float(np.mean(a_success)) if a_success else None
        stats_a, costs_a = describe(a, cutoff, options["confidence"])
        stats_b, costs_b = describe(b, cutoff, options["confidence"])
        points = [
            evaluate_point(options, costs_a, costs_b, stats_a, stats_b, delta,
                           np.random.default_rng(seed_for(config["base_seed"], "conditional_ci", qid, pid, delta)))
            for delta in options["conditional_kl_nats"]
        ]
        yield {
            "dataset": prefix["dataset"], "question_id": qid, "prefix_id": pid, "present": present,
            "prefix_tokens": len(prefix["prefix_token_ids"]) if present else None,
            "remaining_budget": config["generation"]["max_new_tokens"],
            "A": stats_a, "B": stats_b, "frontier": points,
        }
    if by_key:
        raise ValueError("Unexpected question/prefix/batch in rollout input.")
