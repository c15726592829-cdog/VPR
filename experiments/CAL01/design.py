"""Draft E001 budgets and deterministic nested analysis."""

from collections import Counter
from copy import deepcopy

from experiments.E001.analyze_results import analyze
from experiments.E001.estimate_frontier import estimate
from experiments.E001.nested_pairs import compare_nested
from vpr.io import seed_for


SCALES = (16, 32, 64, 128)


def request_budget(g, cap, questions, prefixes, references_per_question, reference_cap):
    if g not in (32, 64, 128) or cap not in (512, 1024):
        raise ValueError("Use a CAL01 candidate sample count and length cap.")
    references = questions * references_per_question
    continuation = prefixes * 2 * g
    reference_tokens = references * reference_cap
    return {"rollout_requests": continuation, "reference_requests": references,
            "max_total_requests": continuation + references, "rollout_new_token_cap": continuation * cap,
            "reference_new_token_cap": reference_tokens, "max_total_new_tokens": continuation * cap + reference_tokens}


def nested_subsets(config, prefixes, records, *, scales=SCALES):
    full = config["generation"]["rollouts_per_batch"]
    scales = tuple(scales)
    if (not scales or any(type(g) is not int or g <= 0 for g in scales)
            or sorted(set(scales)) != list(scales) or scales[-1] != full):
        raise ValueError("Nested scales must strictly increase through the full batch size.")
    expected = {}
    prefix_keys = set()
    for p in prefixes:
        key = p["question_id"], p["prefix_id"]
        if key in prefix_keys:
            raise ValueError("Duplicate planned prefix.")
        prefix_keys.add(key)
        if p["prefix_token_ids"] is not None:
            for b in ("A", "B"):
                expected[key + (b,)] = p["dataset"]
    observed = Counter()
    identifiers, seeds = set(), set()
    run_ids = set()
    for row in records:
        key = row["question_id"], row["prefix_id"], row["batch_id"]
        index = row["rollout_id"]
        seed = seed_for(config["base_seed"], "rollout", *key, index)
        if (key not in expected or row["dataset"] != expected[key] or type(index) is not int
                or not 0 <= index < full or row["seed"] != seed or seed in seeds
                or key + (index,) in identifiers):
            raise ValueError("Invalid or duplicate nested rollout identity or RNG seed.")
        identifiers.add(key + (index,))
        seeds.add(seed)
        observed[key] += 1
        run_ids.add(row["run_id"])
    if len(run_ids) > 1 or observed != {key: full for key in expected}:
        raise ValueError("Nested analysis requires one run and all constructed A/B batches.")
    ordered = sorted(records, key=lambda r: (r["question_id"], r["prefix_id"], r["batch_id"], r["rollout_id"]))
    return {g: [row for row in ordered if row["rollout_id"] < g] for g in scales}


def nested_analysis(config, prefixes, records, *, scales=SCALES):
    """Produce the existing question-clustered inference at each nested G."""
    subsamples = nested_subsets(config, prefixes, records, scales=scales)
    results = {}
    for g, subset in subsamples.items():
        specification = deepcopy(config)
        specification["generation"]["rollouts_per_batch"] = g
        points = list(estimate(specification, prefixes, subset, require_complete=True))
        results[str(g)] = {"per_prefix": points, "clustered_analysis": analyze(specification, points)}
    return {
        "nested": True, "independent_replicates": False,
        "largest_G_reference_is_empirical": True,
        "sample_order": "zero-based rollout_id within each independently seeded batch",
        "results": results,
        "paired_cross_G": compare_nested(config, {g: results[str(g)]["per_prefix"] for g in subsamples}),
    }


def resource_scenarios(config, performance, raw_bytes, length_count, n):
    rollouts = performance["stages"]["rollout"]
    references = performance["stages"]["reference"]
    q = sum(spec["count"] for spec in config["datasets"].values())
    pr = config["prefixes"]
    sec_per_request = rollouts["seconds"] / rollouts["completed"]
    rate = rollouts["tokens_per_second"]
    scenarios = []
    for g in (32, 64, 128):
        for cap in (512, 1024):
            budget = request_budget(g, cap, q, 3 * q, pr["reference_count"], pr["reference_max_new_tokens"])
            count = budget["rollout_requests"]
            factor = budget["reference_requests"] / references["completed"]
            ref_seconds = references["seconds"] * factor
            baseline_tokens = count * rollouts["generated_tokens"] / n
            incremental = count * length_count / n * (cap - 512)
            disk_baseline = raw_bytes / n * count
            scenarios.append({"G": g, "cap": cap, **budget,
                "baseline_rollout_new_tokens": round(baseline_tokens),
                "same_trace_extension_added_tokens_upper_scenario": round(incremental),
                "new_tokens_including_reference_observed_mix": round(baseline_tokens + budget["reference_new_token_cap"]),
                "same_trace_extension_new_tokens_total_upper_scenario": round(
                    baseline_tokens + incremental + budget["reference_new_token_cap"]),
                "rollout_prefill_tokens_projection": round(count * rollouts["prefill_tokens"] / n),
                "reference_prefill_tokens_projection": round(references["prefill_tokens"] * factor),
                "reference_gpu_seconds_projection": ref_seconds,
                "observed_mix_gpu_hours": (sec_per_request * count + ref_seconds) / 3600,
                "extension_upper_gpu_hours_at_measured_rate": (sec_per_request * count + incremental / rate + ref_seconds) / 3600,
                "token_cap_gpu_hours_at_measured_rate": (budget["rollout_new_token_cap"] / rate + ref_seconds) / 3600,
                "raw_disk_logical_bytes_observed_mix": round(disk_baseline),
                "raw_disk_logical_bytes_length_stress_scenario": round(disk_baseline * cap / 512),
            })
    return {"status": "UNAPPROVED_PROJECTIONS", "rows": scenarios,
            "throughput_reference": rollouts, "reference_stage": references,
            "conditions": [
                "One serial H20 under PRE01 sharing conditions; timings include observed prefill.",
                "1024 extension scenario assumes the same prefix of each generated trajectory and allows only "
                "paths that hit 512 to continue. It does not estimate their actual 1024 endpoints.",
                "Token-cap runtime is a throughput scenario, not a wall-clock upper bound.",
                "Disk scales observed logical artifacts, excluding cached models and source data. "
                "Additional derived analyses and filesystem allocation vary.",
            ]}
