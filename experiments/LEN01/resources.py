"""E001 budget scenarios with length-specific calibration and explicit missing estimates."""

from collections import defaultdict
from statistics import mean

from experiments.CAL01.design import request_budget
from experiments.LEN01.prepare import PAIR_FIELDS
from vpr.statistics import dual_batch_coverage


def success_count_scenario(illustration, g, minimum):
    per_prefix = defaultdict(list)
    for row in illustration:
        per_prefix[tuple(row[k] for k in PAIR_FIELDS)].append(row["V0_correct"])
    counts = [dual_batch_coverage(mean(labels), g, minimum) for labels in per_prefix.values()]
    return {"empirical_prefixes": len(counts), "minimum_successes_per_batch": minimum,
            "mean_probability_dual_batch_pass": mean(counts) if counts else None,
            "scope": "i.i.d. binomial plug-in scenario using fixed development success rates; count gate only"}


def project_resources(baseline, pre01, observed, pre01_table, storage_bytes=None, *, complete=False):
    refs = baseline["prefixes"]
    n = sum(d["count"] for d in baseline["datasets"].values())
    stages = pre01["stages"]
    fallback = stages["rollout"]
    ref = stages["reference"]
    estimates = []
    for cap in (512, 1024):
        measured = [row for row in observed if row["cap"] == cap and row["record_status"] == "OBSERVED"]
        observed_here = complete and len(measured) == 72
        lengths = measured if observed_here else (pre01_table if cap == 512 else [])
        average_new = mean(r["generated_tokens"] for r in lengths) if lengths else None
        avg_s = mean(r["elapsed_seconds"] for r in measured) if observed_here else fallback["seconds"] / fallback["requests"]
        backend_new_rate = ((sum(r["generated_tokens"] for r in measured) / sum(r["elapsed_seconds"] for r in measured))
                            if observed_here and any(r["elapsed_seconds"] for r in measured) else fallback["tokens_per_second"])
        avg_prefill = (mean(r["prefill_tokens"] for r in measured) if observed_here
                       else fallback["prefill_tokens"] / fallback["requests"])
        coverage = "LEN01" if observed_here else "PRE01" if lengths else "NOT_RUN"
        for g in (32, 64, 128):
            limits = request_budget(g, cap, n, n * 3, refs["reference_count"], refs["reference_max_new_tokens"])
            calls = limits["rollout_requests"]
            ref_scale = limits["reference_requests"] / ref["requests"]
            reference_seconds = ref["seconds"] * ref_scale
            projected_new = round(calls * average_new) + limits["reference_new_token_cap"] if average_new is not None else None
            observed_disk = storage_bytes * calls / 144 if observed_here and storage_bytes else None
            scenario = success_count_scenario(lengths, g, baseline["analysis"]["min_success_per_batch"])
            estimates.append({"G": g, "cap": cap, "questions": n, "planned_prefixes": n * 3, **limits,
                              "length_source": coverage, "projected_total_new_tokens_at_observed_mix": projected_new,
                              "rollout_prefill_tokens_projection": round(calls * avg_prefill),
                              "reference_prefill_tokens_projection": round(ref["prefill_tokens"] * ref_scale),
                              "gpu_hours_observed_mix_scenario": (calls * avg_s + reference_seconds) / 3600
                              if projected_new is not None else None,
                              "serial_cap_gpu_hours_scenario": (limits["rollout_new_token_cap"] / backend_new_rate
                                                               + reference_seconds) / 3600,
                              "gpu_and_prefill_reference": "LEN01" if observed_here else "PRE01",
                              "logical_disk_observed_replay_bytes": round(observed_disk) if observed_disk else None,
                              "success_count_coverage_projection": scenario})
    return {"rows": estimates, "status": "UNAPPROVED",
            "scope": "Developer-set extrapolations, no GPU resource approval or guaranteed runtime.",
            "disk_note": "Observed LEN01 raw fan-out is a scale scenario. If LEN01 was not run, the "
            "evidence export adds the prior PRE01 disk scenarios separately."}
