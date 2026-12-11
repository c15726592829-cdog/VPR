"""Project separately measured pilot stages to candidate G budgets."""
import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def plan(results):
    original = json.loads((ROOT/"validation/RQ03_S3_REF_SAMPLER_PILOT01/resource_plan.json").read_bytes())["formal"]
    historical = json.loads((ROOT/"validation/RQ03_S3_PRE02_EXEC01/sampling_resource_estimate.json").read_bytes())
    states = results["stage_records"]
    paths = results["c2_c3_paths"]
    n_observed = paths["committed_tokens"]
    replayed = paths["replayed_positions"]
    scored = sum(row["positions_verified"] for row in results["c4_score"]["paths"].values())
    standalone = {"sample": n_observed, "replay": replayed, "score": scored}
    costs = {}
    for stage, n in standalone.items():
        state = states[stage]
        counts = state.get("certificate_counts", {})
        per_step = None
        if n and state["receipt_verified"]:
            phases = state.get("phase_seconds", {})
            per_step = {
                "elapsed_seconds_per_token_all_including_startup": state["elapsed_seconds"]/n,
                "canonical_non_ad_forward_seconds_per_token": phases.get("canonical_forward_and_logp", 0.)/n,
                "certificate_seconds_per_token": phases.get("certificate_total", 0.)/n,
                "score_ad_and_checks_seconds_per_token": sum(phases.get(k, 0.) for k in (
                    "vjp_primal_and_record", "vjp_reverse", "64_direction_projection",
                    "independent_cpu_projection", "jvp_local_check"))/n,
                "fraction_fallbacks": counts.get("FRACTION", 0),
                "mean_fraction_fallback_seconds_including_fast_attempt": (
                    phases.get("certificate_FRACTION", 0.)/counts["FRACTION"] if counts.get("FRACTION") else None),
                "mean_fast_certificate_seconds": (
                    phases.get("certificate_Q30", 0.)/counts["Q30"] if counts.get("Q30") else None),
                "certificate_elapsed_share": phases.get("certificate_total", 0.)/state["elapsed_seconds"],
            }
        costs[stage] = {"status": "MEASURED" if per_step else "NOT_MEASURED", "denominator": n, "per_step": per_step}
    windows = {}
    for size, row in original.items():
        count = row["paths_max"]
        m = historical["candidates"][size]["historical_length_mean_new_tokens_per_path"]
        scenarios = {"old_e001_mean": count*m, "all_1024": row["tokens_max"]}
        if states["sample"]["receipt_verified"]:
            scenarios["pilot_four_path_mean"] = count*n_observed/len(paths["paths"])
        def estimate(tokens, key):
            if not costs[key]["per_step"]:
                return None
            return tokens*costs[key]["per_step"]["elapsed_seconds_per_token_all_including_startup"]/3600
        windows[size] = {
            "paths": count,
            "max_tokens": row["tokens_max"],
            "private_storage_bytes_prior": row["private_text_planning_bytes"],
            "scenarios": {key: {"tokens": tokens, "serial_h20_hours": {
                phase: estimate(tokens, phase) for phase in standalone}} for key, tokens in scenarios.items()},
        }
    return {
        "status": "RESOURCE_PROJECTIONS_ONLY", "pilot_elapsed_rates": costs, "formal": windows,
        "observed_max_context_tokens": max(
            (r["prefix_tokens"]+r["tokens_committed"]-1 for r in paths["paths"] if "prefix_tokens" in r), default=None),
        "observed_max_continuation": max((r.get("tokens_committed", 0) for r in paths["paths"]), default=0),
        "assumptions": [
            "Serial extrapolation reserves the H20 during CPU certification and synchronous I/O.",
            "Startup overhead is included in the observed rate. Queue time is excluded.",
            "Linear token projections do not correct for longer unobserved contexts or resource contention.",
            "Independent single-path shard estimates are conditional on prior cross-device canonical verification.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    result = plan(json.loads(a.results.read_bytes()))
    a.output.write_bytes((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
