"""Derive candidate stage budgets from tracked CPU and previous H20 evidence."""
import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def read(relative):
    return json.loads((ROOT/relative).read_bytes())


def plan():
    spec = read(Path(__file__).with_name("design.json").relative_to(ROOT))
    numerical = "validation/RQ03_S3_PRE02_EXEC01"
    prior = read(f"{numerical}/sampling_resource_estimate.json")
    historical = spec["pilot"]["prefix_anchor_ids"]
    pilot_paths = len(spec["pilot"]["path_order"])
    cap = spec["reference"]["max_tokens"]
    V = spec["reference"]["vocabulary"]
    old_time = sum(read(f"{numerical}/round1/{route}.json")["mode_seconds"]["uncached_prefix"]
                   for route in ("O1", "O5", "gsm8k.SHORT_EOS", "math.SHORT_EOS"))
    measured = read("validation/RQ03_S3_PRE02_EXEC02/gpu_resource_summary.json")
    relative_vjp = measured["score_timings"]["VJP"]["seconds_sum"] / old_time
    # Per-step allowance includes text ledger copies, certificates, and 64 JSON score values.
    text_bytes_per_token = {"online_step_and_combined_path":4096, "replay":2048, "score":4096}
    sampled = pilot_paths * cap
    anchor_bytes = spec["certification"]["positions"] * V * 4
    pilot_bytes = anchor_bytes + pilot_paths*5*V*4 + sampled*sum(text_bytes_per_token.values())
    formal = {}
    for G in (32,64,128):
        earlier = prior["candidates"][str(G)]
        model = earlier["forward"]
        tokens = earlier["generated_token_limit"]
        formal[str(G)] = {
            "status":"PLANNING_ONLY",
            "paths_max":earlier["paths"],
            "tokens_max":tokens,
            "canonical_model_hours_proxy":model["median"]["historical_length_scenario_h20_hours_one_pass"],
            "independent_model_replay_hours_proxy":model["median"]["historical_length_scenario_h20_hours_one_pass"],
            "full_cap_model_hours_proxy":model["median"]["all_cap_scenario_h20_hours_one_pass"],
            "score_old_4_direction_kernel_hours_proxy":model["median"]["historical_length_scenario_h20_hours_one_pass"]*relative_vjp,
            "production_64_projection_actual_cost":"NOT_MEASURED",
            "cdf_and_queue_cost":"NOT_MEASURED",
            "binary_core_token_bytes_92_per_token":tokens*92,
            "raw_vocab_samples_at_most":144,
            "raw_vocab_bytes_upper":144*V*4,
            "private_text_planning_bytes":tokens*sum(text_bytes_per_token.values())+144*V*4,
            "fp64_position_by_direction_bytes":tokens*64*8,
        }
    return {
        "task":spec["task_id"],"authorization":"PLAN_ONLY",
        "certificate_source":"EXEC02 exact canonical hashes for each of the 18 fixed probe positions",
        "authorization_proposals":spec["required_approvals"],
        "gpu_memory_proposal":spec["proposed_allocator"],
        "pilot_counts":{"prefixes":historical,"paths":pilot_paths,"sample_token_cap":sampled,
             "replay_forward_cap":sampled,"vjp_cap":sampled,
             "position_direction_projections_cap":sampled*64,
             "fixed_vocabulary_anchor_bytes":anchor_bytes,"text_and_probe_estimate_bytes":pilot_bytes,
             "proposed_scratch_bytes":2*1024**3,"proposed_host_memory_bytes":24*1024**3},
        "projection_workspace_lower_components_bytes":{"64_fp32_directions":64*1536**2*4,
             "8_direction_float64_cast":8*1536**2*8,"fp64_target_gradient":1536**2*8},
        "historical_vjp_cost_ratio_only_up_to_419_context_tokens":relative_vjp,
        "historical_priors":{"longest_replay_context":prior["inputs"]["largest_measured_context"],
             "max_planned_formal_context":prior["inputs"]["largest_planned_context"],
             "peak_vjp_fd_reserved_bytes":measured["resource"]["peak_reserved_bytes"]},
        "formal":formal,
        "counters_this_preparation":{"gpu_slots":0,"model_calls":0,"new_generations":0,"gradient_calls":0,
                                     "fisher_calls":0,"training":0,"persistent_updates":0}
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = plan()
    a.output.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print("PILOT01 resource proposal emitted for four separately approved stages and G32/G64/G128")


if __name__ == "__main__":
    main()
