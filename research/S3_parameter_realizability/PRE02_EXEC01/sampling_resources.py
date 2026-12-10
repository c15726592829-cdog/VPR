"""Size candidate S3_REFERENCE_FP32 jobs from EXEC01 timings; never runs a model."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from research.S3_parameter_realizability.PRE02.audit_diag01 import ROOT
from research.S3_parameter_realizability.PRE02.select_paths import parse


DESIGN = ROOT / "research/S3_parameter_realizability/PRE02/design.json"


def read(path):
    return json.loads(path.read_bytes())


def check(value, message):
    if not value:
        raise ValueError(message)


def historical_lengths():
    prefix_inventory = read(ROOT / "validation/RQ03_T001/candidate_replay_inventory.json")
    selected = {(x["dataset"], x["question_id_sha256"], x["prefix"])
                for x in prefix_inventory["selection"]}
    paths = defaultdict(list)
    with (ROOT/"validation/RQ01_E001/rollout_audit.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            parsed = parse(row)
            group = parsed['dataset'], parsed['question_sha256'], parsed['prefix']
            if group in selected:
                paths[group].append((int(row["prefix_tokens"]), int(row["generated_tokens"])))
    check(paths.keys() == selected and len(paths) == 12 and all(len(x)==256 and len({p for p,t in x})==1 for x in paths.values()),
          "Unexpected frozen E001 inventory for resource projection")
    return paths


def estimate(evidence):
    data = read(evidence/"gpu_resource_summary.json")
    design = read(DESIGN)
    canonical = data["mode_timings"]["uncached_prefix"]
    check(canonical["total"]["calls"] == 12372, "Forward timing coverage incomplete")
    bins = {int(b): x for b,x in canonical["input_length_max"].items() if x is not None}
    all_contexts = []
    for p in read(ROOT/design["kernel_validation"]["paths"])["selected_paths"]:
        all_contexts.append(p["prefix_tokens"] + p["generated_tokens"] - 1)
    max_observed = max(all_contexts)
    paths = historical_lengths()
    max_new = design["reference"]["max_new_tokens"]
    vocab = 151936  # Observed full-vocabulary output width in EXEC01 shape arrays.
    max_needed = max(p for rows in paths.values() for p,t in rows) + max_new
    timings = {"median": {}, "p95_step": {}}
    for label, stat in (("median","p50_seconds"), ("p95_step","p95_seconds")):
        sums = [0.]
        for n in range(1, max_needed+1):
            observed = min(n, max_observed)
            measurement = bins[min(x for x in bins if observed <= x)][stat]
            value = measurement * (n/observed)**2
            sums.append(sums[-1] + value)
        timings[label] = sums

    def seconds(p, t, array):
        return array[p + t - 1] - array[p-1]

    pairs = {}
    for G in design["candidate_sampling"]["G_candidates"]:
        N = 12*2*G
        profile = {}
        for profile_name, array in timings.items():
            p_total = math.fsum(math.fsum(seconds(p,t,array) for p,t in rows)/len(rows)
                                for rows in paths.values())
            cap_total = math.fsum(seconds(rows[0][0],max_new,array) for rows in paths.values())
            profile[profile_name] = {"historical_length_scenario_h20_hours_one_pass":2*G*p_total/3600.,
                                     "all_cap_scenario_h20_hours_one_pass":2*G*cap_total/3600.}
        tokens = N*max_new
        prompt = sum(rows[0][0] for rows in paths.values())*2*G
        samples_per_prefix = 2*G
        diagnostic_full_logits_rows = 12*2*2*3
        pairs[str(G)] = {"paths":N, "generated_token_limit":tokens,
                         "historical_length_mean_new_tokens_per_path":sum(t for a in paths.values() for _,t in a)/3072,
                         "forward":profile, "same_profile_independent_replay_passes":1,
                         "score":"NOT_MEASURED_REFERENCE_GATE_FAILED",
                         "fisher_64_fp64_multiply_add_flop_order":2*N*64**2,
                         "score_matrix_fp64_bytes_d64":N*64*8,
                         "fisher_matrix_fp64_bytes_d64":64**2*8,
                         "raw_numeric_payload_bytes_before_metadata_certification_and_audit": (
                             4*prompt + 44*tokens + 4*vocab*diagnostic_full_logits_rows),
                         "warmup_certified_sampler_io_seconds":"NOT_MEASURED",
                         "same_size_archival_path_budget":samples_per_prefix*12}
    return {
        "status":"PLANNING_ONLY_REFERENCE_GATE_FAILED",
        "time_scope":"One H20, model forward plus replay logp and logit hashes; exclude sampling certification and Score",
        "inputs":{"largest_measured_context":max_observed,"largest_planned_context":max_needed-1,
                  "canonical_calls":canonical["total"]["calls"],"historical_paths_in_scenario":3072,
                  "vocab_size":vocab, "cap_scenario_extrapolation":"nearest measured bin times (L/Lmax)^2 above coverage"},
        "pipeline":{
            "canonical_generation":"Forward proxy only; new sampler RNG/exact CDF extra and unmeasured",
            "online_audit":"Hash overhead included; per-token logp+digest and bounded full-vocab payload modeled",
            "independent_replay":"One extra forward pass proxy at matching length profile",
            "score":"Dedicated AD profiling after an accepted reference gate; no numeric AD hours inferred",
            "geometry":"Report approximate FP64 2*N*d*d operations for F and matrix payload; no empirical runtime",
            "multi_gpu":"Only after verified cross-device identity; ideal balanced wall-hour floor one-card/m",
            "archive":"Minimal fixed-width estimate; labels, text, proof, queue time and compression excluded",
        },
        "candidates":pairs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    result = estimate(args.evidence)
    args.output.write_bytes((json.dumps(result, indent=2, allow_nan=False) + '\n').encode())
    for name, row in result["candidates"].items():
        clock = row["forward"]["median"]
        print(f"G{name}: {clock['historical_length_scenario_h20_hours_one_pass']:.2f} / "
              f"{clock['all_cap_scenario_h20_hours_one_pass']:.2f} H20 hours per forward pass")


if __name__ == "__main__":
    main()
