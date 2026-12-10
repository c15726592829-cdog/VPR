"""Recompute DIAG01 decisions from archived GPU token and stage evidence."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import fmean

from .audit import E


DESIGN = Path(__file__).with_name("design.json")


def read(path):
    return json.loads(path.read_bytes())


def save(output, file, data):
    (output / file).write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def quantile(values, q):
    ordered = sorted(values)
    i, mod = divmod((len(ordered) - 1) * q, 100)
    return ordered[i] + (ordered[i + bool(mod)] - ordered[i]) * mod / 100


def equal(a, b):
    if not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-13):
        raise AssertionError("Independent comparison metric failed")


def verify_replay(replay, expected):
    assert len(replay["tf_vs_kv"]) == 2
    for repeat in replay["tf_vs_kv"]:
        rows = repeat["paths"]
        assert [row["ordinal"] for row in rows] == list(range(1, 9))
        all_errs = []
        n_tok_failure = n_path_failure = 0
        for row, wanted in zip(rows, expected):
            errors = row["token_delta_nat"]
            assert len(errors) == row["tokens"] == wanted["generated_tokens"]
            assert all(math.isfinite(x) for x in errors)
            all_errs.extend(errors)
            path_delta = math.fsum(errors)
            equal(path_delta, row["path_signed_nat"])
            equal(abs(path_delta), row["path_absolute_nat"])
            equal(math.exp(path_delta), row["observed_path_ratio"])
            equal(.05 + .002 * len(errors), row["path_limit_nat"])
            equal(abs(row["historical_fp32_path_signed_nat"]), row["historical_fp32_path_absolute_nat"])
            equal(max(map(abs, errors)), row["max_absolute_nat"])
            n_tok_failure += row["max_absolute_nat"] > .02
            n_path_failure += row["historical_fp32_path_absolute_nat"] > row["path_limit_nat"]
        agg = repeat["aggregate"]
        assert len(all_errs) == agg["tokens"]
        assert sum(abs(x) > .02 for x in all_errs) == agg["tokens_over_0_02"]
        assert n_tok_failure == agg["paths_with_token_failure"] and n_path_failure == agg["path_failures"]
        equal(math.sqrt(fmean(x*x for x in all_errs)), agg["rmse_nat"])
        equal(max(map(abs, all_errs)), agg["max_absolute_nat"])
        for q in (50, 90, 95, 99):
            equal(quantile(list(map(abs, all_errs)), q), agg[f"p{q}_absolute_nat"])
        fail = n_tok_failure or n_path_failure or agg["p99_absolute_nat"] > .01
        assert agg["original_gate"] == ("FAIL" if fail else "PASS")


def difference(replays, origin, intervention, design):
    comparisons = []
    for a, b in zip(replays[origin]["tf_vs_kv"], replays[intervention]["tf_vs_kv"]):
        before, after = a["aggregate"], b["aggregate"]
        changes = [{"ordinal": old["ordinal"], "delta_rmse_nat": new["rmse_nat"] - old["rmse_nat"],
                    "delta_mae_nat": new["mae_nat"] - old["mae_nat"]}
                   for old, new in zip(a["paths"], b["paths"])]
        reductions = {k: 1 - after[k] / before[k] if before[k] else None
                      for k in ("rmse_nat", "p99_absolute_nat")}
        n_improved = sum(row["delta_rmse_nat"] < 0 for row in changes)
        substantial = (
            all(x is not None and x >= design["substantial_paired_p99_and_rmse_reduction"]
                for x in reductions.values())
            and n_improved >= design["minimum_paths_showing_reduction"]
        )
        comparisons.append({"repeat": a["repeat"], "relative_reduction": reductions,
                            "paths_rmse_decreased": n_improved, "substantial": substantial,
                            "paired_path_changes": changes})
    return {"status": "COMPLETE", "substantial_both_repeats": all(x["substantial"] for x in comparisons),
            "repeats": comparisons}


def assess(replays, baseline, design):
    if baseline := (baseline if "D0" in replays else None):
        tests = []
        for record in replays["D0"]["tf_vs_kv"]:
            summary = record["aggregate"]
            flags = (summary["paths_with_token_failure"] == 8 and summary["path_failures"] > 0
                     and summary["p99_absolute_nat"] > .01)
            error = {name: abs(summary[name] / baseline[key] - 1) for name, key in (
                ("max_absolute_nat", "max_token_abs_nat"), ("p99_absolute_nat", "p99_token_abs_nat"))}
            tests.append({"three_failed_with_eight": flags, "relative_deviations": error,
                          "quantitative": flags and max(error.values()) <=
                          design["d0_original_p99_and_max_relative_deviation"]})
        reproduced = "QUANTITATIVE" if all(x["quantitative"] for x in tests) else (
            "QUALITATIVE" if all(x["three_failed_with_eight"] for x in tests) else "NOT_REPRODUCED")
    else:
        reproduced, tests = "NOT_RUN", []

    pairs = {}
    for origin, intervention in (("D0", "D1"), ("D2", "D3"), ("D0", "D2"), ("D1", "D3")):
        name = f"{intervention}_vs_{origin}"
        pairs[name] = difference(replays, origin, intervention, design) if (
            origin in replays and intervention in replays) else {"status": "NOT_RUN"}
    interactions = []
    if len(replays) == 4:
        for i in range(2):
            a, b, c, d = [replays[k]["tf_vs_kv"][i]["aggregate"]["rmse_nat"]
                          for k in ("D0", "D1", "D2", "D3")]
            value = (math.log(d) - math.log(c)) - (math.log(b) - math.log(a)) if min(a,b,c,d) > 0 else None
            interactions.append({"repeat": i + 1, "log_ratio_difference": value,
                                 "absolute_scale_difference_nat": (d - c) - (b - a)})
    logs = [x["log_ratio_difference"] for x in interactions]
    interaction = "DESCRIPTIVE_INTERACTION" if (
        logs and all(x is not None and abs(x) >= design["interaction_abs_log_ratio_threshold"] for x in logs)
        and logs[0] * logs[1] > 0
    ) else ("THRESHOLD_NOT_MET_OR_UNDEFINED" if logs else "NOT_RUN")
    return {"baseline_D0": reproduced, "baseline_comparisons": tests, "paired_contrasts": pairs,
            "interaction": interaction, "interaction_details": interactions}


def collect(evidence, output):
    design = read(DESIGN)
    baseline = read(E / "replay_gate.json")
    execution = read(evidence / "execution.json")
    for name in ("generated_requests", "training_steps", "parameter_perturbations", "gradient_extractions"):
        assert execution[name] == 0
    assert execution["score"] == execution["fisher"] == "NOT_RUN"
    assert read(evidence / "inputs.json") == read(E / "inputs.json")
    summary = {"execution_status": execution["status"], "replays": {}}
    full_replay, layerwise, kernels = {}, {}, {}
    for condition in execution["conditions"]:
        ID = condition["id"]
        path = evidence / ID
        summary["replays"][ID] = {"resources": condition}
        if (path / "replay.json").exists():
            replay = read(path / "replay.json")
            verify_replay(replay, baseline["sentinels"])
            full_replay[ID] = replay
            summary["replays"][ID].update(
                {"tf_vs_kv": [r["aggregate"] for r in replay["tf_vs_kv"]],
                 "tf_vs_tf": replay["tf_vs_tf"]["aggregate"], "kv_vs_kv": replay["kv_vs_kv"]["aggregate"]})
        if (path / "layerwise.json").exists():
            rows = read(path / "layerwise.json")
            assert [row["ordinal"] for row in rows] == design["layerwise_ordinals"][:len(rows)]
            reduced = []
            for row in rows:
                T = baseline["sentinels"][row["ordinal"] - 1]["generated_tokens"]
                assert [x["offset_zero_based"] for x in row["target_positions"]] == [0, (T - 1) // 2, T - 1]
                for x in row["target_positions"]:
                    T_prefix = baseline["sentinels"][row["ordinal"] - 1]["prefix_tokens"]
                    assert x["causal_cache_slots"] == T_prefix + x["offset_zero_based"]
                    delta = x["conditionals"]["target_delta_nat"]
                    plain = [repeat["paths"][row["ordinal"] - 1]["token_delta_nat"][x["offset_zero_based"]]
                             for repeat in full_replay[ID]["tf_vs_kv"]]
                    reduced.append({"ordinal": row["ordinal"], **{k: v for k, v in x.items() if k != "components"},
                                    "component_count": len(x["components"]),
                                    "instrumented_minus_plain_target_delta_nat": [delta - a for a in plain]})
            layerwise[ID] = {"status": condition["layerwise"], "sites": reduced,
                             "first_sites": dict(Counter(x["first_relative_rmse_ge_0_001"] or "NONE"
                                                         for x in reduced))}
        else:
            layerwise[ID] = {"status": condition["layerwise"], "sites": []}
        kernels[ID] = read(path / "kernels.json") if (path / "kernels.json").exists() else {
            "status": condition["kernels"]}
    summary["factorial"] = assess(full_replay, baseline, design["assessment"])
    save(output, "numerical_results.json", summary)
    save(output, "layerwise_error_summary.json", layerwise)
    save(output, "kernel_inventory.json", {"runtime": read(evidence / "runtime.json"), "configurations": kernels})
    return {"conditions_recomputed": list(full_replay), "sentinels_per_repeat": len(baseline["sentinels"]),
            "tokens_per_repeat": baseline["token_count"], "conditional_sites": sum(
                len(d["sites"]) for d in layerwise.values()), "source_binding": "MATCHED"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.evidence, args.output), indent=2, allow_nan=False))
