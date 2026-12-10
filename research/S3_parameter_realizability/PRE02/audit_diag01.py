"""Independently recompute DIAG01 from pinned Git evidence without importing its implementation."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import quantiles
import subprocess

ROOT = Path(__file__).resolve().parents[3]
REVIEWED = "198cec090c4c0abf400c40c6f5c04fad223b9307"
SUPPLEMENT = "c0957828c1c5069e4b87318d880c9c9e1c568fe6"
PRE01 = "76035519a114bbb0b76852787a8ba96bfd1c5153"
AUDIT = "validation/RQ03_S3_PRE01_DIAG01"
DESIGN = "research/S3_parameter_realizability/PRE01_DIAG01/design.json"


def git_blob(commit, path):
    return subprocess.check_output(("git", "cat-file", "blob", f"{commit}:{path}"), cwd=ROOT)


def load(commit, path):
    return json.loads(git_blob(commit, path))


def check(condition, description):
    if not condition:
        raise ValueError(description)


def compare(value, expected):
    check(math.isclose(value, expected, rel_tol=2e-11, abs_tol=1e-12),
          f"Numeric discrepancy: {value!r} != {expected!r}")


def verify_manifest(commit, scope):
    rows = load(commit, f"{scope}/artifact_manifest.json")["files"]
    paths = set()
    for row in rows:
        name = row["path"]
        data = git_blob(commit, name)
        check(name not in paths, f"Duplicate manifest entry: {name}")
        check(len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"], name)
        paths.add(name)
    return paths


def metrics(series):
    n = len(series)
    check(n > 0 and all(math.isfinite(x) for x in series), "Incomplete or nonfinite errors")
    absolute = list(map(abs, series))
    percentiles = quantiles(absolute, n=100, method="inclusive") if n > 1 else absolute * 99
    return {
        "tokens": n,
        "mean_signed_nat": math.fsum(series) / n,
        "mae_nat": math.fsum(absolute) / n,
        "p99_absolute_nat": percentiles[98],
        "rmse_nat": math.sqrt(math.fsum(x * x for x in series) / n),
        "max_absolute_nat": max(absolute),
        "tokens_over_0_02": sum(x > .02 for x in absolute),
    }


def check_metrics(actual, stored):
    for name, value in actual.items():
        compare(value, stored[name])


def verify_pair(repeat, baseline, gate):
    merged = []
    paths = []
    for number, (row, old) in enumerate(zip(repeat["paths"], baseline, strict=True), 1):
        deltas = row["token_delta_nat"]
        check(row["ordinal"] == number and len(deltas) == old["generated_tokens"], "Wrong path identity or length")
        summary = metrics(deltas)
        check_metrics(summary, row)
        delta = math.fsum(deltas)
        compare(delta, row["path_signed_nat"])
        compare(abs(delta), row["path_absolute_nat"])
        compare(math.exp(delta), row["observed_path_ratio"])
        historical = row["historical_fp32_path_signed_nat"]
        compare(abs(historical), row["historical_fp32_path_absolute_nat"])
        compare(historical - delta, row["path_reduction_difference_nat"])
        limit = gate["path_abs_nat_intercept"] + gate["path_abs_nat_per_token"] * len(deltas)
        compare(limit, row["path_limit_nat"])
        paths.append({
            "ordinal": number,
            "token_limit_exceeded": summary["max_absolute_nat"] > gate["path_token_max_nat"],
            "path_limit_exceeded": abs(historical) > limit,
            "path_fp64_signed_nat": delta,
            "path_fp32_difference_reported_nat": historical,
            "rmse_nat": summary["rmse_nat"],
        })
        merged.extend(deltas)
    summary = metrics(merged)
    check_metrics(summary, repeat["aggregate"])
    token_failed = sum(x["token_limit_exceeded"] for x in paths)
    path_failed = sum(x["path_limit_exceeded"] for x in paths)
    check(token_failed == repeat["aggregate"]["paths_with_token_failure"], "Token failure count")
    check(path_failed == repeat["aggregate"]["path_failures"], "Path failure count")
    gate_failed = bool(token_failed or path_failed or summary["p99_absolute_nat"] > gate["pooled_p99_nat"])
    check(repeat["aggregate"]["original_gate"] == ("FAIL" if gate_failed else "PASS"), "Gate outcome")
    return {**summary, "token_failed_paths": token_failed, "path_failed_paths": path_failed,
            "path_detail": paths, "failed": gate_failed}


def check_repetition(replay):
    tf, kv = (replay[key] for key in ("tf_vs_tf", "kv_vs_kv"))
    repetitions = replay["tf_vs_kv"]
    check(tf["aggregate"]["max_absolute_nat"] == 0, "Reconstruction requires exactly zero logged TF difference")
    a, b = (r["paths"] for r in repetitions)
    merged = []
    for first, second, tf_row, kv_row in zip(a, b, tf["paths"], kv["paths"], strict=True):
        n = first["tokens"]
        check_metrics(metrics([0.0] * n), tf_row)
        check(tf_row["tokens"] == n and kv_row["tokens"] == n, "Wrong repeat lengths")
        delta = [e2 - e1 for e1, e2 in zip(first["token_delta_nat"], second["token_delta_nat"], strict=True)]
        check_metrics(metrics(delta), kv_row)
        compare(math.fsum(delta), kv_row["path_signed_nat"])
        merged.extend(delta)
    k = metrics(merged)
    check_metrics(k, kv["aggregate"])
    check_metrics(metrics([0.0] * len(merged)), tf["aggregate"])
    return {"tf_tf_from_logged_zero_summary": tf["aggregate"]["rmse_nat"], "kv_kv_inferred": k}


def compare_conditions(by_case, published, spec):
    results = {}
    contrasts = (
        ("D0", "D1"), ("D2", "D3"), ("D0", "D2"), ("D1", "D3"),
    )
    for reference, changed in contrasts:
        label = f"{changed}_vs_{reference}"
        pairs = []
        for i, (base, alternate) in enumerate(zip(by_case[reference], by_case[changed], strict=True)):
            reduction = {m: (base[m] - alternate[m]) / base[m] for m in ("rmse_nat", "p99_absolute_nat")}
            improves = sum(a["rmse_nat"] > b["rmse_nat"] for a, b in
                           zip(base["path_detail"], alternate["path_detail"], strict=True))
            saved = published["paired_contrasts"][label]["repeats"][i]
            for m, amount in reduction.items():
                compare(amount, saved["relative_reduction"][m])
            check(improves == saved["paths_rmse_decreased"], "Wrong paired count")
            substantial = (min(reduction.values()) >= spec["substantial_paired_p99_and_rmse_reduction"]
                           and improves >= spec["minimum_paths_showing_reduction"])
            check(substantial == saved["substantial"], "Wrong contrast call")
            pairs.append({"relative_reduction": reduction, "paths_improved": improves, "substantial": substantial})
        results[label] = pairs
    interaction = []
    for i in range(2):
        a, b, c, d = (by_case[key][i]["rmse_nat"] for key in ("D0", "D1", "D2", "D3"))
        value = math.log((d / c) / (b / a))
        difference = (d - c) - (b - a)
        compare(value, published["interaction_details"][i]["log_ratio_difference"])
        compare(difference, published["interaction_details"][i]["absolute_scale_difference_nat"])
        interaction.append(value)
    applied = (min(map(abs, interaction)) >= spec["interaction_abs_log_ratio_threshold"]
               and interaction[0] * interaction[1] > 0)
    check(applied == (published["interaction"] == "DESCRIPTIVE_INTERACTION"), "Wrong interaction call")
    return {"factorial_contrasts": results, "interaction_log_ratio": interaction,
            "interaction_threshold_met": applied}


def verify_layerwise(condition, rows, sentinels, spec, summary):
    check([row["ordinal"] for row in rows] == spec["layerwise_ordinals"], "Probe path coverage")
    output = []
    cutoff = spec["layer_localization"]["first_significant_scale_relative_rmse"]
    factor = spec["layer_localization"]["jump_factor"]
    for row in rows:
        ordinal = row["ordinal"]
        T = sentinels[ordinal - 1]["generated_tokens"]
        P = sentinels[ordinal - 1]["prefix_tokens"]
        offsets = [0, (T - 1) // 2, T - 1]
        check([site["offset_zero_based"] for site in row["target_positions"]] == offsets, "Probe offsets")
        for offset, site in zip(offsets, row["target_positions"], strict=True):
            check(site["causal_cache_slots"] == P + offset, "Wrong cache span")
            components = site["components"]
            for value in components.values():
                check(value["elements"] > 0 and all(math.isfinite(value[k]) and value[k] >= 0
                      for k in ("rmse", "relative_rmse", "max_absolute")), "Invalid activation summary")
                check(value["rmse"] <= value["max_absolute"] + 1e-12, "Activation norm relation")
            first = next((name for name, value in components.items() if value["relative_rmse"] >= cutoff), None)
            check(first == site["first_relative_rmse_ge_0_001"], "First activation divergence mismatch")
            reachable = [(n, m["relative_rmse"]) for n, m in components.items()
                         if n == "embedding" or n.endswith("_residual")]
            jumps = [n for (_, before), (n, after) in zip(reachable, reachable[1:])
                     if after >= cutoff and after >= factor * before]
            check(jumps == site["residual_jumps"], "Residual change mismatch")
            x = site["conditionals"]
            tv, a, b = (x[k] for k in ("total_variation", "kl_tf_kv_nat", "kl_kv_tf_nat"))
            check(all(math.isfinite(val) for val in x.values()), "Invalid conditional statistics")
            check(0 <= tv <= 1 and a >= -1e-12 and b >= -1e-12, "Invalid divergence range")
            check(tv ** 2 <= min(a, b) / 2 + 1e-12, "Conditional Pinsker inconsistency")
            compare(abs(x["target_delta_nat"]), components["target_logprob"]["max_absolute"])
            for k in ("tf_mass_residual", "kv_mass_residual"):
                check(abs(x[k]) < 1e-5, "Unnormalized conditional evidence")
            output.append({"ordinal": ordinal, "offset": offset, "first": first, "TV": tv,
                           "KL_TF_KV": a, "KL_KV_TF": b, "activation_components": len(components)})
    check(len(output) == len(summary[condition]["sites"]) == 6, "Conditional count mismatch")
    return {"sites": output, "first_sites": dict(Counter(x["first"] or "NONE" for x in output))}


def supplement():
    base = "validation/RQ03_T001_SUPPLEMENT01"
    paths = verify_manifest(SUPPLEMENT, base)
    runs = {}
    for name in ("M1", "M2"):
        p = f"{base}/{name}"
        check(all(f"{p}/{n}" in paths for n in ("execution.json", "independent.json", "statistics.json")),
              "Missing supplementary evidence")
        run = load(SUPPLEMENT, f"{p}/execution.json")
        review = load(SUPPLEMENT, f"{p}/independent.json")
        check(run["status"] == "COMPLETE" and review["status"] == "PASS", "Incomplete CPU supplement")
        check(run["counts"]["pairs"] == review["mother_pairs"] == 640, "Wrong M1/M2 count")
        check(run["counts"]["directions"] == review["directions"], "Wrong M1/M2 directions")
        runs[name] = {"execution": run["status"], "independent": review["status"], **run["counts"]}
    return {"commit": SUPPLEMENT, "manifest_files": len(paths), "results": runs}


def audit():
    paths = verify_manifest(REVIEWED, AUDIT)
    manifest = load(REVIEWED, f"{AUDIT}/artifact_manifest.json")
    design = load(REVIEWED, DESIGN)
    recorded = load(REVIEWED, f"{AUDIT}/numerical_results.json")
    layers = load(REVIEWED, f"{AUDIT}/layerwise_error_summary.json")
    old = load(PRE01, "validation/RQ03_S3_PRE01/replay_gate.json")
    execution = load(REVIEWED, f"{AUDIT}/gpu_evidence/execution.json")
    inputs = load(REVIEWED, f"{AUDIT}/gpu_evidence/inputs.json")
    runtime = load(REVIEWED, f"{AUDIT}/gpu_evidence/runtime.json")
    check(inputs == load(PRE01, "validation/RQ03_S3_PRE01/inputs.json"), "Frozen input mismatch")
    check(not runtime["matmul_allow_tf32"] and not runtime["cudnn_allow_tf32"], "Unexpected TF32 control")
    check(execution["execution_commit"] == manifest["execution_commit"] and
          execution["protocol_commit"] == manifest["protocol_commit"], "Provenance mismatch")
    check(hashlib.sha256(git_blob(REVIEWED, DESIGN)).hexdigest() == execution["design_sha256"],
          "Executed design differs")
    for name in ("generated_requests", "training_steps", "gradient_extractions", "parameter_perturbations"):
        check(execution[name] == 0, name)
    check(execution["score"] == execution["fisher"] == "NOT_RUN", "Unexpected downstream stage")
    cases = {}
    repeats = {}
    layerwise = {}
    kernel_route = {}
    for condition, plan in zip(execution["conditions"], design["configurations"], strict=True):
        cid = condition["id"]
        check(all(condition[k] == plan[k] for k in ("id", "dtype", "attention")), "Wrong condition")
        check(all(condition[k] == "COMPLETE" for k in ("status", "replay", "layerwise", "kernels")),
              "Incomplete condition")
        scope = f"{AUDIT}/gpu_evidence/{cid}"
        kernels = load(REVIEWED, f"{scope}/kernels.json")
        check(set(kernels) == {"TF", "KV_PREFILL", "KV_DECODE"}, "Incorrect sampling stages")
        for phase in kernels.values():
            check(phase["status"] == "COMPLETE" and phase["cuda_kernels"], "Missing CUDA trace")
        kernel_route[cid] = {name: list(row["attention_aten"]) for name, row in kernels.items()}
        replay = load(REVIEWED, f"{scope}/replay.json")
        check([r["repeat"] for r in replay["tf_vs_kv"]] == [1, 2], "Wrong repeat order")
        cases[cid] = [verify_pair(r, old["sentinels"], design["original_thresholds"]) for r in replay["tf_vs_kv"]]
        for independent, stored in zip(cases[cid], recorded["replays"][cid]["tf_vs_kv"], strict=True):
            check_metrics({k: independent[k] for k in metrics([0.0])}, stored)
        repeats[cid] = check_repetition(replay)
        layerwise[cid] = verify_layerwise(cid, load(REVIEWED, f"{scope}/layerwise.json"), old["sentinels"], design, layers)
    interactions = compare_conditions(cases, recorded["factorial"], design["assessment"])
    d0 = []
    for result in cases["D0"]:
        relative = {key: abs(result[key] - old[prior]) / old[prior] for key, prior in (
            ("p99_absolute_nat", "p99_token_abs_nat"), ("max_absolute_nat", "max_token_abs_nat"))}
        three_failed = result["token_failed_paths"] == 8 and result["path_failed_paths"] > 0 and result["p99_absolute_nat"] > .01
        within = max(relative.values()) <= design["assessment"]["d0_original_p99_and_max_relative_deviation"]
        d0.append({"three_failed": three_failed, "quantitative": three_failed and within, "relative_differences": relative})
    reproduction = "QUANTITATIVE" if all(x["quantitative"] for x in d0) else (
        "QUALITATIVE" if all(x["three_failed"] for x in d0) else "NOT_REPRODUCED")
    check(reproduction == recorded["factorial"]["baseline_D0"], "Wrong D0 reproduction")
    count = sum(r["tokens"] for rounds in cases.values() for r in rounds)
    site_count = sum(len(c["sites"]) for c in layerwise.values())
    check((count, site_count) == (13624, 24), "Incorrect audit coverage")
    return {"reviewed_commit": REVIEWED, "manifest_files": len(paths), "token_errors": count,
            "conditional_sites": site_count, "replay": cases, "repetition": repeats,
            "layerwise": layerwise, "kernel_aten_routes": kernel_route,
            "d0_reproduction": reproduction, "d0_details": d0,
            **interactions, "supplement": supplement(),
            "unavailable": ["original_tf_kv_sidewise_fp32_sums", "standalone_repeat_vectors",
                            "unredacted_conditional_pmf", "raw_activation_tensors", "historical_e001_logits"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = audit()
    args.output.write_bytes((json.dumps(out, indent=2, allow_nan=False) + "\n").encode())
    print(f"Verified {out['token_errors']} token differences, {out['conditional_sites']} conditional summaries, "
          f"DIAG01 and M1/M2 manifests; D0 {out['d0_reproduction']}")


if __name__ == "__main__":
    main()
