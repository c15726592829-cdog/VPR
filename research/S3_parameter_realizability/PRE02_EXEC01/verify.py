"""Independent CPU comparison of EXEC01 probabilities and registered acceptance gates."""
import argparse
from itertools import combinations
import math
from pathlib import Path
from statistics import fmean, quantiles

import numpy as np

from .inputs import DESIGN, check, digest, read, sha_bytes, validate_routes, write


ROUTES = ("uncached_prefix", "kv", "teacher_forced")


def compare(value, recorded):
    check(math.isclose(value, recorded, rel_tol=2e-9, abs_tol=1e-12),
          f"Independent numeric mismatch: {value} != {recorded}")


def stats(errors):
    check(errors and all(math.isfinite(x) for x in errors), "Broken replay error data")
    absolute = list(map(abs, errors))
    q = quantiles(absolute, n=100, method="inclusive") if len(absolute) > 1 else absolute * 99
    return {"tokens": len(errors), "mean_signed": fmean(errors), "mae": fmean(absolute),
            "rmse": math.sqrt(fmean(x*x for x in errors)), "max_abs": max(absolute),
            **{f"p{k}": q[k-1] for k in (50, 90, 95, 99)}}


def walk_round(root, plans):
    state_path = root / "execution_status.json"
    state = read(state_path) if state_path.exists() else {"status": "NOT_RUN"}
    weights_path = root / "reference_weight_manifest.json"
    weights = read(weights_path) if weights_path.exists() else {}
    cases = {}
    for name, row in plans.items():
        filename = root / f"{name}.json"
        if filename.exists():
            case = read(filename)
            T = row["generated_tokens"]
            check(case["route"] == name and case["generated_tokens"] == T and
                  case["prefix_tokens"] == row["prefix_tokens"] and case["finish_reason"] == row["finish_reason"],
                  "Wrong archived case metadata")
            for mode in ROUTES:
                data = case["modes"][mode]
                check(len(data["token_logp"]) == T, "Missing stored token")
                compare(math.fsum(data["token_logp"]), data["fp64_path_sum"])
            check(len(case["modes"][ROUTES[0]]["logit_row_sha256"]) == T, "Missing canonical row hashes")
            cases[name] = case
    return state, weights, cases


def paired(cases, limits):
    matrix = {}
    for a, b in combinations(ROUTES, 2):
        vector = []
        rows = {}
        for name, row in cases.items():
            left, right = row["modes"][a], row["modes"][b]
            errors = [x-y for x, y in zip(left["token_logp"], right["token_logp"], strict=True)]
            T = len(errors)
            vector.extend(errors)
            fp64 = math.fsum(errors)
            fp32 = left["fp32_path_sum"] - right["fp32_path_sum"]
            threshold = limits["path_intercept_nat"] + limits["path_per_token_nat"] * T
            maximum = max(map(abs, errors))
            rows[name] = {"token_errors_nat": errors, "max_abs_nat": maximum,
                          "fp64_signed_path_delta_nat": fp64, "fp32_signed_path_delta_nat": fp32,
                          "path_limit_nat": threshold, "finish_reason": row["finish_reason"],
                          "prefix_tokens": row["prefix_tokens"], "generated_tokens": T,
                          "position_tercile_mae": [
                              fmean(abs(x) for i, x in enumerate(errors) if (i * 3) // T == part)
                              for part in range(3)
                          ], "passed": maximum <= limits["token_max_nat"] and abs(fp64) <= threshold}
        combined = stats(vector) if vector else None
        passed = len(rows) == 16 and combined["p99"] <= limits["p99_nat"] and all(r["passed"] for r in rows.values())
        matrix[f"{a}_vs_{b}"] = {"status": ("PASS" if passed else ("FAIL" if len(rows)==16 else "INCOMPLETE")),
                                 "paths": rows, "pooled": combined}
    return matrix


def repeated(first, second, gate):
    tests = {}
    for name in first.keys() & second.keys():
        modes = {}
        for mode in ROUTES:
            a, b = first[name]["modes"][mode], second[name]["modes"][mode]
            errs = [x-y for x, y in zip(a["token_logp"], b["token_logp"], strict=True)]
            maximum = max(map(abs, errs))
            overall = abs(math.fsum(errs))
            result = {"targets": len(errs), "token_logp_max": maximum, "path_logp_abs": overall,
                      "passed": maximum <= gate["selected_logp_max_nat"] and overall <= gate["path_logp_max_nat"]}
            if mode == ROUTES[0]:
                hash_disagreements = sum(x!=y for x,y in zip(a["logit_row_sha256"], b["logit_row_sha256"], strict=True))
                result["hash_mismatches"] = hash_disagreements
                result["passed"] = result["passed"] and hash_disagreements == 0
            modes[mode] = result
        tests[name] = modes
    return {"status": "PASS" if len(tests)==16 and all(x["passed"] for v in tests.values() for x in v.values())
            else ("FAIL" if len(tests)==16 else "INCOMPLETE"), "paths": tests,
            "cross_device": "NOT_APPLICABLE_SINGLE_APPROVED_DEVICE"}


def normalized(x):
    values = x.astype(np.float64)
    centered = values - np.max(values)
    return centered - math.log(float(np.sum(np.exp(centered), dtype=np.float64)))


def shape_compare(a, b, observed_label):
    la, lb = normalized(a), normalized(b)
    p, q = np.exp(la), np.exp(lb)
    gap = la - lb
    check(abs(float(p.sum()) - 1.) < 1e-12 and abs(float(q.sum()) - 1.) < 1e-12, "Bad normalized mass")
    return {"max_abs_logp": float(np.max(np.abs(gap))), "target_signed_logp": float(gap[observed_label]),
            "total_variation": float(np.abs(p-q).sum()) / 2.,
            "kl_canonical_variant": float(np.dot(p, gap)), "kl_variant_canonical": float(np.dot(q, -gap))}


def expected_variants(spec):
    names = [f"future_content_{n}" for n in spec["future_token_ids"]]
    names += [f"future_length_{n}" for n in spec["future_alternating_lengths"]]
    names += [f"batch_{n}_{kind}" for n in spec["batch_sizes"] for kind in ("equal", "different")]
    names += [f"{side}_pad_{n}" for n in spec["padding_extra"] for side in ("left", "right")]
    return names


def shapes(root, plan, cases, source_rows, spec):
    tests, digests = {}, {}
    expected = expected_variants(spec)
    for name, row in plan.items():
        filename = root / "round1" / f"{name}.shapes.json"
        if not filename.exists():
            continue
        captured = root / "restricted_shape_logits" / f"{name}.npz"
        saved = read(filename)
        count = row["generated_tokens"]
        offsets = [0, (count-1)//2, count-1]
        check([(s["offset"], s["variant"]) for s in saved] == [(i,n) for i in offsets for n in expected],
              "Frozen shape coverage or order differs")
        by_offset = {i: [] for i in offsets}
        digests[name] = digest(captured)
        with np.load(captured, allow_pickle=False) as data:
            for row in saved:
                i = row["offset"]
                base, other = data[f"{i}_base"], data[f"{i}_{row['variant']}"]
                sha = sha_bytes(base.tobytes())
                check(sha == cases[name]["modes"][ROUTES[0]]["logit_row_sha256"][i],
                      "Probe anchor differs from canonical execution")
                metrics = shape_compare(base, other, source_rows[name]["suffix"][i])
                for k, v in metrics.items():
                    compare(v, row[k])
                passed = (metrics["max_abs_logp"] <= spec["max_logp_abs_nat"] and
                          metrics["total_variation"] <= spec["max_total_variation"] and
                          all(row[k] for k in ("prefix_ok", "position_ok", "mask_ok", "eos_rule_ok")))
                check(passed == row["passed"], "Shape classification mismatch")
                by_offset[i].append({**row, **metrics})
        tests[name] = [r for i in offsets for r in by_offset[i]]
    passed = len(tests)==len(plan) and all(r["passed"] for t in tests.values() for r in t)
    return {"status": "PASS" if passed else ("FAIL" if len(tests)==len(plan) else "INCOMPLETE"),
            "planned": len(plan)*3*len(expected), "computed": sum(map(len, tests.values())),
            "paths": tests, "restricted_logits_sha256": digests}


def duration_stats(rows):
    durations = [d for _, d in rows]
    if not durations:
        return None
    q = quantiles(durations, n=100, method="inclusive") if len(rows)>1 else durations*99
    return {"calls": len(rows), "seconds": math.fsum(durations), "input_tokens": sum(n for n, _ in rows),
            "p50_seconds": q[49], "p95_seconds": q[94],
            "calls_per_second": len(rows)/math.fsum(durations),
            "context_tokens_per_second": sum(n for n, _ in rows)/math.fsum(durations)}


def performance(rounds, states):
    kinds = {}
    for name in ROUTES:
        total, cutoffs = [], (128, 511, 1023, 1024)
        bands = {k: [] for k in cutoffs}
        inputs = {k: [] for k in (128, 256, 512, 1024, 2048, 4096)}
        for cases in rounds:
            for record in cases.values():
                times = record["timings"][name]
                total.extend(times)
                for n in cutoffs:
                    if record["generated_tokens"] <= n:
                        bands[n].extend(times)
                        break
                for row in times:
                    matches = [k for k in inputs if row[0] <= k]
                    if matches:
                        inputs[matches[0]].append(row)
        kinds[name] = {"total": duration_stats(total), "generated_length_max": {k: duration_stats(v) for k,v in bands.items()},
                      "input_length_max": {k: duration_stats(v) for k,v in inputs.items()}}
    return {"mode_timings": kinds, "round_execution_metadata": states,
            "score": "NOT_RUN", "score_measurement": None}


def verify(root, out, source):
    design = read(DESIGN)
    plan = {r["path_id"]: r for r in read(DESIGN.parents[3] /
              design["kernel_validation"]["paths"])["selected_paths"]}
    source_rows, _ = validate_routes(source, design)
    raw = {row["path_id"]: row for row in source_rows}
    stage = design["kernel_validation"]
    states, weights, rounds = zip(*(walk_round(root / f"round{i}", plan) for i in (1,2)))
    known = [w for w in weights if w]
    complete_integrity = all(s["status"] == "COMPLETE" for s in states) and len(known)==2
    integrity = complete_integrity and all(
        w["promoted_fp32"] == w["device_fp32_before"] == w["device_fp32_after"] for w in known
    ) and known[0]["promoted_fp32"] == known[1]["promoted_fp32"] and known[0]["bf16_source"] == known[1]["bf16_source"]
    if complete_integrity:
        proof = [read(root/f"round{i}"/"validated_inputs.json") for i in (1,2)]
        integrity = (integrity and proof[0] == proof[1] and states[0]["resource"]["physical_index"] ==
                     states[1]["resource"]["physical_index"] and states[0]["resource"]["driver"] ==
                     states[1]["resource"]["driver"])
    vr = [paired(cases, stage["replay_gate"]) for cases in rounds]
    vs = shapes(root, plan, rounds[0], raw, stage["shape"])
    vp = repeated(*rounds, stage["repeat_gate"])
    pass_gate = integrity and vs["status"] == vp["status"] == "PASS" and all(
        pair["status"] == "PASS" for one in vr for pair in one.values())
    if pass_gate:
        state = "REFERENCE_GATE_PASSED_SCORE_PENDING_RESOURCE_APPROVAL"
    elif complete_integrity or any(r["status"] == "INTEGRITY_GATE_FAILED" for r in states):
        state = "STOPPED_REFERENCE_KERNEL_GATE_FAILED"
    else:
        state = "RESOURCE_BLOCKED" if any(x["status"]=="RESOURCE_BLOCKED" for x in states) else "EXECUTION_BLOCKED"
    status = {
        "status": state, "reference_gate": "PASS" if pass_gate else ("FAIL" if complete_integrity else "INCOMPLETE"),
        "reference_integrity": "PASS" if integrity else ("FAIL" if complete_integrity else "INCOMPLETE"),
        "planned_paths": list(plan), "rounds": list(states), "same_device_repetition": vp["status"],
        "planned_paths_per_round": 16, "executed_paths_per_round": [len(c) for c in rounds],
        "planned_shape_interventions": vs["planned"], "executed_shape_interventions": vs["computed"],
        "shape_gate": vs["status"], "score_status": "NOT_RUN",
        "score_reason": "AWAITING_SCORE_RESOURCE_ENVELOPE" if pass_gate else "REFERENCE_GATE_NOT_PASSED",
        "new_generation_requests": 0, "training_steps": 0, "persistent_parameter_updates": 0,
        "geometry_status": "NOT_RUN",
    }
    for st in states:
        for name in ("new_generation_requests", "training_steps", "persistent_parameter_updates",
                     "gradient_extractions", "temporary_perturbations"):
            check(st.get(name, 0) == 0, "Work exceeded forward authorization")
    out.mkdir(exist_ok=True)
    write(out/"execution_status.json", status)
    write(out/"numerical_results.json", {"replay_pairs": vr, "shape_probes": vs, "repetition": vp,
                                          "reference_gate": status["reference_gate"]})
    write(out/"reference_weight_manifest.json", {"rounds": list(weights), "unchanged": integrity})
    write(out/"gpu_resource_summary.json", performance(rounds, states))
    print(f"{state}; round paths {status['executed_paths_per_round']}; shapes {vs['computed']}/{vs['planned']}",
          flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "output", "source"):
        p.add_argument("--"+field, type=Path, required=True)
    opts = p.parse_args()
    verify(opts.run, opts.output, opts.source)


if __name__ == "__main__":
    main()
