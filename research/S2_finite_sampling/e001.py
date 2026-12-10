"""Recompute E001 estimates from text-free records and evaluate finite-sample forecasts."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm

from vpr.frontier import SuccessCosts
from vpr.io import read_config

from .finite_tilt import moments, sample_counts, solve, tilt


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "validation/RQ01_E001"
LABELS = ("V0", "V1")
BATCHES = ("A", "B")


def key(row):
    return row["dataset"], row["question_id"], row["prefix_id"]


def frozen_inputs(design):
    for filename, expected in design["sources"].items():
        observed = hashlib.sha256((ARCHIVE / filename).read_bytes()).hexdigest()
        if observed != expected:
            raise ValueError(f"SHA-256 mismatch for E001 input {filename}.")
    prefixes = json.loads((ARCHIVE / "prefix_summary.json").read_text(encoding="utf-8"))
    plan = {key(row): row for row in prefixes["prefixes"]}
    if len(plan) != prefixes["planned_count"] or len(plan) != len(prefixes["prefixes"]):
        raise ValueError("Duplicate or incomplete planned slots.")
    with (ARCHIVE / "rollout_audit.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    seen, seeds = set(), set()
    grouped = defaultdict(list)
    formal_path = ROOT / "experiments/E001/formal.yaml"
    if hashlib.sha256(formal_path.read_bytes()).hexdigest() != design["formal_config_sha256"]:
        raise ValueError("SHA-256 mismatch for the E001 frozen config.")
    formal = read_config(formal_path)
    cap = formal["generation"]["max_new_tokens"]
    g_max = formal["generation"]["rollouts_per_batch"]
    for row in rows:
        prefix = plan.get(key(row))
        g = int(row["rollout_id"])
        generated = int(row["generated_tokens"])
        batch = row["batch_id"]
        identity = (*key(row), batch, g)
        seed = int(row["seed"])
        if (not prefix or not prefix["constructed"] or identity in seen or seed in seeds
                or row["run_id"] != design["run_id"] or not 0 <= g < g_max
                or batch not in BATCHES or not 0 <= generated <= cap
                or row["dataset_revision"] != prefix["dataset_revision"]
                or int(row["prefix_tokens"]) != prefix["prefix_tokens"]
                or any(row[v + "_correct"] not in {"True", "False"} for v in LABELS)):
            raise ValueError(f"Invalid E001 record identity or metadata {identity}.")
        seen.add(identity)
        seeds.add(seed)
        row.update(rollout_id=g, generated_tokens=generated, seed=seed)
        grouped[(*key(row), batch)].append(row)
    for k, prefix in plan.items():
        for batch in BATCHES:
            records = grouped[(*k, batch)]
            if len(records) != g_max * prefix["constructed"]:
                raise ValueError(f"Incomplete frozen E001 batch {(*k, batch)}.")
            records.sort(key=lambda r: r["rollout_id"])
    return plan, grouped, rows, formal


def grand_mean(rows, field):
    groups = defaultdict(list)
    for row in rows:
        if row[field] is not None:
            groups[(row["dataset"], row["question_id"])].append(row[field])
    return float(np.mean([np.mean(values) for values in groups.values()])) if groups else None


def question_interval(rows, field, repetitions, rng):
    by_dataset = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_dataset[row["dataset"]][row["question_id"]].append(row[field])
    draws = []
    for questions in sorted(by_dataset.values(), key=lambda group: tuple(sorted(group))):
        means = np.array([np.mean(questions[q]) for q in sorted(questions)])
        index = rng.integers(len(means), size=(repetitions, len(means)))
        draws.append(means[index])
    if not draws:
        return None
    return np.quantile(np.concatenate(draws, axis=1).mean(axis=1), [.025, .975]).tolist()


def counts_and_fit(records, label, delta):
    success = np.array([r["generated_tokens"] for r in records if r[label + "_correct"] == "True"])
    cost, mass = np.unique(success, return_counts=True)
    u, status, saturation = solve(cost, mass, delta)
    info = {"status": str(status[0]), "M": len(success)}
    if not len(success):
        return info, cost, mass
    info.update(mean=float(np.mean(success)), variance=float(np.var(success)), saturation_kl=float(saturation[0]))
    if len(success) < 2:
        return info, cost, mass
    # The historical estimand uses a finite proxy at saturation and u=0 for a constant A.
    if status[0] != "interior":
        old_point = SuccessCosts(cost, mass).solve(delta)
        info.update(u=old_point.frozen_u, gain=old_point.gain)
    else:
        evaluated = tilt(cost, mass, u)
        info.update(u=float(u[0]), gain=info["mean"] - float(evaluated.mean[0]),
                    influence_variance=float(evaluated.influence_variance[0]))
    return info, cost, mass


def observed(plan, grouped, formal, settings, label):
    options = formal["analysis"]
    delta = settings["delta"]
    margin = max(options["kl_abs_tolerance"], options["kl_relative_tolerance"] * delta)
    scales = {}
    references = {}
    for g in settings["g"]:
        prefixes = {}
        for k, p in sorted(plan.items()):
            batch_a, batch_b = (grouped[(*k, batch)][:g] for batch in BATCHES)
            a, ca, ma = counts_and_fit(batch_a, label, delta)
            b, cb, mb = counts_and_fit(batch_b, label, delta)
            if not p["constructed"]:
                a["status"] = b["status"] = "not_constructed"
            row = dict(zip(("dataset", "question_id", "prefix_id"), k, strict=True))
            row.update(A=a, B=b, constructed=p["constructed"], missing_reason=p["missing_reason"],
                       fixed_relative=None, same_relative=None, fixed_gain=None, same_gain=None,
                       B_kl=None, A_kl=None, drift=None, abs_drift=None, variance_ratio_drift=None,
                       quality_fixed=False, quality_independent=False)
            if len(batch_a) == g and len(batch_b) == g and min(a["M"], b["M"]) >= 2:
                ta, tb = tilt(ca, ma, a["u"]), tilt(cb, mb, a["u"])
                gain = b["mean"] - float(tb.mean[0])
                drift = float(tb.kl[0] - ta.kl[0])
                quality_base = min(a["M"], b["M"]) >= options["min_success_per_batch"] and all(
                    x[label + "_verification_status"] != "gold_unparseable" for x in batch_a + batch_b
                )
                if b["status"] == "saturated":
                    relative_ess = float(mb[0] / b["M"])
                else:
                    relative_ess = float(tilt(cb, mb, b["u"]).ess_fraction[0])

                def quality(ess_fraction):
                    return (quality_base and a["mean"] > 0 and b["mean"] > 0
                            and ess_fraction >= options["min_relative_ess"]
                            and ess_fraction * b["M"] >= options["min_ess"])

                row.update(
                    A_kl=float(ta.kl[0]), B_kl=float(tb.kl[0]), drift=drift, abs_drift=abs(drift),
                    fixed_gain=gain, same_gain=b["gain"],
                    fixed_relative=gain / b["mean"] if b["mean"] else None,
                    same_relative=b["gain"] / b["mean"] if b["mean"] else None,
                    variance_ratio_drift=delta * (b["variance"] / a["variance"] - 1.) if a["variance"] else None,
                    quality_fixed=(quality(float(tb.ess_fraction[0])) and abs(drift) <= margin
                                   and float(tb.kl[0]) <= delta + margin),
                    quality_independent=quality(relative_ess),
                )
            prefixes[k] = row
            if g == max(settings["g"]):
                references[k] = (ca, ma)
        scales[g] = prefixes
    return scales, references


def resampling(cost, counts, g, settings, seed):
    """Independent multinomial draws from the entire A128 joint empirical law."""
    rng_a, rng_b = map(np.random.default_rng, seed.spawn(2))
    n = settings["resample_repetitions"]
    p = counts / counts.sum()
    success = counts.sum() / max(settings["g"])
    kwargs = {"g": g, "success": success}
    a = sample_counts(rng_a, p, n, **kwargs)
    b = sample_counts(rng_b, p, n, **kwargs)
    u, status, _ = solve(cost, a, settings["delta"])
    keep = (status == "interior") & (b.sum(axis=1) >= 2)
    delta = settings["delta"]
    drift = tilt(cost, b[keep], u[keep]).kl - delta
    return {
        "status_A": dict(Counter(status.tolist())), "B_below_two": int(np.sum(b.sum(axis=1) < 2)),
        "n_interior_pairs": int(keep.sum()), "target_error": moments(drift),
        "over_budget": float(np.mean(drift > 1e-12)) if len(drift) else None,
        "over_margin": float(np.mean(drift > settings["drift_margin"])) if len(drift) else None,
        "abs_over_margin": float(np.mean(np.abs(drift) > settings["drift_margin"])) if len(drift) else None,
        "abs_q95": float(np.quantile(np.abs(drift), .95)) if len(drift) else None,
        "bias": float(np.mean(drift)) if len(drift) else None,
    }


def forecast(scales, references, settings, generator):
    g_max = max(scales)
    lookup = {}
    for k, (cost, counts) in references.items():
        a = scales[g_max][k]["A"]
        if a["status"] != "interior":
            continue
        squared = (cost - a["mean"]) ** 2
        variance_v = float(np.average((squared - a["variance"]) ** 2, weights=counts))
        lookup[k] = {
            "influence": a["influence_variance"],
            "variance_ratio": settings["delta"] ** 2 * variance_v / a["variance"] ** 2,
        }
    seeds = iter(generator.spawn(len(scales) * len(references)))
    results = {}
    for g, rows in scales.items():
        results[g] = {}
        for k, row in rows.items():
            seed = next(seeds)
            ref = lookup.get(k)
            output = {"A128_reference_status": scales[g_max][k]["A"]["status"]}
            results[g][k] = output
            if ref is None:
                continue
            other = [v["influence"] for ref_key, v in lookup.items() if ref_key[1] != k[1]]
            output["bootstrap"] = resampling(*references[k], g, settings, seed)
            if row["A"]["status"] == "interior" and row["drift"] is not None:
                factor = 1. / row["A"]["M"] + 1. / row["B"]["M"]
                output["target_error"] = row["B_kl"] - settings["delta"]
                output["normal_variance_predictions"] = {
                    "count_only": float(np.mean(other)) * factor,
                    "cost_variance_ratio": ref["variance_ratio"] * factor,
                    "influence_function": ref["influence"] * factor,
                }
    return results


def forecast_metrics(predictions, plan, keys, settings):
    result = {}
    for model in ("count_only", "cost_variance_ratio", "influence_function", "empirical_resampling"):
        scores = []
        for k in keys:
            row = predictions[k]
            if "target_error" not in row or row["bootstrap"]["abs_q95"] is None:
                continue
            observed = row["target_error"]
            if model == "empirical_resampling":
                simulated = row["bootstrap"]
                pred_square = simulated["target_error"]["rmse_zero"] ** 2
                width = simulated["abs_q95"]
                probability = simulated["over_margin"]
            else:
                pred_square = row["normal_variance_predictions"][model]
                width = norm.ppf(.975) * np.sqrt(pred_square)
                probability = float(norm.sf(settings["drift_margin"] / np.sqrt(pred_square))) if pred_square > 0 else 0.
            scores.append({
                **plan[k], "prediction_MSE": pred_square, "observed_MSE": observed ** 2,
                "covered": abs(observed) <= width, "observed_over_margin": observed > settings["drift_margin"],
                "pred_over_margin": probability,
                "brier_over_margin": (probability - (observed > settings["drift_margin"])) ** 2,
            })
        result[model] = {"prefixes": len(scores), **{
            f: grand_mean(scores, f)
            for f in ("prediction_MSE", "observed_MSE", "covered", "observed_over_margin",
                      "pred_over_margin", "brier_over_margin")
        }}
    return result


def summarize(scales, plan, predictions, settings, rng):
    common = set.intersection(*[{k for k, row in rows.items() if row["drift"] is not None} for rows in scales.values()])
    common_prediction = set.intersection(*[
        {k for k, row in rows.items() if "target_error" in row and row["bootstrap"]["abs_q95"] is not None}
        for rows in predictions.values()
    ])
    final = {"common_estimable_keys": sorted(common), "common_prediction_keys": sorted(common_prediction), "scales": {}}
    delta, margin = settings["delta"], settings["drift_margin"]
    repeats = settings["question_bootstrap_repetitions"]
    for g, rows in scales.items():
        used = [row for row in rows.values() if row["drift"] is not None]
        shared = [rows[k] for k in sorted(common)]
        strata = defaultdict(Counter)
        for row in rows.values():
            tally = strata[(row["dataset"], row["prefix_id"])]
            tally.update(planned=1, constructed=int(row["constructed"]), estimable=int(row["drift"] is not None),
                         common=int(key(row) in common))
        final["scales"][g] = {
            "planned": len(rows), "constructed": sum(row["constructed"] for row in rows.values()),
            "dual_batch_estimable": len(used), "common_estimable": len(shared),
            "A_status": dict(Counter(row["A"]["status"] for row in rows.values())),
            "B_status": dict(Counter(row["B"]["status"] for row in rows.values())),
            "coverage_by_dataset_and_prefix": {" / ".join(k): dict(v) for k, v in sorted(strata.items())},
            "same_relative_question_mean": grand_mean(used, "same_relative"),
            "fixed_relative_question_mean": grand_mean(used, "fixed_relative"),
            "over_target": sum(row["B_kl"] > delta for row in used),
            "absolute_drift_over_margin": sum(row["abs_drift"] > margin for row in used),
            "over_target_plus_margin": sum(row["B_kl"] > delta + margin for row in used),
            "common_abs_drift_prefix_mean": float(np.mean([r["abs_drift"] for r in shared])) if shared else None,
            "common_abs_drift_question_mean": grand_mean(shared, "abs_drift"),
            "common_abs_drift_question_ci": question_interval(shared, "abs_drift", repeats, rng),
            "quality_fixed": sum(row["quality_fixed"] for row in used),
            "quality_independent": sum(row["quality_independent"] for row in used),
            "forecast_all_available": forecast_metrics(predictions[g], plan, sorted(rows), settings),
            "forecast_common_support": forecast_metrics(predictions[g], plan, sorted(common_prediction), settings),
        }
    high = max(scales)
    for g in scales:
        diffs = [scales[g][k] | {"change": scales[g][k]["abs_drift"] - scales[high][k]["abs_drift"]} for k in sorted(common)]
        final["scales"][g]["common_abs_drift_minus_G128"] = {
            "question_mean": grand_mean(diffs, "change"),
            "question_ci": question_interval(diffs, "change", repeats, rng),
        }
    return final


def run(design, inputs):
    plan, grouped, rows, formal = inputs
    settings = design["e001"]
    if (settings["delta"] != formal["analysis"]["primary_kl_nats"]
            or max(settings["g"]) != formal["generation"]["rollouts_per_batch"]):
        raise ValueError("E001 analysis settings diverge from the frozen primary condition.")
    output = {
        "status": "EXECUTED_EXPLORATORY", "run_id": design["run_id"],
        "evidence_commit": design["evidence_commit"], "sha256": design["sources"],
        "rows": len(rows), "planned": len(plan), "constructed": sum(p["constructed"] for p in plan.values()),
        "reference_scope": "Exact joint empirical law of A128 per prefix, sampled by independent multinomial draws.",
        "verifiers": {},
    }
    for label, stream in zip(LABELS, np.random.SeedSequence(settings["seed"]).spawn(2), strict=True):
        observed_scales, refs = observed(plan, grouped, formal, settings, label)
        forecast_seed, bootstrap_seed = stream.spawn(2)
        predictions = forecast(observed_scales, refs, settings, forecast_seed)
        output["verifiers"][label] = {
            "automatic_correct": sum(row[label + "_correct"] == "True" for row in rows),
            **summarize(observed_scales, plan, predictions, settings, np.random.default_rng(bootstrap_seed)),
            "prefixes_by_scale": {g: [r | {"variance_forecast": predictions[g][k]} for k, r in values.items()]
                                  for g, values in observed_scales.items()},
        }
    return output
