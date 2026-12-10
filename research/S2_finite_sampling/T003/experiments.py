"""Paired synthetic evaluation and E001 A-only parameter selection."""

from collections import Counter
from fractions import Fraction
from pathlib import Path
import json
from time import perf_counter

import numpy as np

from .. import e001
from ..finite_tilt import sample_counts
from ..T002.methods import capped_root, dkw_upper_bounds, evaluate, normalize, sharp_safe
from .policy import choose, sharp_numeric


ROOT = Path(__file__).resolve().parents[3]
T002_ARCHIVE = ROOT / "validation/RQ02_T002"
T001_DESIGN = ROOT / "research/S2_finite_sampling/design.json"
CERTIFICATE_RULES = ("dkw_grid", "dkw", "rank")
RULES = ("sharp_support", "t002_clipped", *CERTIFICATE_RULES)


def sharp_value(settings):
    d = Fraction(settings["delta"])
    t = sharp_safe(float(d), settings["t_cap"])
    _, lower = sharp_numeric(t, d)
    if lower < 0.:
        raise ArithmeticError("Rounded deterministic support baseline failed verification.")
    return t


def clipped_t002(cost, counts, bounds, settings, sharp):
    x, values = normalize(np.asarray(cost), counts, bounds)
    m = int(values.sum())
    if not m or len(x) < 2:
        return 0.
    ts = np.linspace(0., settings["t_cap"], settings["grid_intervals"] + 1)
    eps = np.sqrt(np.log(2. / float(settings["alpha"])) / (2. * m))
    _, limit = dkw_upper_bounds(x, values / m, ts, eps)
    below = ts[limit[0] + 1e-12 <= float(settings["delta"])]
    return max(sharp, float(below[-1])) if below.size else sharp


def synthetic_case(dist, profile, n, settings, rng, sharp):
    c = dist["cost"]
    p = dist["probability"]
    bounds = dist["bounds"]
    width = bounds[1] - bounds[0]
    arguments = {"m": profile["m"]} if "m" in profile else {"g": profile["g"], "success": profile["p"]}
    samples = sample_counts(rng, np.asarray(p), n, **arguments)
    delta = float(settings["delta"])
    x, law = normalize(np.asarray(c), np.asarray(p), bounds)
    oracle = capped_root(x, law, delta, settings["t_cap"], min_count=0)[0]
    oracle_gain = float(evaluate(x, law, oracle, width)[1][0])
    cached = {}
    methods = {name: [] for name in (*RULES, "oracle")}
    decisions = []
    end_counts = samples.sum(axis=1)
    start = perf_counter()
    for counts in samples:
        key = tuple(map(int, counts))
        if key not in cached:
            inherited = clipped_t002(c, counts, bounds, settings, sharp)
            cached[key] = inherited, choose(c, counts, bounds, settings, inherited, sharp)
        inherited, scores = cached[key]
        decisions.append(scores)
        methods["sharp_support"].append(sharp if scores["M"] > 0 and width else 0.)
        methods["t002_clipped"].append(inherited)
        methods["oracle"].append(oracle)
        for method in CERTIFICATE_RULES:
            methods[method].append(scores[method]["t"])
    elapsed = perf_counter() - start
    out = {"distribution": dist["name"], **profile, "n": n, "oracle_gain": oracle_gain,
           "oracle_t": float(oracle), "unique_samples": len(cached), "M_zero": int((end_counts == 0).sum()),
           "M_less_than_2": int((end_counts < 2).sum()), "selection_seconds": elapsed, "methods": {}}
    for name, values in methods.items():
        t = np.asarray(values)
        kl, gain, ess = evaluate(x, law, t, width)
        loss = oracle_gain - gain
        over = kl > delta + settings["risk_tolerance"]
        result = {
            "over_budget": int(over.sum()), "over_budget_rate": float(np.mean(over)),
            "over_0025": int(np.sum(kl > delta + .025 + settings["risk_tolerance"])),
            "mean_excess_KL": float(np.mean(np.maximum(0., kl - delta))),
            "maximum_KL": float(np.max(kl)), "gain": float(np.mean(gain)),
            "gain_retention": float(np.mean(gain)) / oracle_gain if oracle_gain > 0. else None,
            "loss_positive_part": float(np.mean(np.maximum(0., loss))), "loss_signed": float(np.mean(loss)),
            "t_mean": float(np.mean(t)), "t_q05_q50_q95": np.quantile(t, [.05, .5, .95]).tolist(),
            "rejection_rate": float(np.mean(t == 0.)), "population_ess_fraction": float(np.mean(ess)),
        }
        if name in CERTIFICATE_RULES:
            checks = [row[name] for row in decisions]
            residuals = [float(d["J_lower"]) for d in checks]
            result.update(max_gap=max(d["gap"] for d in checks),
                          min_J_lower=min(residuals), negative_witness_count=sum(z < 0. for z in residuals))
        out["methods"][name] = result
    for name in ("dkw", "rank"):
        widths = [row[name + "_t_bracket_upper"] - row[name]["t"] for row in decisions
                  if row[name + "_t_bracket_upper"] is not None]
        out[name + "_brackets"] = {"count": len(widths), "max_width": max(widths) if widths else None,
                                   "mean_width": float(np.mean(widths)) if widths else None,
                                   "domain_only": sum(row[name + "_upper_domain_only"] for row in decisions)}
    return out


def synthetic(config, sharp):
    s = config["synthetic"]
    cells = [(d, p) for d in s["distributions"] for p in s["profiles"]]
    seeds = np.random.SeedSequence(s["seed"]).spawn(len(cells))
    return [synthetic_case(d, p, s["repetitions"], config["method"], np.random.default_rng(seed), sharp)
            for (d, p), seed in zip(cells, seeds, strict=True)]


def success_costs(records, label):
    return np.unique([r["generated_tokens"] for r in records if r[label + "_correct"] == "True"], return_counts=True)


def experimental_e001(config, sharp):
    settings, ep = config["method"], config["e001"]
    plan, grouped, audit, formal = e001.frozen_inputs(json.loads(T001_DESIGN.read_text(encoding="utf-8")))
    if ep["bounds"] != [0, formal["generation"]["max_new_tokens"]]:
        raise ValueError("The known support disagrees with the fixed E001 generation budget.")
    history = json.loads((T002_ARCHIVE / "risk_control_summary.json").read_text(encoding="utf-8"))
    output, layers = {}, {}
    start = perf_counter()
    alpha, delta = float(settings["alpha"]), float(settings["delta"])
    width = ep["bounds"][1] - ep["bounds"][0]
    tol = settings["risk_tolerance"]
    for label in e001.LABELS:
        layer = {}
        for g in ep["scales"]:
            layer[g] = rows = {}
            archived = {e001.key(r): r for r in history["verifiers"][label]["prefix_rows"][str(g)]}
            for k in sorted(plan):
                ra, rb = (grouped[(*k, batch)][:g] for batch in e001.BATCHES)
                ca, ma = success_costs(ra, label)
                cb, mb = success_costs(rb, label)
                historical = archived[k]
                clipped = clipped_t002(ca, ma, ep["bounds"], settings, sharp)
                inherited = historical["methods"]["dkw_clipped_joint"]["t_from_A"]
                if abs(clipped - inherited) > 1e-10:
                    raise ValueError(f"Historical baseline drift at {label} G{g} {k}.")
                candidate = choose(ca, ma, ep["bounds"], settings, inherited, sharp)
                row = {field: historical[field] for field in ("dataset", "question_id", "prefix_id",
                                                               "constructed", "A_success", "B_success", "status")}
                row["certificates"] = candidate
                row["methods"] = results = {}
                rows[k] = row
                ts = {"sharp_support": historical["methods"]["sharp_support"]["t_from_A"],
                      "t002_clipped": clipped, "empirical_root": historical["methods"]["empirical_root"]["t_from_A"]}
                ts.update({name: candidate[name]["t"] for name in CERTIFICATE_RULES})
                for name, t in ts.items():
                    results[name] = {"t": t, "B_KL": None, "B_gain": None, "B_relative_gain": None, "B_ESS": None}
                if historical["methods"]["empirical_root"]["B_KL"] is None:
                    continue
                xb, law = normalize(cb, mb, ep["bounds"])
                kl, gain, ess = evaluate(xb, law, list(ts.values()), width)
                avg = float(np.average(cb, weights=mb))
                for i, name in enumerate(ts):
                    results[name].update(B_KL=float(kl[i]), B_gain=float(gain[i]),
                                         B_relative_gain=float(gain[i]) / avg if avg else None,
                                         B_ESS=float(ess[i] * mb.sum()))
                if abs(results["t002_clipped"]["B_gain"] - historical["methods"]["dkw_clipped_joint"]["B_gain"]) > 1e-8:
                    raise ValueError("Archived B baseline does not reconcile with raw audit costs.")
        layers[label] = layer
    common = {
        label: set.intersection(*[{k for k, r in rows.items() if r["A_success"] >= 2
                                  and r["methods"]["empirical_root"]["B_gain"] is not None}
                                  for rows in gs.values()])
        for label, gs in layers.items()
    }
    both = set.intersection(*common.values())
    for label, gs in layers.items():
        output[label] = {"common_keys": sorted(common[label]), "scales": {},
                         "rows": {g: list(rows.values()) for g, rows in gs.items()}}
        for g, rgs in gs.items():
            summary = {
                "planned": len(plan), "coverage": dict(Counter(r["status"] for r in rgs.values())),
                "common": len(common[label]), "all_verifiers_and_G_common": len(both), "cohorts": {},
            }
            output[label]["scales"][g] = summary
            for cohort, keys in (("all_planned", rgs.keys()), ("G_common", common[label]), ("dual_verifier_common", both)):
                vals = [rgs[k] for k in sorted(keys)]
                available = [r for r in vals if r["methods"]["empirical_root"]["B_gain"] is not None]
                stats = {}
                for method in (*RULES, "empirical_root"):
                    scores = [row | row["methods"][method] | {
                        "B_diff_vs_T002": row["methods"][method]["B_gain"] - row["methods"]["t002_clipped"]["B_gain"]
                    } for row in available]
                    stats[method] = {
                        "B_evaluable": len(scores), "B_over_budget": sum(r["B_KL"] > delta + tol for r in scores),
                        "B_over_margin": sum(r["B_KL"] > delta + .025 + tol for r in scores),
                        "larger_t_than_T002_B_eval": sum(r["t"] > r["methods"]["t002_clipped"]["t"] + tol for r in scores),
                        "larger_t_than_T002_all": sum(r["methods"][method]["t"] > r["methods"]["t002_clipped"]["t"] + tol
                                                      for r in vals),
                        "B_diff_vs_T002_question_CI": e001.question_interval(
                            scores, "B_diff_vs_T002", ep["bootstrap_repetitions"], np.random.default_rng(ep["seed"])),
                        **{f + "_question_mean": e001.grand_mean(scores, f)
                           for f in ("B_KL", "B_gain", "B_relative_gain", "B_ESS", "B_diff_vs_T002")},
                    }
                summary["cohorts"][cohort] = stats
    return {"run": ep["run_id"], "rollouts": len(audit), "planned_prefixes": len(plan), "alpha": alpha, "delta": delta,
            "elapsed_seconds": perf_counter() - start, "verifiers": output}
