"""Registered synthetic comparisons, exact binary grid and untouched E001 evaluation."""

from collections import Counter
from fractions import Fraction
from pathlib import Path
import json

import numpy as np
from scipy.stats import binom

from validation.RQ02_T001.review01_enumeration import enumerate_case

from .. import e001
from ..finite_tilt import sample_counts
from .methods import GUARANTEES, capped_root, choose, evaluate, normalize


STAGE = Path(__file__).resolve().parents[1]


def qstats(t):
    return {"mean": float(np.mean(t)), "q05_q50_q95": np.quantile(t, [.05, .5, .95]).tolist()}


def synthetic_case(distribution, bounds, profile, repetitions, alpha, delta, settings, stream):
    cost = np.array(distribution["cost"])
    probability = np.array(distribution["probability"])
    draw_seed, bootstrap_seed = stream.spawn(2)
    raw = sample_counts(np.random.default_rng(draw_seed), probability, repetitions, **{
        "success" if key == "p_success" else key: value for key, value in profile.items()
    })
    x, counts = normalize(cost, raw, bounds)
    _, law = normalize(cost, probability, bounds)
    a, b = bounds
    width = b - a
    m = raw.sum(axis=1)
    choices = choose(x, counts, delta, alpha, settings, np.random.default_rng(bootstrap_seed))
    oracle = capped_root(x, law, delta, settings["t_cap"], min_count=0)
    choices["oracle"] = np.full(repetitions, oracle[0])
    optimal_gain = float(evaluate(x, law, oracle, width)[1][0])
    output = {
        "distribution": distribution["name"], "bounds": list(bounds), **profile, "alpha": alpha, "delta": delta,
        "repetitions": repetitions, "mean_success_count": float(np.mean(m)),
        "zero_success": int(np.sum(m == 0)), "success_below_two": int(np.sum(m < 2)),
        "constant_with_two_success": int(np.sum((m >= 2) & ((raw > 0).sum(axis=1) == 1))),
        "oracle_t_cap_constrained": float(oracle[0]), "oracle_gain": optimal_gain, "methods": {},
    }
    x_min = (counts > 0).argmax(axis=1)
    minimum_mass = counts[np.arange(len(counts)), x_min] / np.maximum(1, m)
    sat_kl = -np.log(np.maximum(1e-300, minimum_mass))
    interior = (m >= 2) & ((raw > 0).sum(axis=1) > 1) & (delta > 0.) & (delta < sat_kl)
    output["A_interior"] = int(interior.sum())
    for name, t in choices.items():
        kl, gain, ess = evaluate(x, law, t, width)
        strictly_over = kl > delta + settings["tie_tol"]
        over_margin = kl > delta + settings["strict_margin"] + settings["tie_tol"]
        below_guard = float(np.mean((kl > delta) & ~strictly_over))
        regret = optimal_gain - gain
        output["methods"][name] = {
            "guarantee": GUARANTEES[name], "true_KL": qstats(kl), "t": qstats(t),
            "u": qstats(t / width) if width else qstats(t), "gain": qstats(gain),
            "over_budget_count": int(np.sum(strictly_over)), "over_budget_rate": float(np.mean(strictly_over)),
            "over_margin_count": int(np.sum(over_margin)), "over_margin_rate": float(np.mean(over_margin)),
            "numerical_near_tie_rate": below_guard,
            "conditional_interior_over_budget": float(np.mean(strictly_over[interior])) if np.any(interior) else None,
            "conditional_interior_mean_gain": float(np.mean(gain[interior])) if np.any(interior) else None,
            "gain_retention_ratio": float(np.mean(gain)) / optimal_gain if optimal_gain > 0. else None,
            "signed_oracle_loss": float(np.mean(regret)), "positive_oracle_loss": float(np.mean(np.maximum(0., regret))),
            "population_ess_fraction": qstats(ess), "update_reject_rate": float(np.mean(t == 0.)),
            "zero_gain_rate": float(np.mean(gain <= 1e-12)),
        }
    return output


def synthetic(config):
    settings = config["method"]
    plan = config["synthetic"]
    t001 = json.loads((STAGE / "design.json").read_text(encoding="utf-8"))
    output = {}
    for cohort, distributions, seed in (
        ("development", t001["synthetic"]["distributions"], plan["development_seed"]),
        ("evaluation", plan["evaluation_distributions"], plan["evaluation_seed"]),
    ):
        main_alpha, main_delta = (settings[name] for name in ("default_alpha", "default_delta"))
        specs = [(d, profile, main_alpha, main_delta) for d in distributions for profile in plan["profiles"]]
        if cohort == "evaluation":
            specs.extend((d, {"m": 32}, s["alpha"], s["delta"])
                         for d in distributions for s in plan["evaluation_sensitivity"])
        streams = np.random.SeedSequence(seed).spawn(len(specs))
        output[cohort] = [
            synthetic_case(d, d.get("bounds", plan["dev_bounds"]), profile, plan["repetitions"],
                           alpha, delta, settings, stream)
            for (d, profile, alpha, delta), stream in zip(specs, streams, strict=True)
        ]
    return output


def exact(config):
    target = enumerate_case()
    grid = []
    for m in config["m"]:
        for p in map(Fraction, config["p_low"]):
            for delta in config["delta"]:
                row = enumerate_case(m, p, delta)
                del row["A_states"], row["binomial_mass_by_K_B"]
                grid.append(row)
    return {"REVIEW01": target, "additional_grid": grid}


def lower_bound(config, cap):
    q0 = np.asarray(config["p0_mass"])
    x0 = np.asarray(config["p0_cost"])
    x1 = np.r_[config["rare_cost"], x0]
    q0_on_x1 = np.r_[0., q0]
    delta, alpha = config["delta"], config["alpha"]
    t0 = float(capped_root(x0, q0, delta, cap, min_count=0)[0])
    b0_oracle = float(evaluate(x0, q0, t0, 1.)[1][0])
    b0_cap = float(evaluate(x0, q0, cap, 1.)[1][0])
    cases = []
    for beta in config["rare_probability"]:
        q1 = np.r_[beta, (1. - beta) * q0]
        t1 = float(capped_root(x1, q1, delta, cap, min_count=0)[0])
        b0_safe = float(evaluate(x0, q0, t1, 1.)[1][0])
        gap = max(0., b0_oracle - b0_safe)
        mcases = []
        for m in config["m"]:
            miss = (1. - beta) ** m
            mass = max(0., 1. - alpha / miss)
            mcases.append({"m": m, "no_rare_probability": miss, "TV": 1. - miss,
                           "regret_positive_part_lower": gap * mass,
                           "regret_signed_lower": gap * mass - alpha * (b0_cap - b0_oracle)})
        gcases = []
        for g in config["g"]:
            for p in config["p_success"]:
                scores = [(max(0., binom.cdf(k, g, p) - alpha / (1. - beta) ** k), k) for k in range(g + 1)]
                mass, cutoff = max(scores)
                gcases.append({"G": g, "p": p, "no_rare_probability": (1. - p * beta) ** g,
                               "M_cutoff_for_lower_bound": cutoff, "regret_positive_part_lower": gap * mass})
        cases.append({"rare_probability": beta, "t_oracle_P0": t0, "t_safe_P1": t1,
                      "P1_KL_at_P0_oracle": float(evaluate(x1, q1, t0, 1.)[0][0]),
                      "P0_KL_at_P1_safe": float(evaluate(x1, q0_on_x1, t1, 1.)[0][0]),
                      "P0_gain_at_P0_oracle": b0_oracle, "P0_gain_at_P1_safe": b0_safe,
                      "P0_gain_gap": gap, "fixed_m": mcases, "random_m": gcases})
    return cases


def observed_costs(batch, label):
    return np.array([row["generated_tokens"] for row in batch if row[label + "_correct"] == "True"])


def evaluate_e001(config, inputs):
    plan, grouped, audit, formal = inputs
    settings = config["method"]
    method_names = [n for n in GUARANTEES if n != "oracle"]
    ep = config["e001"]
    if ep["bounds"] != [0, formal["generation"]["max_new_tokens"]]:
        raise ValueError("The known cost bounds disagree with the frozen rollout budget.")
    a, b = ep["bounds"]
    width = b - a
    delta, alpha = settings["default_delta"], settings["default_alpha"]
    states = {}
    seeds = iter(np.random.SeedSequence(ep["seed"]).spawn(2 * len(ep["scales"]) * len(plan) + 1))
    for label in e001.LABELS:
        layers = {}
        for g in ep["scales"]:
            layer = {}
            for k, prefix in sorted(plan.items()):
                ra, rb = (grouped[(*k, batch)][:g] for batch in e001.BATCHES)
                ca, ma = np.unique(observed_costs(ra, label), return_counts=True)
                cb, mb = np.unique(observed_costs(rb, label), return_counts=True)
                x, na = normalize(ca, ma, ep["bounds"])
                t_by_method = choose(x, na, delta, alpha, settings, np.random.default_rng(next(seeds)))
                m_a, m_b = int(ma.sum()), int(mb.sum())
                status = ("not_constructed" if not prefix["constructed"] else "incomplete"
                          if len(ra) != g or len(rb) != g else "B_insufficient" if m_b < 2 else
                          "A_zero_fallback" if not m_a else "A_one_success" if m_a == 1 else
                          "A_constant" if len(ca) == 1 else "dual_batch_estimable")
                row = {**dict(zip(("dataset", "question_id", "prefix_id"), k, strict=True)),
                       "constructed": prefix["constructed"], "missing_reason": prefix["missing_reason"],
                       "A_success": m_a, "B_success": m_b, "status": status, "methods": {}}
                layer[k] = row
                can_evaluate = bool(prefix["constructed"] and len(ra) == len(rb) == g and m_b >= 2)
                for method, t_arr in t_by_method.items():
                    t = float(t_arr[0])
                    result = {"t_from_A": t, "u_from_A": t / width, "rejected_update": t == 0.,
                              "B_KL": None, "B_gain": None, "B_relative_gain": None, "B_ESS": None,
                              "B_over_budget": None, "B_over_margin": None, "B_target_error": None}
                    row["methods"][method] = result
                    if can_evaluate:
                        xb, nb = normalize(cb, mb, ep["bounds"])
                        kl, gain, ess = evaluate(xb, nb, t, width)
                        mean_b = float(np.average(cb, weights=mb))
                        result.update(B_KL=float(kl[0]), B_gain=float(gain[0]),
                                      B_relative_gain=float(gain[0]) / mean_b if mean_b > 0 else None,
                                      B_ESS=float(ess[0] * m_b),
                                      B_over_budget=bool(kl[0] > delta + settings["tie_tol"]),
                                      B_over_margin=bool(kl[0] > delta + settings["strict_margin"] + settings["tie_tol"]),
                                      B_target_error=float(kl[0] - delta))
            layers[g] = layer
        states[label] = layers

    rng = np.random.default_rng(next(seeds))
    common_by_label = {
        label: set.intersection(*[{k for k, r in layer.items() if r["A_success"] >= 2
                                 and r["methods"]["empirical_root"]["B_KL"] is not None}
                                 for layer in layers.values()]) for label, layers in states.items()
    }
    common_both = set.intersection(*common_by_label.values())
    output = {}
    for label, layers in states.items():
        common = common_by_label[label]
        summaries = {}
        for g, layer in layers.items():
            summaries[g] = {
                "planned": len(plan), "coverage_status": dict(Counter(r["status"] for r in layer.values())),
                "dual_success_ge_two": sum(r["A_success"] >= 2 and r["B_success"] >= 2 for r in layer.values()),
                "common": len(common), "both_verifiers_common": len(common_both), "cohorts": {},
            }
            for cohort, keys in (("all_planned", sorted(layer)), ("four_G_common_support", sorted(common)),
                                 ("both_verifiers_four_G_common", sorted(common_both))):
                stats = {}
                for method in method_names:
                    rows = [{**layer[k], **layer[k]["methods"][method]} for k in keys]
                    available = [row for row in rows if row["B_KL"] is not None]
                    for row in available:
                        row["B_gain_change_vs_empirical_root"] = row["B_gain"] - row["methods"]["empirical_root"]["B_gain"]
                    stats[method] = {
                        "eligible_denom": len(keys), "B_evaluable": len(available),
                        "rejected_updates": sum(r["rejected_update"] for r in rows),
                        "B_over_budget_count": sum(r["B_over_budget"] for r in available),
                        "B_over_margin_count": sum(r["B_over_margin"] for r in available),
                        "B_gain_question_CI": e001.question_interval(available, "B_gain", ep["question_bootstrap_repetitions"], rng),
                        "B_gain_change_vs_empirical_root_CI": e001.question_interval(
                            available, "B_gain_change_vs_empirical_root", ep["question_bootstrap_repetitions"], rng
                        ),
                        **{field + "_question_mean": e001.grand_mean(available, field)
                           for field in ("B_KL", "B_gain", "B_relative_gain", "B_ESS", "B_gain_change_vs_empirical_root")},
                    }
                summaries[g]["cohorts"][cohort] = stats
        output[label] = {"scales": summaries, "common_keys": sorted(common),
                         "prefix_rows": {g: list(l.values()) for g, l in layers.items()}}
    return {"rollouts": len(audit), "planned_prefixes": len(plan), "verifiers": output}
