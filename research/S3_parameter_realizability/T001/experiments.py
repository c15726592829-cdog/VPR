"""Run registered finite-law geometry and paired finite-sample diagnostics."""

from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy

from .geometry import moments, project, score_direction
from .models import Model, autograd, compare_diff, make_nested, success_statistics, tilt_weights


def serial_projection(pr, V):
    state = asdict(pr)
    state["direction"] = pr.direction.tolist()
    state["whitened"] = pr.whitened.tolist()
    state["singular_values"] = pr.singular_values.tolist()
    state["chi"] = pr.V_safe / V if pr.V_safe is not None and V > 0. else None
    return state


def exact_cases(config, projector):
    result = {}
    by_case = {spec["name"]: Model.from_dict(spec) for spec in config["cases"]}
    for name, model in by_case.items():
        m = model.moments()
        ad = autograd(model)
        fits = {kind: projector(model.q, m.score, m.f, m.g, kind=kind)
                for kind in ("free", "equal", "nondecreasing")}
        fits["damped_equal"] = projector(model.q, m.score, m.f, m.g, kind="equal",
                                         damping=config["finite_sample"]["damping"])
        derivatives = {}
        for kind, fit in fits.items():
            v = fit.direction
            diff = compare_diff(model, v, config["finite_diff_step"])
            analytic = {"p_prime": float(m.g @ v), "mu_prime": -float(m.b @ v) / m.p if m.p > 0. else None,
                        "KL_curvature": float(np.sum(model.q * (m.score @ v) ** 2))}
            derivatives[kind] = {"finite_difference": diff, "analytic": analytic}
        result[name] = {
            "q": model.q.tolist(), "R": model.r.tolist(), "C": model.cost.tolist(),
            "score": m.score.tolist(), "E_score": (model.q @ m.score).tolist(),
            "E_f": float(model.q @ m.f), "E_Rf": float(model.q @ (model.r * m.f)),
            "p": m.p, "mu": m.mu, "V": m.V, "F": m.F.tolist(),
            "F_eigenvalues": np.linalg.eigvalsh(m.F).tolist(), "b": m.b.tolist(), "g": m.g.tolist(),
            "ad_max_score_error": float(np.max(np.abs(ad["score"] - m.score))),
            "ad_max_F_error": float(np.max(np.abs(ad["F"] - m.F))),
            "ad_max_g_error": float(np.max(np.abs(ad["g"] - m.g))),
            "ad_max_b_error": float(np.max(np.abs(-m.p * ad["mu_grad"] - m.b))) if m.p > 0. else None,
            "AD_backend": ad["backend"], "AD_device": ad["device"], "directional_checks": derivatives,
            "directions": {kind: serial_projection(fit, m.V) for kind, fit in fits.items()},
        }

    old = by_case["v41_ordinary_MLE"]
    # The historical example uses C_2-C_1=log(3) and unit tilt.
    target = old.q * tilt_weights(old.q, old.r, old.cost, 1.)
    mle = score_direction(old.q, old.score(), target / old.q)
    result["v41_MLE_reproduction"] = {
        "target": target.tolist(), "target_p": float(target @ old.r), "initial_MLE": mle.tolist(),
        "p_derivative": float(old.moments().g @ mle),
        "finite_difference": compare_diff(old, mle, config["finite_diff_step"]),
    }
    finite = by_case["negative_finite_curvature"]
    vv = np.asarray(result["negative_finite_curvature"]["directions"]["equal"]["direction"])
    base = finite.moments()
    steps = []
    for h in config["finite_curvature_steps"]:
        q = finite.law(h * vv)
        p, mu = success_statistics(q, finite.r, finite.cost)
        steps.append({"h": h, "p_change": p - base.p, "mu_change": mu - base.mu,
                      "observed_second_order_p_coefficient": (p - base.p) / h ** 2})
    result["finite_step_counterexample"] = {"g_dot_v": float(base.g @ vv), "steps": steps,
        "p_second_derivative": float(np.sum(finite.q * (finite.r - base.p) * (finite.score() @ vv) ** 2))}
    return result, by_case


def matching_budget(law, base, delta):
    def divergence(scale):
        q = law(scale)
        return float(np.sum(xlogy(q, q / base)))
    upper = 1.
    while divergence(upper) < delta and upper < 2048.:
        upper *= 2.
    if divergence(upper) < delta:
        raise ArithmeticError("The registered toy KL budget could not be bracketed.")
    scale = brentq(lambda t: divergence(t) - delta, 0., upper, xtol=1e-12)
    return scale, divergence(scale), law(scale)


def equal_kl(model, direction, energy, deltas):
    m = model.moments()
    output = []
    for delta in deltas:
        ideal_t, full_ideal, iq = matching_budget(
            lambda u: model.q * tilt_weights(model.q, model.r, model.cost, u), model.q, delta)
        pi, mui = success_statistics(iq, model.r, model.cost)
        if energy > 1e-15:
            vp = direction / np.sqrt(energy)
            h, full_actual, actual = matching_budget(lambda u: model.law(u * vp), model.q, delta)
            pa, mua = success_statistics(actual, model.r, model.cost)
        else:
            h, full_actual, pa, mua = 0., 0., m.p, m.mu
        conditional = iq[model.r == 1.] / pi
        prior = model.q[model.r == 1.] / m.p
        observed_ideal, observed = m.mu - mui, m.mu - mua
        output.append({
            "budget_full": delta, "linear_ideal": np.sqrt(2. * delta * m.V) / m.p,
            "linear_param": np.sqrt(2. * delta * energy) / m.p,
            "linear_gain_ratio": np.sqrt(energy / m.V),
            "ideal_t": ideal_t, "parameter_metric_step": h, "realized_ideal_KL_full": full_ideal,
            "realized_ideal_KL_conditional": float(np.sum(xlogy(conditional, conditional / prior))),
            "realized_parameter_KL_full": full_actual,
            "realized_ideal_gain": observed_ideal, "realized_parameter_gain": observed,
            "realized_gain_ratio": observed / observed_ideal,
            "realized_parameter_success_change": pa - m.p,
        })
    return output


def nested(config, projector):
    spec = config["nested"]
    master = make_nested(spec, np.random.default_rng(spec["seed"]))
    output = []
    for d in spec["dimensions"]:
        model = master.subset(d)
        m = model.moments()
        fits = {kind: projector(model.q, m.score, m.f, m.g, kind=kind)
                for kind in ("free", "equal", "nondecreasing")}
        extra = projector(model.q, m.score, m.f, np.column_stack([m.g, 2 * m.g, -m.g]), kind="equal")
        item = {
            "dimension": d, "p": m.p, "successful_cost_variance": m.V / m.p,
            "F_eigenvalues": np.linalg.eigvalsh(m.F).tolist(),
            "methods": {k: serial_projection(v, m.V) for k, v in fits.items()},
            "redundant_constraint_direction_error": float(np.linalg.norm(extra.direction - fits["equal"].direction)),
            "same_full_KL": equal_kl(model, fits["equal"].direction, fits["equal"].fisher_energy, config["bkl"]),
        }
        output.append(item)
    return output, master


def multiple_prefix(config, projector):
    spec = config["multi_prefix"]
    models = [Model.from_dict(d) for d in spec["cases"]]
    individual = [p.moments() for p in models]
    weighted = np.asarray(spec["nu"])
    q = np.concatenate([w * model.q for w, model in zip(weighted, models, strict=True)])
    r = np.concatenate([model.r for model in models])
    c = np.concatenate([model.cost for model in models])
    score = np.vstack([model.score() for model in models])
    joint = moments(q, r, c, score)
    gradients = np.column_stack([m.g for m in individual])
    rates = [float(model.q @ values) for model, values in zip(
        models, np.split(joint.f, np.cumsum([len(m.q) for m in models])[:-1]), strict=True)]
    specifications = {"pooled_equal": (joint.g, "equal"), "pooled_one_sided": (joint.g, "nondecreasing"),
                      "per_prefix_equal": (gradients, "equal"), "per_prefix_one_sided": (gradients, "nondecreasing")}
    results = {}
    for name, (G, kind) in specifications.items():
        fit = projector(q, score, joint.f, G, kind=kind)
        results[name] = serial_projection(fit, joint.V) | {
            "per_prefix_correctness_derivatives": (gradients.T @ fit.direction).tolist(),
            "pooled_correctness_derivative": float(joint.g @ fit.direction),
            "pooled_cost_improvement_derivative": float(joint.b @ fit.direction / joint.p),
        }
    return {"p": joint.p, "pooled_mu": joint.mu,
            "prefix_mean_mu": float(weighted @ np.asarray([m.mu for m in individual])),
            "conditional_prefix_mean_of_pooled_ideal_f": rates, "p_per_prefix": [m.p for m in individual],
            "mu_per_prefix": [m.mu for m in individual], "methods": results}


def totals(records):
    result = {}
    for key in records[0]:
        if key == "counts" or isinstance(records[0][key], list):
            continue
        v = np.asarray([row[key] for row in records if row[key] is not None], dtype=float)
        if len(v):
            result[key] = {"n": len(v), "mean": float(np.mean(v)),
                           "p05_p50_p95": np.quantile(v, [.05, .5, .95]).tolist(),
                           "max_abs": float(np.max(np.abs(v)))}
    return result


def sample_comparison(model, size, repeats, config, projector, rng_a, rng_b):
    policy = config["finite_sample"]
    tol = config["tolerances"]["positive_effect_abs"]
    moments_p = model.moments()
    Z = moments_p.score
    counts_a = rng_a.multinomial(size, model.q, size=repeats)
    counts_b = rng_b.multinomial(size, model.q, size=repeats)
    paired_rows = []
    raw_fits = (("raw_free", False, "free", 0.), ("raw_equal", False, "equal", 0.),
                ("raw_one_sided", False, "nondecreasing", 0.), ("center_free", True, "free", 0.),
                ("center_equal", True, "equal", 0.), ("center_one_sided", True, "nondecreasing", 0.),
                ("damped_equal", True, "equal", policy["damping"]),
                ("damped_one_sided", True, "nondecreasing", policy["damping"]))

    for a, b in zip(counts_a, counts_b, strict=True):
        qa, qb = a / size, b / size
        A, Ac, B, Bc = (moments(q, model.r, model.cost, Z, center=center)
                         for q, center in ((qa, False), (qa, True), (qb, False), (qb, True)))
        weight = tilt_weights(qa, model.r, model.cost, policy["tilt_u"]) if A.V > tol else np.ones_like(qa)
        directions = {"score_b": A.b,
                      "finite_MLE_raw": score_direction(qa, Z, weight) / policy["tilt_u"] if A.V > tol else np.zeros(Z.shape[1]),
                      "finite_MLE_advantage": score_direction(qa, Z, weight, center_weight=True) / policy["tilt_u"]}
        fit_metadata = {}
        for name, centered, kind, damping in raw_fits:
            mm = Ac if centered else A
            fit = projector(qa, mm.score, mm.f, mm.g, kind=kind, damping=damping)
            directions[name] = fit.direction
            fit_metadata[name] = (fit.rank, fit.kkt["whitened_stationarity"])
        per_method = {}
        for name, v in directions.items():
            speed = Z @ v
            energy_A = float(qa @ speed ** 2)
            energy_B = float(qb @ speed ** 2)
            energy_pop = float(model.q @ speed ** 2)
            pA, pB, pT = float(A.g @ v), float(B.g @ v), float(moments_p.g @ v)
            improve = float(moments_p.b @ v) / moments_p.p if moments_p.p else None
            scale = np.sqrt(2 * policy["quadratic_budget"] / energy_A) if energy_A > tol ** 2 else None
            per_method[name] = {
                "parameter_norm": float(np.linalg.norm(v)), "speed_norm_pop": np.sqrt(energy_pop),
                "A_p_prime": pA, "B_raw_p_prime": pB, "B_center_p_prime": float(Bc.g @ v), "population_p_prime": pT,
                "population_p_decrease": float(pT < -tol), "B_raw_p_decrease": float(pB < -tol),
                "population_cost_improvement": improve,
                "B_cost_improvement": float(B.b @ v) / B.p if B.p else None,
                "B_path_residual": float(qb @ (speed - B.f) ** 2) if B.p else None,
                "population_path_residual": float(model.q @ (speed - moments_p.f) ** 2),
                "half_F_A": .5 * energy_A, "half_F_B": .5 * energy_B, "half_F_population": .5 * energy_pop,
                "A_budget_scaled_population_KL_quadratic": .5 * scale ** 2 * energy_pop if scale is not None else None,
                "A_budget_scaled_population_cost_improvement": scale * improve if scale is not None and improve is not None else None,
                "A_budget_scale_undefined": float(scale is None),
                "rank_A": fit_metadata[name][0] if name in fit_metadata else None,
                "KKT_A": fit_metadata[name][1] if name in fit_metadata else None,
            }
        paired_rows.append({
            "counts_A": a.tolist(), "counts_B": b.tolist(),
            "success_A": int(a @ model.r), "success_B": int(b @ model.r),
            "A_cost_flat": float(A.V <= tol), "A_score_mean_norm": float(np.linalg.norm(qa @ Z)),
            "raw_A_F_error": float(np.linalg.norm(A.F - moments_p.F)), "center_A_F_error": float(np.linalg.norm(Ac.F - moments_p.F)),
            "raw_A_g_error": float(np.linalg.norm(A.g - moments_p.g)), "center_A_g_error": float(np.linalg.norm(Ac.g - moments_p.g)),
            "A_b_error": float(np.linalg.norm(A.b - moments_p.b)), "methods": per_method,
        })
    aggregates = {}
    for name in paired_rows[0]["methods"]:
        values = [row["methods"][name] for row in paired_rows]
        aggregates[name] = totals(values)
        paired = [r["population_p_prime"] - r["B_raw_p_prime"] for r in values]
        aggregates[name]["population_minus_B_p_prime_rmse"] = float(np.sqrt(np.mean(np.asarray(paired) ** 2)))
    errors = totals([{k: v for k, v in row.items() if k != "methods"} for row in paired_rows])
    return {"G_each": size, "repeats": repeats, "p_population": moments_p.p, "errors": errors,
            "A_zero_success": sum(x["success_A"] == 0 for x in paired_rows),
            "B_zero_success": sum(x["success_B"] == 0 for x in paired_rows),
            "A_flat_or_missing_cost": sum(x["A_cost_flat"] for x in paired_rows),
            "methods": aggregates, "paired_rows": paired_rows}


def run(config):
    thresholds = config["tolerances"]
    projector = partial(project, rcond=thresholds["score_rcond"], tol=thresholds["constraint_tolerance"])
    exact, models = exact_cases(config, projector)
    cases, nested_master = nested(config, projector)
    models["nested_5"] = nested_master.subset(5)
    plan = config["finite_sample"]
    specs = [(name, size) for name in plan["cases"] for size in plan["G"]]
    streams = np.random.SeedSequence(plan["seed"]).spawn(len(specs))
    summaries = []
    for (name, size), seed in zip(specs, streams, strict=True):
        rng_a, rng_b = (np.random.default_rng(s) for s in seed.spawn(2))
        summaries.append({"case": name} | sample_comparison(models[name], size, plan["repeats"], config, projector, rng_a, rng_b))
    return {"exact": exact, "nested": cases, "multi_prefix": multiple_prefix(config, projector)}, summaries
