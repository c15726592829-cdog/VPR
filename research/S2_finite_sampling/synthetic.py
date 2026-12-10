"""Fixed-design Monte Carlo comparisons of three distinct KL error quantities."""

from collections import Counter

import numpy as np
from scipy.stats import binom, norm

from .finite_tilt import finite_difference, moments, sample_counts, solve, tilt


def compare(error, predicted_variance, margin, critical):
    output = moments(error)
    output.update(predicted_variance=None, normal_coverage=None,
                  over_budget=None, over_margin=None, normal_over_margin=None)
    if len(error):
        variance = np.broadcast_to(predicted_variance, np.shape(error))
        width = critical * np.sqrt(variance)
        positive = variance > 0
        normal_tail = np.zeros(len(error))
        normal_tail[positive] = norm.sf(margin / np.sqrt(variance[positive]))
        probability = float(np.mean(np.asarray(error) > 1e-12))
        output.update(
            predicted_variance=float(np.mean(variance)),
            normal_coverage=float(np.mean(np.abs(error) <= width + 1e-12)),
            over_budget=probability, over_budget_mcse=float(np.sqrt(probability * (1 - probability) / len(error))),
            over_margin=float(np.mean(np.asarray(error) > margin)),
            normal_over_margin=float(np.mean(normal_tail)),
        )
    return output


def run_case(config, distribution, delta, rng_a, rng_b, **sampling):
    cost = np.array(distribution["cost"], dtype=float)
    p = np.array(distribution["probability"], dtype=float)
    true_u, true_status, saturation = solve(cost, 100. * p, delta)
    n = config["repetitions"]
    counts_a = sample_counts(rng_a, p, n, **sampling)
    counts_b = sample_counts(rng_b, p, n, **sampling)
    m_a, m_b = counts_a.sum(axis=1), counts_b.sum(axis=1)
    u_a, status_a, _ = solve(cost, counts_a, delta)
    _, status_b, _ = solve(cost, counts_b, delta)
    interior = status_a == "interior"
    evaluable = interior & (m_b > 0)
    true_kind = true_status[0]
    report = {
        "distribution": distribution["name"], "delta": delta, **sampling, "repetitions": n,
        "population_status": str(true_kind), "population_saturation_kl": float(saturation[0]),
        "A_status": dict(Counter(status_a.tolist())), "B_status": dict(Counter(status_b.tolist())),
        "M_A": moments(m_a), "M_B": moments(m_b),
        "A_interior_with_nonempty_B": int(evaluable.sum()),
    }
    report["A_and_B_M_at_least_two_probability"] = (
        float(binom.sf(1, sampling["g"], sampling["success"]) ** 2)
        if "g" in sampling else float(sampling["m"] >= 2)
    )
    if true_kind != "interior":
        # Fixed finite u remains defined even when the requested root is unavailable.
        check = tilt(cost, p, 0.025)
        report["fixed_u_only"] = {
            "u": .025, "IF_variance": float(check.influence_variance[0]),
            "D_A": moments(tilt(cost, counts_a[m_a > 0], .025).kl),
        }
        return report

    u = float(true_u[0])
    population = tilt(cost, p, u)
    v = float(population.influence_variance[0])
    slope = float(u * population.tilted_variance[0])
    a = m_a > 0
    critical = norm.ppf((1. + config["confidence"]) / 2.)
    margin = config["excess_margin"]
    a_d = tilt(cost, counts_a[a], u).kl - delta
    draws = counts_a[a] @ population.influence[0] / m_a[a]
    b_d = tilt(cost, counts_b[evaluable], u_a[evaluable]).kl
    train_d = tilt(cost, counts_a[evaluable], u_a[evaluable]).kl
    global_d = tilt(cost, p, u_a[interior]).kl
    pair_variance = v * (1. / m_a[evaluable] + 1. / m_b[evaluable])
    report.update(
        population_u=u, IF_variance=v, population_slope=slope,
        IF_zero_mean=float(p @ population.influence[0]),
        IF_max_finite_difference_error=float(np.max(np.abs(finite_difference(cost, p, u) - population.influence[0]))),
        linearized_IF_MC_variance_per_draw=(
            float(np.mean(m_a[a] * draws ** 2)) if np.any(a) else None
        ),
        fixed_u_KL_A=compare(a_d, v / m_a[a], margin, critical),
        parameter_A=compare(u_a[interior] - u, v / (slope ** 2 * m_a[interior]), margin, critical),
        population_KL_at_A_tilt=compare(global_d - delta, v / m_a[interior], margin, critical),
        independent_B_KL_minus_target=compare(b_d - delta, pair_variance, margin, critical),
        empirical_B_minus_A_KL=compare(b_d - train_d, pair_variance, margin, critical),
        max_A_root_residual=float(np.max(np.abs(train_d - delta))) if len(train_d) else None,
    )
    return report


def run(config):
    specifications = []
    for distribution in config["distributions"]:
        specifications.extend((distribution, delta, {"m": m})
                              for delta in config["fixed_delta"] + distribution.get("fixed_extra_delta", [])
                              for m in config["fixed_m"])
        specifications.extend((distribution, delta, {"g": g, "success": p})
                              for delta in config["random_delta"] + distribution.get("random_extra_delta", [])
                              for g in config["g"] for p in config["p"])
    streams = np.random.SeedSequence(config["seed"]).spawn(len(specifications))
    cases = [
        run_case(config, distribution, delta, *(np.random.default_rng(seed) for seed in stream.spawn(2)), **sampling)
        for (distribution, delta, sampling), stream in zip(specifications, streams, strict=True)
    ]
    return {"status": "EXECUTED", "design": config, "cases": cases}
