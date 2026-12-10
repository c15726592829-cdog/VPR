"""Independent CPU audit of the registered finite-path RQ03-T001 results.

The audit reads design parameters and archived rows. It uses its own moment,
restricted least-squares, optimization, differentiation and aggregation code.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize, root_scalar
from scipy.special import logsumexp
import scipy
import torch


DESIGN = Path("research/S3_parameter_realizability/T001/design.json")
ARCHIVE = Path("validation/RQ03_T001")
METHODS = {
    "raw_free": (False, "free", False),
    "raw_equal": (False, "equal", False),
    "raw_one_sided": (False, "one", False),
    "center_free": (True, "free", False),
    "center_equal": (True, "equal", False),
    "center_one_sided": (True, "one", False),
    "damped_equal": (True, "equal", True),
    "damped_one_sided": (True, "one", True),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Comparisons:
    def __init__(self):
        self.stats = defaultdict(lambda: {"numeric_leaves": 0, "mismatches": 0, "max_abs_error": 0.0})
        self.examples = []

    def check(self, family, location, actual, archived, *, abs_tol=2e-8, rel_tol=2e-8):
        stat = self.stats[family]
        if actual is None or archived is None:
            match = actual is None and archived is None
        else:
            first, second = np.asarray(actual), np.asarray(archived)
            assert first.shape == second.shape, (family, location, first.shape, second.shape)
            match = bool(np.allclose(first, second, atol=abs_tol, rtol=rel_tol))
            stat["numeric_leaves"] += first.size
            stat["max_abs_error"] = max(stat["max_abs_error"], float(np.max(np.abs(first - second), initial=0.0)))
        if not match:
            stat["mismatches"] += 1
            if len(self.examples) < 50:
                self.examples.append({"family": family, "location": location,
                                      "recomputed": np.asarray(actual).tolist(),
                                      "archived": np.asarray(archived).tolist()})


def parse_model(spec):
    return tuple(np.asarray(spec[key], dtype=float) for key in ("q", "R", "C", "features"))


def scores(q, features):
    return features - np.average(features, axis=0, weights=q)


def moments(weights, reward, costs, score):
    success = weights * reward
    p = float(success.sum())
    mu = float(success @ costs / p) if p else None
    f = reward * (mu - costs) if p else np.zeros_like(costs)
    return {"p": p, "mu": mu, "f": f, "V": float(weights @ f**2),
            "F": np.einsum("i,ij,ik->jk", weights, score, score),
            "b": (weights * f) @ score, "g": success @ score}


def solve(weights, score, target, gradients, kind, rcond, tol, penalty=0.0):
    """Solve a restricted least-squares problem on each candidate active face."""
    dimension = score.shape[1]
    weighted = np.sqrt(weights)[:, None] * score
    response = np.sqrt(weights) * target
    if penalty:
        design = np.vstack((weighted, np.sqrt(penalty) * np.eye(dimension)))
        response = np.r_[response, np.zeros(dimension)]
    else:
        design = weighted
    _, singular, basis = np.linalg.svd(design, full_matrices=False)
    retained = singular > rcond * singular[0]
    root_inverse = basis[retained].T / singular[retained]
    rank = root_inverse.shape[1]
    # The reduced design has orthonormal columns. Compute its normal equations
    # explicitly and solve the equality-constrained problem in a null basis.
    free = (design @ root_inverse).T @ response
    G = np.atleast_2d(gradients)
    rows = G @ root_inverse
    lengths = np.linalg.norm(rows, axis=1)
    rows = rows[lengths > tol] / lengths[lengths > tol, None]
    if kind == "free":
        rows = rows[:0]
    if kind == "one":
        subsets = (subset for count in range(min(rows.shape) + 1)
                   for subset in combinations(range(len(rows)), count))
    else:
        subsets = (tuple(range(len(rows))),)
    best = None
    for subset in subsets:
        active = rows[list(subset)]
        if len(active):
            kernel = null_space(active, rcond=rcond)
            point = kernel @ (kernel.T @ free)
            multiplier = np.linalg.lstsq(active.T, free - point, rcond=rcond)[0]
        else:
            point = free
            multiplier = np.zeros(0)
        slacks = rows @ point
        if kind == "one" and (np.min(slacks, initial=0) < -tol or
                              np.max(multiplier, initial=0) > tol):
            continue
        gap = float(np.linalg.norm(free - point)**2)
        if best is None or gap < best[0]:
            best = gap, point, active, multiplier, slacks
    if best is None:
        raise ArithmeticError("No feasible stationary face")
    gap, point, active, multiplier, slacks = best
    direction = root_inverse @ point
    energy = float(point @ point)
    return {
        "direction": direction,
        "rank": rank,
        "metric_energy": energy,
        "energy": float(np.linalg.norm(weighted @ direction)**2),
        "loss_repr": float(np.linalg.norm(response - design @ (root_inverse @ free))**2),
        "loss_constraint": gap,
        "residual": float(weights @ (score @ direction - target)**2),
        "kkt": {
            "stationarity": float(np.linalg.norm(point - free + active.T @ multiplier)),
            "primal": float(max(0.0, -slacks.min(initial=0.0)) if kind == "one"
                            else np.max(np.abs(slacks), initial=0.0)),
            "complementarity": float(np.max(np.abs(multiplier * (active @ point)), initial=0.0)),
            "dual_sign": float(np.max(multiplier, initial=0.0)) if kind == "one" else 0.0,
        },
    }


def softmax_law(q, features, step):
    log_mass = np.log(q) + features @ step
    return np.exp(log_mass - logsumexp(log_mass))


def success_cost(q, r, c):
    p = float(q @ r)
    return p, float(q @ (r * c) / p) if p else None


def differentiate(q, r, c, features):
    q_t, r_t, c_t, features_t = [torch.tensor(x, dtype=torch.float64, device="cpu")
                                for x in (q, r, c, features)]
    jac = torch.func.jacrev
    initial = torch.zeros(features.shape[1], dtype=torch.float64, device="cpu")

    def logp(theta):
        return torch.log_softmax(q_t.log() + features_t @ theta, dim=0)

    def success(theta):
        return r_t @ logp(theta).exp()

    def succeed_cost(theta):
        probability = logp(theta).exp() * r_t
        return probability @ c_t / probability.sum()

    def full_divergence(theta):
        current = logp(theta)
        return current.exp() @ (current - q_t.log())

    return {"score": jac(logp)(initial).numpy(),
            "g": jac(success)(initial).numpy(),
            "F": jac(jac(full_divergence))(initial).numpy(),
            "mu_grad": jac(succeed_cost)(initial).numpy() if q @ r else None}


def tilt(q, r, c, u):
    accepted = r.astype(bool)
    target = np.ones_like(q)
    scaled = np.exp(-u * (c[accepted] - np.min(c[accepted])))
    target[accepted] = scaled / np.average(scaled, weights=q[accepted])
    return target


def kl(q, reference):
    # Subtract the probability difference, whose exact sum is zero, to
    # remove first-order cancellation when the comparison is very local.
    return float(np.sum(q * np.log(q / reference) - (q - reference)))


def compare_fits(chk, label, fit, ref, V, v_guard=None):
    for metric, key in (("rank", "rank"), ("energy", "fisher_energy"),
                        ("metric_energy", "regularized_energy"), ("residual", "residual")):
        chk.check("exact_projection", f"{label}/{metric}", fit[metric], ref[key])
    if v_guard is not None:
        # In a Fisher nullspace the coordinate representative can change.
        chk.check("exact_projection", f"{label}/path_speed",
                  v_guard @ fit["direction"], v_guard @ np.array(ref["direction"]))
    if ref["V_safe"] is not None:
        chk.check("exact_projection", f"{label}/safe", fit["metric_energy"], ref["V_safe"])
        for key, archive_key in (("loss_repr", "L_repr"), ("loss_constraint", "L_constraint")):
            chk.check("exact_projection", f"{label}/{key}", fit[key], ref[archive_key])
        return abs(V - fit["loss_repr"] - fit["loss_constraint"] - fit["metric_energy"])
    return None



def review_exact(config, archive, chk):
    tol = config["tolerances"]
    cutoff, constraint = tol["score_rcond"], tol["constraint_tolerance"]
    step = config["finite_diff_step"]
    fits = {}
    maximum = Counter()
    for spec in config["cases"]:
        name = spec["name"]
        q, r, c, features = parse_model(spec)
        z = scores(q, features)
        m = moments(q, r, c, z)
        archived = archive["exact"][name]
        for key in ("p", "mu", "V", "F", "b", "g"):
            chk.check("exact_moments", f"{name}/{key}", m[key], archived[key])
        chk.check("exact_moments", f"{name}/score", z, archived["score"])
        ad = differentiate(q, r, c, features)
        for key, ref in (("score", z), ("g", m["g"]), ("F", m["F"])):
            discrepancy = float(np.max(np.abs(ad[key] - ref)))
            maximum[f"AD_{key}"] = max(maximum[f"AD_{key}"], discrepancy)
        if m["p"]:
            maximum["AD_b"] = max(maximum["AD_b"], float(np.max(np.abs(-m["p"] * ad["mu_grad"] - m["b"]))))
        maximum["score_mean"] = max(maximum["score_mean"], float(np.max(np.abs(q @ z))))
        maximum["E_f_and_Rf"] = max(maximum["E_f_and_Rf"], abs(q @ m["f"]), abs((q * r) @ m["f"]))
        success_variance = (q * r) @ (c - m["mu"])**2 if m["p"] else 0.0
        maximum["V_identity"] = max(maximum["V_identity"], abs(m["V"] - success_variance))
        fits[name] = {}
        for label, kind, penalty in (
            ("free", "free", 0.0), ("equal", "equal", 0.0), ("nondecreasing", "one", 0.0),
            ("damped_equal", "equal", config["finite_sample"]["damping"]),
        ):
            fit = solve(q, z, m["f"], m["g"], kind, cutoff, constraint, penalty)
            fits[name][label] = fit
            location = f"{name}/{label}"
            balance = compare_fits(chk, location, fit, archived["directions"][label], m["V"], z)
            if balance is not None:
                maximum["energy_balance"] = max(maximum["energy_balance"], balance)
            for key, value in fit["kkt"].items():
                maximum[f"KKT_{key}"] = max(maximum[f"KKT_{key}"], value)
            v = fit["direction"]
            plus, minus = [softmax_law(q, features, sign * step * v) for sign in [1.0, -1.0]]
            p_plus, mu_plus = success_cost(plus, r, c)
            p_minus, mu_minus = success_cost(minus, r, c)
            curvature = (kl(plus, q) + kl(minus, q)) / step**2
            dp = float(m["g"] @ v)
            delta_p = (p_plus - p_minus) / (2 * step)
            maximum["Fisher_KL_curvature"] = max(maximum["Fisher_KL_curvature"], abs(curvature - fit["energy"]))
            maximum["directional_correctness"] = max(maximum["directional_correctness"], abs(delta_p - dp))
            if m["p"]:
                delta_mu = (mu_plus - mu_minus) / (2 * step)
                maximum["directional_cost"] = max(maximum["directional_cost"],
                                                  abs(delta_mu + m["b"] @ v / m["p"]))
            original = archived["directional_checks"][label]["analytic"]
            chk.check("exact_projection", f"{location}/dp", dp, original["p_prime"])
            chk.check("exact_projection", f"{location}/dmu",
                      float(-m["b"] @ v / m["p"]) if m["p"] else None, original["mu_prime"])
        assert fits[name]["nondecreasing"]["energy"] + tol["energy_identity_abs"] >= fits[name]["equal"]["energy"]

    by_name = {spec["name"]: spec for spec in config["cases"]}
    q, r, c, features = parse_model(by_name["v41_ordinary_MLE"])
    z = scores(q, features)
    target = q * tilt(q, r, c, 1.0)
    v = target @ z
    mle = float((q * r) @ z @ v)
    chk.check("counterexample", "v41/MLE", mle, archive["exact"]["v41_MLE_reproduction"]["p_derivative"])
    q, r, _, features = parse_model(by_name["rq03_conflict"])
    g = (q * r) @ scores(q, features)
    conflict = {name: {"dp": float(g @ fit["direction"]), "v": fit["direction"].tolist()}
                for name, fit in fits["rq03_conflict"].items() if name != "damped_equal"}
    q, r, c, features = parse_model(by_name["negative_finite_curvature"])
    z = scores(q, features)
    v = fits["negative_finite_curvature"]["equal"]["direction"]
    p, mu = success_cost(q, r, c)
    after, new_mu = success_cost(softmax_law(q, features, 0.1 * v), r, c)
    finite = {"p_prime": float((q * r) @ z @ v), "p_second": float((q * (r - p)) @ (z @ v)**2),
              "p_change_at_0_1": after - p, "cost_change_at_0_1": new_mu - mu}
    chk.check("counterexample", "finite/p_second", finite["p_second"],
              archive["exact"]["finite_step_counterexample"]["p_second_derivative"])
    assert abs(mle + 0.016) < 1e-12 and abs(conflict["free"]["dp"] + 0.15) < 1e-12
    assert conflict["equal"]["v"] == [0.0] and conflict["nondecreasing"]["v"] == [0.0]
    assert abs(finite["p_prime"]) < 1e-12 and after < p
    thresholds = {
        "AD_score": tol["AD_abs"], "AD_g": tol["AD_abs"], "AD_F": tol["AD_abs"], "AD_b": tol["AD_abs"],
        "KKT_stationarity": tol["KKT_abs"], "KKT_primal": tol["KKT_abs"],
        "KKT_complementarity": tol["KKT_abs"], "KKT_dual_sign": tol["KKT_abs"],
        "energy_balance": tol["energy_identity_abs"], "Fisher_KL_curvature": tol["KL_curvature_abs"],
        "directional_correctness": tol["derivative_abs"], "directional_cost": tol["derivative_abs"],
    }
    return {"models": len(fits), "max_residual": dict(maximum), "thresholds": thresholds,
            "outside_frozen_thresholds": {key: maximum[key] for key in thresholds if maximum[key] > thresholds[key]},
            "MLE_p_derivative": mle, "conflict": conflict, "finite_step": finite,
            "Fisher_rank_repeated": fits["repeated_score"]["equal"]["rank"],
            "Fisher_rank_near_singular": fits["near_singular"]["equal"]["rank"],
            "near_singular_exact_energy": fits["near_singular"]["equal"]["energy"],
            "near_singular_damped_actual_energy": fits["near_singular"]["damped_equal"]["energy"],
            "near_singular_damped_metric_energy": fits["near_singular"]["damped_equal"]["metric_energy"]}


def nested_master(spec):
    q = np.array(spec["q"])
    gaussian = np.random.default_rng(spec["seed"]).standard_normal((len(q), len(q)-1))
    basis = np.linalg.qr(np.c_[np.sqrt(q), gaussian], mode="reduced")[0]
    return q, np.array(spec["R"]), np.array(spec["C"]), basis[:, 1:] / np.sqrt(q)[:, None]


def match_kl(make_law, base, delta):
    residual = lambda alpha: kl(make_law(alpha), base) - delta
    upper = 1.0
    while residual(upper) < 0.0:
        upper *= 2
        if upper > 2048:
            raise ValueError("KL root is not bracketed")
    alpha = root_scalar(residual, bracket=(0.0, upper), method="brentq", xtol=1e-13).root
    return make_law(alpha)


def review_nested(config, archive, chk):
    q, r, c, full_features = nested_master(config["nested"])
    tol = config["tolerances"]
    levels = []
    for d, ref in zip(config["nested"]["dimensions"], archive["nested"], strict=True):
        assert d == ref["dimension"]
        features = full_features[:, :d]
        z = scores(q, features)
        m = moments(q, r, c, z)
        result = {}
        for name, kind in (("free", "free"), ("equal", "equal"), ("nondecreasing", "one")):
            fit = solve(q, z, m["f"], m["g"], kind, tol["score_rcond"], tol["constraint_tolerance"])
            energy = fit["metric_energy"]
            balance = compare_fits(chk, f"nested{d}/{name}", fit, ref["methods"][name], m["V"], z)
            assert balance < tol["energy_identity_abs"]
            result[name] = energy / m["V"]
            chk.check("nested", f"{d}/{name}/chi", result[name], ref["methods"][name]["chi"])
            if kind == "equal":
                main = fit
        matched = []
        for delta, earlier in zip(config["bkl"], ref["same_full_KL"], strict=True):
            q_star = match_kl(lambda t: q * tilt(q, r, c, t), q, delta)
            _, ideal_mu = success_cost(q_star, r, c)
            ideal_gain = m["mu"] - ideal_mu
            if main["metric_energy"] > 1e-15:
                normalized = main["direction"] / np.sqrt(main["metric_energy"])
                q_theta = match_kl(lambda t: softmax_law(q, features, t * normalized), q, delta)
            else:
                q_theta = q
            p_theta, mu_theta = success_cost(q_theta, r, c)
            ratio = (m["mu"] - mu_theta) / ideal_gain
            linear_ratio = np.sqrt(result["equal"])
            record = {"full_KL_budget": delta, "nonlinear_ratio": ratio, "linear_ratio": float(linear_ratio),
                      "KL_ideal": kl(q_star, q), "KL_param": kl(q_theta, q), "p_change": p_theta - m["p"]}
            for key, archive_key in (("nonlinear_ratio", "realized_gain_ratio"), ("linear_ratio", "linear_gain_ratio"),
                                     ("KL_ideal", "realized_ideal_KL_full"), ("KL_param", "realized_parameter_KL_full"),
                                     ("p_change", "realized_parameter_success_change")):
                chk.check("equal_budget", f"{d}/{delta}/{key}", record[key], earlier[archive_key])
            matched.append(record)
        levels.append({"dimension": d, "chi": result, "matched_KL": matched})
    for name in levels[0]["chi"]:
        assert np.min(np.diff([x["chi"][name] for x in levels])) >= -tol["energy_identity_abs"]
    return levels


def review_shared(config, archive, chk):
    spec = config["multi_prefix"]
    models = [parse_model(case) for case in spec["cases"]]
    nu = np.asarray(spec["nu"])
    probs = np.concatenate([w * model[0] for w, model in zip(nu, models, strict=True)])
    r, c = [np.concatenate([model[index] for model in models]) for index in (1, 2)]
    z = np.vstack([scores(model[0], model[3]) for model in models])
    per_g = np.vstack([(model[0] * model[1]) @ scores(model[0], model[3]) for model in models])
    m = moments(probs, r, c, z)
    avg = float(nu @ np.array([success_cost(*model[:3])[1] for model in models]))
    chk.check("shared", "pooled_cost", m["mu"], archive["multi_prefix"]["pooled_mu"])
    chk.check("shared", "prefix_mean_cost", avg, archive["multi_prefix"]["prefix_mean_mu"])
    estimates = {}
    tol = config["tolerances"]
    for name, rows, kind in (("pooled_equal", m["g"], "equal"), ("pooled_one_sided", m["g"], "one"),
                             ("per_prefix_equal", per_g, "equal"), ("per_prefix_one_sided", per_g, "one")):
        fit = solve(probs, z, m["f"], rows, kind, tol["score_rcond"], tol["constraint_tolerance"])
        old = archive["multi_prefix"]["methods"][name]
        balance = compare_fits(chk, name, fit, old, m["V"], z)
        assert balance < tol["energy_identity_abs"]
        v = fit["direction"]
        individual = per_g @ v
        chk.check("shared", name, individual, old["per_prefix_correctness_derivatives"])
        estimates[name] = {"energy": fit["energy"], "p_derivative_by_prefix": individual.tolist(),
                           "pooled_p_derivative": float(m["g"] @ v), "KKT": fit["kkt"]}
    # A second solver works directly with the Fisher quadratic and inequality Jacobian.
    qp = minimize(lambda v: float(0.5*v @ m["F"] @ v - v @ m["b"]), np.zeros(z.shape[1]),
                  jac=lambda v: m["F"] @ v - m["b"], method="SLSQP",
                  constraints={"type": "ineq", "fun": lambda v: per_g @ v, "jac": lambda v: per_g},
                  options={"ftol": 1e-13})
    assert qp.success, qp.message
    optimum_discrepancy = abs(float(qp.fun) + 0.5 * estimates["per_prefix_one_sided"]["energy"])
    assert optimum_discrepancy < tol["KKT_abs"]
    return {"p_pooled": m["p"], "mu_pooled": m["mu"], "mean_prefix_mu": avg,
            "methods": estimates, "slsqp_objective_discrepancy": optimum_discrepancy}



def sample_directions(qa, r, c, z, m, plan, tol):
    active_cost = m["V"] > tol["positive_effect_abs"]
    weights = tilt(qa, r, c, plan["tilt_u"]) if active_cost else np.ones_like(qa)
    directions = {
        "score_b": (m["b"], None),
        "finite_MLE_raw": ((qa * weights) @ z / plan["tilt_u"] if active_cost else np.zeros(z.shape[1]), None),
        "finite_MLE_advantage": ((qa * (weights - 1)) @ z / plan["tilt_u"], None),
    }
    centered = z - qa @ z
    centered_g = (qa * r) @ centered
    for name, (center, kind, damped) in METHODS.items():
        fit = solve(qa, centered if center else z, m["f"], centered_g if center else m["g"], kind,
                    tol["score_rcond"], tol["constraint_tolerance"], plan["damping"] if damped else 0.0)
        directions[name] = fit["direction"], fit
    return directions


def distribution(values):
    x = np.asarray(values)
    if not len(x):
        return {"n": 0, "mean": None, "p05_p50_p95": None, "max_abs": None}
    return {"n": len(x), "mean": float(x.mean()), "p05_p50_p95": np.quantile(x, [0.05, 0.5, 0.95]).tolist(),
            "max_abs": float(np.max(np.abs(x)))}


def review_sampling(config, archived, chk):
    plan = config["finite_sample"]
    tol = config["tolerances"]
    effect_tol = tol["positive_effect_abs"]
    by_name = {spec["name"]: parse_model(spec) for spec in config["cases"]}
    nq, nr, nc, nf = nested_master(config["nested"])
    by_name["nested_5"] = nq, nr, nc, nf[:, :5]
    cells = [(name, size) for name in plan["cases"] for size in plan["G"]]
    all_seeds = np.random.SeedSequence(plan["seed"]).spawn(len(cells))
    spawn_keys = set()
    summaries = []
    n_directions = 0
    for (name, size), seed, ref in zip(cells, all_seeds, archived["cases"], strict=True):
        assert (name, size, plan["repeats"]) == (ref["case"], ref["G_each"], ref["repeats"])
        q, r, c, features = by_name[name]
        z = scores(q, features)
        truth = moments(q, r, c, z)
        left, right = seed.spawn(2)
        spawn_keys.update((left.spawn_key, right.spawn_key))
        rng_a, rng_b = np.random.default_rng(left), np.random.default_rng(right)
        draws_a, draws_b = [rng.multinomial(size, q, size=plan["repeats"]) for rng in (rng_a, rng_b)]
        methods = defaultdict(lambda: defaultdict(list))
        errors = defaultdict(list)
        counters = Counter()
        for row_id, (ca, cb, old_row) in enumerate(zip(draws_a, draws_b, ref["paired_rows"], strict=True)):
            np.testing.assert_array_equal(ca, old_row["counts_A"])
            np.testing.assert_array_equal(cb, old_row["counts_B"])
            qa, qb = ca / size, cb / size
            A, B = moments(qa, r, c, z), moments(qb, r, c, z)
            centered_A = moments(qa, r, c, z - qa @ z)
            gB_center = (qb * r) @ (z - qb @ z)
            counters["zero_A"] += int(not A["p"])
            counters["zero_B"] += int(not B["p"])
            counters["flat_or_missing_A"] += int(A["V"] <= effect_tol)
            row_values = {
                "success_A": int(ca @ r), "success_B": int(cb @ r), "A_cost_flat": float(A["V"] <= effect_tol),
                "A_score_mean_norm": float(np.linalg.norm(qa @ z)),
                "raw_A_F_error": float(np.linalg.norm(A["F"] - truth["F"])),
                "center_A_F_error": float(np.linalg.norm(centered_A["F"] - truth["F"])),
                "raw_A_g_error": float(np.linalg.norm(A["g"] - truth["g"])),
                "center_A_g_error": float(np.linalg.norm(centered_A["g"] - truth["g"])),
                "A_b_error": float(np.linalg.norm(A["b"] - truth["b"])),
            }
            for metric, value in row_values.items():
                errors[metric].append(value)
                chk.check("sample_inputs", f"{name}/{size}/{row_id}/{metric}", value, old_row[metric])
            directions = sample_directions(qa, r, c, z, A, plan, tol)
            for method, (v, fit) in directions.items():
                n_directions += 1
                velocity = z @ v
                F_a, F_b, F_true = [float(weights @ velocity**2) for weights in (qa, qb, q)]
                raw_p = float(A["g"] @ v)
                b_p, true_p = float(B["g"] @ v), float(truth["g"] @ v)
                true_cost = float(truth["b"] @ v / truth["p"])
                scale = np.sqrt(2*plan["quadratic_budget"]/F_a) if F_a > effect_tol**2 else None
                values = {
                    "parameter_norm": float(np.linalg.norm(v)), "speed_norm_pop": np.sqrt(F_true), "A_p_prime": raw_p,
                    "B_raw_p_prime": b_p, "B_center_p_prime": float(gB_center @ v),
                    "population_p_prime": true_p, "population_p_decrease": float(true_p < -effect_tol),
                    "B_raw_p_decrease": float(b_p < -effect_tol), "population_cost_improvement": true_cost,
                    "B_cost_improvement": float(B["b"] @ v / B["p"]) if B["p"] else None,
                    "B_path_residual": float(qb @ (velocity - B["f"])**2) if B["p"] else None,
                    "population_path_residual": float(q @ (velocity - truth["f"])**2),
                    "half_F_A": F_a/2, "half_F_B": F_b/2, "half_F_population": F_true/2,
                    "A_budget_scaled_population_KL_quadratic": None if scale is None else scale**2 * F_true/2,
                    "A_budget_scaled_population_cost_improvement": None if scale is None else scale * true_cost,
                    "A_budget_scale_undefined": float(scale is None), "rank_A": fit["rank"] if fit else None,
                    "KKT_A": fit["kkt"]["stationarity"] if fit else None,
                }
                loc = f"{name}/{size}/{row_id}/{method}"
                for metric, value in values.items():
                    chk.check("sample_direction", f"{loc}/{metric}", value, old_row["methods"][method][metric])
                    if value is not None:
                        methods[method][metric].append(value)
                methods[method]["B_correctness_error"].append(b_p - true_p)
                if B["p"]:
                    methods[method]["B_cost_error"].append(values["B_cost_improvement"] - true_cost)
                if true_p < -effect_tol:
                    methods[method]["negative_correctness_magnitudes"].append(-true_p)
                if scale is not None:
                    methods[method]["budget_scaled_true_correctness"].append(scale * true_p)
                if method in ("raw_equal", "center_equal", "damped_equal"):
                    fitted_g = A["g"] if method == "raw_equal" else centered_A["g"]
                    fitted_dp = fitted_g @ v
                    identity = (truth["g"] - fitted_g) @ v
                    methods[method]["fitted_constraint_derivative"].append(fitted_dp)
                    methods[method]["identity_exact_residual"].append(abs(true_p - identity - fitted_dp))
                    methods[method]["identity_if_exact_equality_residual"].append(abs(true_p - identity))
        assert counters == dict(zip(("zero_A", "zero_B", "flat_or_missing_A"),
                                    (ref["A_zero_success"], ref["B_zero_success"], ref["A_flat_or_missing_cost"])))
        cells_results = {}
        for method, metrics in methods.items():
            summary = {key: distribution(values) for key, values in metrics.items()}
            summary.setdefault("negative_correctness_magnitudes", distribution([]))
            summary["rank_histogram"] = dict(Counter(int(rank) for rank in metrics.get("rank_A", ())))
            summary["population_minus_B_p_prime_rmse"] = float(np.linalg.norm(metrics["B_correctness_error"]) /
                                                               np.sqrt(plan["repeats"]))
            chk.check("sample_aggregates", f"{name}/{size}/{method}/rmse",
                      summary["population_minus_B_p_prime_rmse"],
                      ref["methods"][method]["population_minus_B_p_prime_rmse"])
            for key, stats in ref["methods"][method].items():
                if isinstance(stats, dict):
                    for metric, val in stats.items():
                        chk.check("sample_aggregates", f"{name}/{size}/{method}/{key}/{metric}",
                                  summary[key][metric], val)
            cells_results[method] = summary
        summaries.append({"model": name, "G": size, "pairs": plan["repeats"], "counts": dict(counters),
                          "moment_estimation": {key: distribution(v) for key, v in errors.items()},
                          "methods": cells_results})
    assert len(spawn_keys) == 2 * len(cells)
    return {"cells": len(summaries), "pairs": len(cells) * plan["repeats"], "direction_evaluations": n_directions,
            "distinct_seed_spawn_keys": len(spawn_keys), "counts_A_B_all_exactly_match": True,
            "totals": {key: sum(cell["counts"][key] for cell in summaries)
                       for key in ("zero_A", "zero_B", "flat_or_missing_A")}, "by_cell": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    design = read_json(DESIGN)
    exact = read_json(ARCHIVE / "numerical_results.json")
    projected = read_json(ARCHIVE / "projection_summary.json")
    chk = Comparisons()
    results = {
        "reviewed_commit": "a83e0972dbf73427d6ac24aee61f06c210f5b4ae",
        "environment": {"os": platform.system(), "python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "torch": str(torch.__version__), "device": "cpu"},
        "input_sha256": {str(path.as_posix()): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (DESIGN, ARCHIVE / "numerical_results.json", ARCHIVE / "projection_summary.json")},
        "exact": review_exact(design, exact, chk),
        "nested": review_nested(design, exact, chk),
        "shared_prefix": review_shared(design, exact, chk),
        "finite_sample": review_sampling(design, projected, chk),
        "comparison": dict(chk.stats),
        "mismatch_examples": chk.examples,
    }
    thresholds_pass = not results["exact"]["outside_frozen_thresholds"]
    mismatches = sum(s["mismatches"] for s in chk.stats.values())
    results["comparison_tolerances"] = {"rank_and_flags": "enumerated equal by integer/binary difference",
                                        "other_numeric_atol": 2e-8, "other_numeric_rtol": 2e-8}
    results["independent_numeric_check"] = "PASS" if thresholds_pass and not mismatches else "DISCREPANCIES"
    args.output.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Audit independent numeric check {results['independent_numeric_check']}")
    print(f"{results['exact']['models']} exact models, {len(results['nested'])} nested levels, "
          f"{results['finite_sample']['cells']} cells, {results['finite_sample']['pairs']} A/B pairs, "
          f"{results['finite_sample']['direction_evaluations']} direction evaluations")
    print(f"Archived numerical comparisons with discrepancies: {mismatches}")
    print(f"Frozen residual threshold exceptions: {results['exact']['outside_frozen_thresholds']}")
    if not thresholds_pass or mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
