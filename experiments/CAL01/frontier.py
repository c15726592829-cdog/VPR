"""An independent finite-uniform-support solver for offline CAL01 diagnostics."""

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


BUDGETS = (.01, .05, .1, .2)


def tilt(costs, u):
    c = np.asarray(costs, dtype=float)
    mean = float(c.mean())
    centered_at_min = c - c.min()
    minimum = centered_at_min == 0
    ceiling = math.log(len(c) / int(minimum.sum()))
    if u is None:  # The exact infinite-tilt limit.
        weights = minimum / minimum.sum()
        kl = ceiling
    else:
        logits = -u * centered_at_min
        log_weights = logits - logsumexp(logits)
        weights = np.exp(log_weights)
        kl = float(weights @ (log_weights + math.log(len(c))))
        kl = min(ceiling, max(0., kl))
    gain = mean - float(weights @ c)
    return {"u": u, "kl": kl, "saturation_kl": ceiling, "gain": gain,
            "relative_gain": gain / mean if mean else None,
            "ess": float(1 / (weights @ weights)), "weights": weights.tolist()}


def solve(costs, delta):
    if not costs:
        return None
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("A finite, nonnegative KL budget is required.")
    ceiling = math.log(len(costs) / costs.count(min(costs)))
    if ceiling == 0:
        return tilt(costs, 0.) | {"status": "constant_cost"}
    if delta >= ceiling:
        proxy = ceiling - min(1e-10, ceiling / 2)
        return tilt(costs, None) | {"status": "saturated", "finite_proxy_u": solve(costs, proxy)["u"]}
    if delta == 0:
        return tilt(costs, 0.) | {"status": "interior"}
    upper = 1 / (max(costs) - min(costs))
    while tilt(costs, upper)["kl"] < delta:
        upper *= 2
    u = brentq(lambda x: tilt(costs, x)["kl"] - delta, 0, upper,
               xtol=1e-15, rtol=1e-14)
    return tilt(costs, u) | {"status": "interior"}


def moments(costs):
    if not costs:
        return {"n": 0, "mean": None, "variance": None, "range": None}
    return {"n": len(costs), "mean": float(np.mean(costs)),
            "variance": float(np.var(costs)), "range": max(costs) - min(costs)}


def diagnose(a, b, delta):
    fit_a = solve(a, delta) if len(a) >= 2 else None
    fit_b = solve(b, delta) if len(b) >= 2 else None
    if fit_a is None or fit_b is None:
        return {"target": delta, "fit_A": fit_a, "fit_B": fit_b, "B_fixed": None,
                "classification": "missing_success_support"}
    fixed = tilt(b, fit_a.get("finite_proxy_u", fit_a["u"]))
    result = {"target": delta, "fit_A": fit_a, "fit_B": fit_b, "B_fixed": fixed,
              "B_minus_A_kl": fixed["kl"] - fit_a["kl"] if fixed else None}
    var_a, var_b = moments(a)["variance"], moments(b)["variance"]
    if var_a == 0 or var_b == 0:
        return result | {"classification": "zero_variance"}
    if fit_a["status"] == "saturated":
        return result | {"classification": "A_saturated"}
    u = fit_a["u"]
    local = delta * var_b / var_a
    eps_a = u * (max(a) - min(a))
    eps_b = u * (max(b) - min(b))
    actual = fixed["kl"]
    near_ceiling = actual >= .99 * fixed["saturation_kl"]
    return result | {
        "A_local_u": math.sqrt(2 * delta / var_a),
        "B_local_u": math.sqrt(2 * delta / var_b),
        "B_local_kl_using_target": local,
        "B_local_kl_using_exact_A_u": var_b * u ** 2 / 2,
        "B_local_error": local - actual,
        "B_local_relative_error": (local - actual) / actual if actual else None,
        "u_times_range_A": eps_a, "u_times_range_B": eps_b,
        "guaranteed_log_ratio_bound": eps_a + eps_b,
        "within_10pct_observed": abs(local - actual) <= .1 * actual,
        "classification": ("B_near_saturation" if near_ceiling else
                           "within_conservative_10pct_bound" if eps_a + eps_b <= math.log1p(.1)
                           else "outside_conservative_10pct_bound"),
    }
