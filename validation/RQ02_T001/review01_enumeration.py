"""Exact count-state sums for the binary REVIEW01 counterexample."""

from fractions import Fraction
import json
from math import comb, exp, log

from scipy.optimize import brentq
from scipy.special import xlogy


def binary_kl(p, t):
    if p in (0., 1.):
        return 0.
    r = p / (p + (1. - p) * exp(-t))
    return float(xlogy(r, r / p) + xlogy(1. - r, (1. - r) / (1. - p)))


def binary_root(p, delta):
    if p in (0., 1.) or delta >= -log(p):
        return None
    return brentq(lambda t: binary_kl(p, t) - delta, 0., 64., xtol=1e-14)


def enumerate_case(m=8, p=Fraction(2, 5), delta=.1, excess=.025):
    mass = [comb(m, k) * p ** k * (1 - p) ** (m - k) for k in range(m + 1)]
    fits = [binary_root(k / m, delta) for k in range(m + 1)]
    valid = sum(mass[k] for k, t in enumerate(fits) if t is not None)
    pop, b, b_excess = Fraction(0), Fraction(0), Fraction(0)
    closest = float("inf")
    rows = []
    for k, t in enumerate(fits):
        if t is None:
            rows.append({"K_A": k, "P_K_A": str(mass[k]), "status": "no_interior_root"})
            continue
        a_pop = binary_kl(float(p), t)
        b_kl = [binary_kl(j / m, t) for j in range(m + 1)]
        # If A and B have the same count the exact B KL equals the target by construction.
        b_kl[k] = delta
        closest = min(closest, abs(a_pop - delta), *(abs(x - delta - excess) for x in b_kl),
                      *(abs(x - delta) for j, x in enumerate(b_kl) if j != k))
        pop += mass[k] * (a_pop > delta)
        b += mass[k] * sum(prob for prob, value in zip(mass, b_kl, strict=True) if value > delta)
        b_excess += mass[k] * sum(prob for prob, value in zip(mass, b_kl, strict=True) if value > delta + excess)
        rows.append({"K_A": k, "P_K_A": str(mass[k]), "tilt_t": t, "population_kl": a_pop, "B_kl_by_K_B": b_kl})
    if valid == 0 or closest <= 1e-12:
        raise ArithmeticError("A probability is undefined or a nonstructural threshold tie requires higher precision.")
    values = {"A_interior": valid, "population_over_given_A_interior": pop / valid,
              "B_over_given_A_interior": b / valid, "B_over_margin_given_A_interior": b_excess / valid}
    return {
        "costs": [20, 70], "M_A": m, "M_B": m, "low_cost_probability": str(p),
        "delta": delta, "excess_margin": excess, "joint_count_states": (m + 1) ** 2,
        "probabilities": {k: {"rational": str(v), "value": float(v)} for k, v in values.items()},
        "min_nonstructural_threshold_gap_nat": closest, "binomial_mass_by_K_B": [str(v) for v in mass],
        "A_states": rows,
    }


if __name__ == "__main__":
    print(json.dumps(enumerate_case(), indent=2))
