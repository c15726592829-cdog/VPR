"""Independent synthetic numerical checks for the review archive."""

from fractions import Fraction
from math import comb

import numpy as np

from vpr.frontier import SuccessCosts
from vpr.statistics import dual_batch_coverage


def derivative_checks():
    costs, masses = [2, 3, 9, 11], [.10, .20, .30, .40]
    support = SuccessCosts(costs, masses)
    h = .00006
    evidence = []
    for delta in [.03, .12, .30]:
        lower, middle, upper = [support.solve(d) for d in (delta-h, delta, delta+h)]
        assert all(point.status == "interior" for point in (lower, middle, upper))
        u = middle.frozen_u
        # Compute the tilted moment independently of the production tilt method.
        raw = np.asarray(masses) * np.exp(-u * np.asarray(costs))
        q = raw / raw.sum()
        c = np.asarray(costs)
        variance = float(q @ (c - q @ c) ** 2)
        first = (upper.gain - lower.gain) / (2*h)
        second = (upper.gain - 2*middle.gain + lower.gain) / h**2
        expected_first = 1. / u
        expected_second = -1. / (u**3 * variance)
        evidence.append({
            "delta": delta, "finite_difference_step": h, "u": u, "tilted_variance": variance,
            "first": {"actual": first, "expected": expected_first, "absolute_error": abs(first-expected_first),
                      "absolute_tolerance": 1e-4},
            "second": {"actual": second, "expected": expected_second, "absolute_error": abs(second-expected_second),
                       "absolute_tolerance": 0.003},
        })
    return {"costs": costs, "reference_probabilities": masses, "interior_checks": evidence}


def binomial_checks(options):
    g, m = 32, 8
    evidence = []
    for p in options["coverage_success_grid"]:
        probability = Fraction(str(p))
        exact = sum(comb(g, k) * probability**k * (1 - probability)**(g-k) for k in range(m, g+1))**2
        reported = dual_batch_coverage(p, g, m)
        evidence.append({"p": p, "probability_both": reported, "exact_sum": float(exact),
                         "absolute_error": abs(reported - float(exact)), "absolute_tolerance": 1e-14})
    return {"G": g, "m": m, "grid": evidence}
