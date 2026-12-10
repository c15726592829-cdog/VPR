"""Independent deterministic gate for the original shared-parameter model."""

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize


def exact_shared(original):
    spec = original["multi_prefix"]
    nu = np.array(spec["nu"])
    groups = [tuple(np.array(case[k], dtype=float) for k in ("q", "R", "C", "features")) for case in spec["cases"]]
    probabilities = [q @ r for q, r, *_ in groups]
    costs = [(q*r) @ c/p for (q, r, c, _), p in zip(groups, probabilities, strict=True)]
    p = nu @ probabilities
    pooled = nu @ (np.array(probabilities)*costs)/p
    z = [x - q @ x for q, _, _, x in groups]
    rows = np.vstack([(q*r) @ score for (q, r, *_), score in zip(groups, z, strict=True)])
    F = sum(w * (score.T @ (q[:, None]*score))
            for w, (q, *_), score in zip(nu, groups, z, strict=True))
    b = sum(w * ((q*r*(pooled-c)) @ score)
            for w, (q, r, c, _), score in zip(nu, groups, z, strict=True))
    directions = {}
    for key, limits in (("pooled_equal",(nu @ rows)[None, :]), ("per_prefix_equal",rows)):
        basis = null_space(limits)
        reduced = basis.T @ F @ basis
        directions[key] = basis @ np.linalg.solve(reduced, basis.T @ b)
    solve = minimize(lambda v: 0.5*v @ F @ v-b @ v, np.zeros(len(b)), jac=lambda v: F@v-b,
                     constraints={"type":"ineq", "fun":lambda v: rows@v,"jac":lambda v:rows},
                     method="SLSQP", options={"ftol":1e-14, "maxiter":100})
    if not solve.success:
        raise ArithmeticError(solve.message)
    directions["per_prefix_one_sided"] = solve.x
    return {"pooled_mu": float(pooled), "prefix_mean_mu":float(nu @ costs), "per_prefix_g":rows.tolist(),
            "methods":{name:{"V_safe":float(v@F@v), "derivatives":(rows@v).tolist(), "direction":v.tolist()}
                       for name,v in directions.items()}}


def validate_shared(original, archive, atol=2e-8):
    evidence = exact_shared(original)
    old = archive["multi_prefix"]
    checks = [
        (evidence["pooled_mu"], 10/3, "pooled conditional cost"),
        (evidence["prefix_mean_mu"], 3.5, "weighted prefix conditional cost"),
    ]
    for method, got in evidence["methods"].items():
        checks.append((got["V_safe"], old["methods"][method]["V_safe"], method+"/energy"))
        checks.append((got["derivatives"], old["methods"][method]["per_prefix_correctness_derivatives"], method+"/dp"))
    for result, expected, label in checks:
        np.testing.assert_allclose(result, expected, atol=atol, rtol=0, err_msg=label)
    evidence["status"] = "PASS"
    evidence["max_absolute_error"] = max(float(np.max(np.abs(np.array(x)-y))) for x,y,_ in checks)
    return evidence
