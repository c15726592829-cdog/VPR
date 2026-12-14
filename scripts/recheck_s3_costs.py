"""Reproduce the exploratory within-prefix / composition split using pinned G32 rows.

Run from the repository root with python -B -m scripts.recheck_s3_costs.
Only the six published undamped raw-score, mixture-equality directions are used.
"""

import json
import math

import numpy as np

from scripts.verify_s3 import (CAL, FINAL, G32, G32_HASH, ROOT, digest, git_reader,
                               manifest, require)

REFERENCE = ROOT / "validation/RQ03_S3_G32_REVIEW/decomposition.json"
ATOL = 1e-8  # reproduction tolerance, not a scientific acceptance criterion


def close(x, y):
    return math.isclose(x, y, rel_tol=0, abs_tol=ATOL)


def components(success, cost, slope):
    """Equal-weight prefix grid. Center the directional score across ALL rows of each prefix."""
    r, c, t = (np.asarray(v, dtype=float) for v in (success, cost, slope))
    require(r.ndim == 2 and r.shape == c.shape == t.shape and np.isin(r, [0, 1]).all()
            and np.isfinite(c).all() and np.isfinite(t).all(), "Invalid prefix grid")
    m = r.sum(axis=1)
    total = m.sum()
    require(total > 0, "No successes: mixture cost is undefined")
    mu = (r * c).sum() / total
    u = t - t.mean(axis=1, keepdims=True)
    means = np.divide((r * c).sum(axis=1), m, out=np.zeros_like(m), where=m > 0)
    within = (r * (means[:, None] - c) * u).sum(axis=1) / total
    mix = (mu - means) * (r * u).sum(axis=1) / total
    gain = (r * (mu - c) * u).sum() / total
    require(close(within.sum() + mix.sum(), gain), "Conditional cost decomposition")
    failed = None
    all_gain = -(c * u).mean()
    if total < r.size:
        neg = 1 - r
        nu = (neg * c).sum() / neg.sum()
        failed = (neg * (nu - c) * u).sum() / neg.sum()
        p = r.mean()
        require(close(all_gain, p * gain + (1 - p) * failed + (nu - mu) * (r * u).mean()),
                "All-path cost decomposition")
    metrics = dict(within_success=within.sum(), changing_success_weights=mix.sum(),
                   conditional_gain=gain, centered_all_cost_gain=all_gain,
                   centered_failure_gain=failed, centered_dp=(r * u).mean(),
                   raw_dp=(r * t).mean(), quadratic=0.5 * (t * t).mean())
    # A singleton has no within-pair differences. Zero successes have no local estimand.
    terms = [float(v) if n else None for n, v in zip(m, within, strict=True)]
    return metrics, terms


def reference_energy(z, r, c, direction):
    """QR projector check against the prior bordered-system computation, A only.

    Conditional mean over all within-prefix permutations of successful costs.
    This is a descriptive reference, not a statistical null distribution.
    """
    require(np.linalg.matrix_rank(z) == z.shape[1] and r.sum() > 0, "A: rank or support")
    q, _ = np.linalg.qr(z, mode="reduced")
    normal = q @ (q.T @ r.ravel())
    require(np.linalg.norm(normal) > 1e-10, "A: degenerate constraint")
    normal /= np.linalg.norm(normal)
    h = q @ q.T - np.outer(normal, normal)
    f = r * ((r * c).sum() / r.sum() - c)
    f -= f.mean(axis=1, keepdims=True)
    f = f.ravel()
    energy = f @ f
    require(energy > 0 and np.max(np.abs(h @ f - z @ direction)) < ATOL,
            "A: target energy or fitted response")
    avg = f.copy()
    variance = 0.0
    for j, row in enumerate(r):
        ids = j * r.shape[1] + np.flatnonzero(row)
        if len(ids) > 1:
            avg[ids] = f[ids].mean()
            block = h[np.ix_(ids, ids)]
            variance += f[ids].var(ddof=1) * (np.trace(block) - block.sum() / len(ids))
    fixed = avg @ h @ avg
    return dict(chi=f @ h @ f / energy, conditional_mean_chi=(fixed + variance) / energy,
                fixed_label_component=fixed / energy, reassignment_component=variance / energy)


def evaluate(rows, analysis):
    grid = {(f"X{x:02}", b, i) for x in range(12) for b in "AB" for i in range(32)}
    indexed = {(row["prefix_id"], row["batch"], row["rollout_index"]): row for row in rows}
    require(len(indexed) == len(rows) and indexed.keys() == grid, "G32 path grid")

    def matrix(batch, field):
        return np.array([[indexed[f"X{x:02}", batch, i][field] for i in range(32)] for x in range(12)],
                        dtype=np.float64)

    for label, contrasts, geometry in (("V0", "V0_primary", "V0_geometry"),
                                        ("V1", "V1_sensitivity", "V1_summary")):
        secondary = analysis[contrasts]["details"]["secondary"]
        delta = secondary["delta_nats"]
        require(delta == 0.01, "Original A KL budget")
        entries = analysis[geometry]["raw_score"]["fitted_and_out_of_sample"]
        a, b = matrix("A", label), matrix("B", label)
        za, zb = matrix("A", "score"), matrix("B", "score")
        ca, cb = matrix("A", "cost_tokens"), matrix("B", "cost_tokens")
        for d in (16, 32, 64):
            entry, = [t for t in entries if t["dimension"] == d and t["constraint"] == "mixture_equal"
                      and t["trace_multiplier"] == 0]
            v = np.array(entry["direction"], dtype=float)
            require(v.shape == (d,) and entry["status"] == "ESTIMATED", "Missing A direction")
            baseline = reference_energy(za[:, :, :d].reshape(-1, d), a, ca, v)
            quad = 0.5 * np.mean((za[:, :, :d] @ v) ** 2)
            require(quad > 0, "No A energy for normalization")
            scale = math.sqrt(delta / quad)
            saved = secondary["H3_3_KL_matched"][str(d)]
            require(close(scale, saved["A_scale"]) and close(baseline["chi"], entry["chi"])
                    and np.allclose(v * scale, saved["direction"], rtol=0, atol=ATOL), "A mismatch")
            metrics, parts = components(b, cb, zb[:, :, :d] @ (v * scale))
            for name, field in (("conditional_gain", "cost_improvement_derivative"),
                                ("raw_dp", "correctness_derivative"), ("quadratic", "local_KL_quadratic")):
                require(close(metrics[name], saved["B"][field]), f"Frozen B mismatch: {field}")
            yield dict(automatic=label, d=d, A_ref=baseline, A_scale=scale, A_success=int(a.sum()),
                       B_success=int(b.sum()), B_support=b.sum(axis=1).astype(int).tolist(),
                       B_matched=metrics, B_within_terms=parts)


def check_results(actual, reference):
    """Compare by label and dimension, preserving missing local values."""
    require(reference["source_commit"] == CAL and reference["delta_A"] == 0.01, "Reference baseline")
    expected = {(r["automatic"], r["d"]): r for r in reference["calculations"]}
    require(len(expected) == len(reference["calculations"]) == 6, "Reference denominator")
    errors = []

    def compare(value, prior, field):
        if isinstance(value, dict):
            for k, v in value.items():
                compare(v, prior[k], f"{field}/{k}")
        elif isinstance(value, list):
            for i, (v, p) in enumerate(zip(value, prior, strict=True)):
                compare(v, p, f"{field}/{i}")
        elif value is None or prior is None:
            require(value is prior, f"Support mismatch: {field}")
        elif isinstance(value, (int, str)):
            require(value == prior, f"Identity mismatch: {field}")
        else:
            require(close(value, prior), f"Numerical mismatch: {field}")
            errors.append(abs(value - prior))

    for row in actual:
        key = row["automatic"], row["d"]
        compare(row, expected.pop(key), str(key))
    require(not expected, "Incomplete result")
    return float(max(errors))


def main():
    with git_reader() as blob:
        _, files = manifest(blob, G32, FINAL, G32_HASH, 20, True)
    data = files[FINAL + "/labeled_score_dataset.json"]
    analysis = files[FINAL + "/formal_analysis.json"]
    reference = json.loads(REFERENCE.read_bytes())
    require(reference["source_hashes"]["table"] == digest(data) and
            reference["source_hashes"]["analysis"] == digest(analysis), "Reference input mismatch")
    result = list(evaluate(json.loads(data), json.loads(analysis)))
    residual = check_results(result, reference)
    print(json.dumps({"source_commit": G32, "scope": "POST_HOC_EXPLORATORY",
                      "max_abs_numeric_difference": residual, "calculations": result},
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
