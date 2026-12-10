"""Numerical summaries for the registered replay comparisons."""
import math

import numpy as np


QUANTILES = (.50, .90, .95, .99)


def distribution(deltas):
    values = np.asarray(deltas, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Empty or nonfinite diagnostic deltas")
    absolute = np.abs(values)
    return {
        "tokens": int(values.size),
        "mean_signed_nat": float(np.mean(values)),
        "mae_nat": float(np.mean(absolute)),
        "rmse_nat": float(np.sqrt(np.mean(np.square(values)))),
        **{f"p{round(q * 100)}_absolute_nat": float(np.quantile(absolute, q)) for q in QUANTILES},
        "max_absolute_nat": float(np.max(absolute)),
        "tokens_over_0_02": int((absolute > .02).sum()),
        "token_fraction_over_0_02": float(np.mean(absolute > .02)),
    }


def compare(ordinal, a, b, include_token_vectors=False):
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    deltas = left - right
    T = len(deltas)
    # The caller supplies the original torch FP32 reduction separately.
    delta = float(deltas.sum())
    out = {"ordinal": ordinal, **distribution(deltas), "path_signed_nat": delta,
           "path_absolute_nat": abs(delta), "path_limit_nat": .05 + .002 * T,
           "observed_path_ratio": math.exp(delta)}
    positions = (np.arange(T) * 3) // T
    out["position_mae_nat"] = [float(np.abs(deltas[positions == k]).mean())
                               if (positions == k).any() else None for k in range(3)]
    if include_token_vectors:
        out["token_delta_nat"] = deltas.tolist()
    return out


def aggregate(rows, deltas):
    result = distribution(np.concatenate(deltas))
    abs_flags = [r["historical_fp32_path_absolute_nat"] > r["path_limit_nat"] for r in rows]
    token_flags = [r["max_absolute_nat"] > .02 for r in rows]
    result.update(
        paths=len(rows), path_failures=sum(abs_flags),
        path_fraction_over_limit=sum(abs_flags) / len(rows),
        paths_with_token_failure=sum(token_flags),
        original_gate="FAIL" if any(abs_flags + token_flags) or result["p99_absolute_nat"] > .01 else "PASS",
    )
    lengths = np.array([r["tokens"] for r in rows])
    mae = np.array([r["mae_nat"] for r in rows])
    result["pearson_path_length_vs_mae"] = (
        float(np.corrcoef(lengths, mae)[0, 1]) if np.std(lengths) and np.std(mae) else None
    )
    position_chunks = [np.concatenate([
        np.abs(delta)[(np.arange(len(delta)) * 3) // len(delta) == j] for delta in deltas
    ]) for j in range(3)]
    result["position_terciles"] = [
        {"tokens": len(p), "mae_nat": float(p.mean()) if len(p) else None}
        for p in position_chunks
    ]
    return result


def repeat_summary(path_results, comparison, include_vectors=False):
    rows = []
    deltas = []
    for ordinal, (a, b) in enumerate(path_results, 1):
        left, left_total = a
        right, right_total = b
        row = compare(ordinal, left, right, include_vectors)
        fp32_delta = left_total - right_total
        row.update(historical_fp32_path_signed_nat=fp32_delta,
                   historical_fp32_path_absolute_nat=abs(fp32_delta),
                   path_reduction_difference_nat=fp32_delta - row["path_signed_nat"])
        rows.append(row)
        deltas.append(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))
    return {"comparison": comparison, "aggregate": aggregate(rows, deltas), "paths": rows}
