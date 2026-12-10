"""Exploratory H1.2 sensitivity using held-out questions and refitted bootstrap."""

from collections import defaultdict
import json

import numpy as np

from .e001 import ARCHIVE, grand_mean


def feature_matrix(rows, variance):
    return np.array([
        [row["dataset"] == "math", row["prefix_id"] == "P1", row["prefix_id"] == "P2",
         row["A"]["mean"], row["A"]["M"] / 128]
        + ([np.sqrt(row["A"]["variance"])] if variance else []) for row in rows
    ], dtype=float)


def predict(x, y, train, test, weights, penalty):
    """Standardize on weighted training rows and leave the intercept unpenalized."""
    weights = weights[train]
    x_train = x[train]
    center = np.average(x_train, axis=0, weights=weights)
    scale = np.sqrt(np.average((x_train - center) ** 2, axis=0, weights=weights))
    scale[scale == 0.] = 1.
    x_train = (x_train - center) / scale
    y_center = np.average(y[train], weights=weights)
    gram = x_train.T @ (weights[:, None] * x_train)
    coef = np.linalg.solve(gram + penalty * np.eye(x.shape[1]), x_train.T @ (weights * (y[train] - y_center)))
    return y_center + ((x[test] - center) / scale) @ coef


def uncertainty_draws(folds, datasets, repetitions, rng):
    groups = defaultdict(list)
    ids = sorted(folds)
    for index, q in enumerate(ids):
        groups[(datasets[q], folds[q])].append(index)
    draws = np.zeros((repetitions + 1, len(ids)), dtype=int)
    draws[0] = 1
    for group in groups.values():
        draws[1:, group] = rng.multinomial(len(group), [1. / len(group)] * len(group), size=repetitions)
    return ids, draws


def analyze(rows, ids, draws, folds, config, delta, estimand, unit):
    response = ("fixed_" if estimand == "fixed_tilt" else "same_") + unit
    selected = [r for r in rows if r[response] is not None and r["A"]["mean"] > 0]
    if not selected:
        return {"prefixes": 0, "analysis_status": "NO_ESTIMABLE_ROWS"}
    idx = np.array([ids.index(r["question_id"]) for r in selected])
    per_question = np.bincount(idx, minlength=len(ids))
    fold = np.array([folds[r["question_id"]] for r in selected])
    y = np.array([r[response] for r in selected])
    x = feature_matrix(selected, True)
    model_names = ("controls", "controls_plus_A_success_sd", "local_asymptotic", "exact_A_frontier")
    constants = np.array([[np.sqrt(2. * delta * row["A"]["variance"]), row["A"]["gain"]]
                          for row in selected])
    if unit == "relative":
        constants /= x[:, 3, None]

    def cross_predict(weights):
        p = np.column_stack([np.zeros((len(y), 2)), constants])
        for f in np.unique(fold):
            test = fold == f
            train = (fold != f) & (weights > 0)
            if not np.any(train):
                return None
            p[test, 0] = predict(x[:, :-1], y, train, test, weights, config["ridge"])
            p[test, 1] = predict(x, y, train, test, weights, config["ridge"])
        return p

    point = None
    samples = []
    for multiplicity in draws:
        weights = multiplicity[idx] / per_question[idx]
        if not np.any(weights):
            continue
        predictions = cross_predict(weights)
        if predictions is None:
            continue
        error = predictions - y[:, None]
        samples.append(np.r_[np.average(np.abs(error), weights=weights, axis=0),
                             np.average(error ** 2, weights=weights, axis=0)])
        if point is None:
            point = predictions
    samples = np.array(samples)
    n_models = len(model_names)
    improvement = samples[:, n_models] - samples[:, n_models + 1]

    def interval(values):
        return np.quantile(values[1:], [.025, .975]).tolist() if len(values) > 1 else None

    return {
        "prefixes": len(y), "questions": int(np.count_nonzero(per_question)), "refits": len(samples) - 1,
        "MAE": {name: float(samples[0, i]) for i, name in enumerate(model_names)},
        "MSE": {name: float(samples[0, n_models + i]) for i, name in enumerate(model_names)},
        "delta_MSE_controls_minus_variance": float(improvement[0]),
        "delta_MSE_refitted_bootstrap_95": interval(improvement),
        "per_question_equal_weight": True,
        "dataset_question_MAE": {
            d: {name: grand_mean([row | {"error": abs(pred[i] - target)}
                                  for row, pred, target in zip(selected, point, y, strict=True)
                                  if row["dataset"] == d], "error")
                for i, name in enumerate(model_names)}
            for d in sorted({r["dataset"] for r in selected})
        },
        "held_out": [
            {k: row[k] for k in ("dataset", "question_id", "prefix_id")}
            | {"fold": int(f), "observed": float(target),
               "predictions": dict(zip(model_names, pred.tolist(), strict=True))}
            for row, f, target, pred in zip(selected, fold, y, point, strict=True)
        ],
    }


def run(design, finite, plan):
    settings = design["h1_2"]
    delta = design["e001"]["delta"]
    historical = json.loads((ARCHIVE / "scientific_results.json").read_text(encoding="utf-8"))
    result = {
        "status": "EXECUTED_EXPLORATORY",
        "original_source": "validation/RQ01_E001/scientific_results.json",
        "models": "A-only training predictors, fixed ridge alpha, dataset and prefix controls.",
        "cohorts": "Quality intersection across both estimands and both verifiers.",
        "estimands": {},
    }
    datasets = {p["question_id"]: p["dataset"] for p in plan.values()}
    g = max(design["e001"]["g"])
    primary = finite["verifiers"]["V0"]["prefixes_by_scale"][g]
    sensitivity = finite["verifiers"]["V1"]["prefixes_by_scale"][g]
    quality_keys = {(r["question_id"], r["prefix_id"]) for r in primary
                    if r["quality_fixed"] and r["quality_independent"]} & {
                        (r["question_id"], r["prefix_id"]) for r in sensitivity
                        if r["quality_fixed"] and r["quality_independent"]
                    }
    folds = historical["V0"]["question_folds"]
    if set(folds) != set(datasets) or set(folds.values()) != set(range(settings["folds"])):
        raise ValueError("Archived question folds do not match the planned questions.")
    ids, draws = uncertainty_draws(folds, datasets, settings["bootstrap_repetitions"], np.random.default_rng(settings["seed"]))
    result["question_folds"] = folds
    for label, rows in (("V0", primary), ("V1", sensitivity)):
        result["estimands"][label] = {}
        for estimand in ("fixed_tilt", "independent_frontier"):
            result["estimands"][label][estimand] = {}
            for unit in ("gain", "relative"):
                result["estimands"][label][estimand][unit] = {
                    cohort: analyze(records, ids, draws, folds, settings, delta, estimand, unit)
                    for cohort, records in (
                        ("estimable", rows), ("common_quality", [r for r in rows
                                                                  if (r["question_id"], r["prefix_id"]) in quality_keys])
                    )
                }
    return result
