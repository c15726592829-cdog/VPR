"""Uncertainty summaries with questions as the sampling unit."""

from bisect import bisect_right
from collections import defaultdict
from statistics import NormalDist

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom


def dual_batch_coverage(p, samples_per_batch, minimum_successes):
    """Probability that each of two independent binomial batches meets the count cutoff."""
    if not 0 <= p <= 1 or not 0 <= minimum_successes <= samples_per_batch:
        raise ValueError("Expected a success probability and a feasible minimum success count.")
    return float(binom.sf(minimum_successes - 1, samples_per_batch, p) ** 2)


def numeric_band(value, breaks):
    if value is None:
        return "unavailable"
    index = bisect_right(breaks, value)
    if index == 0:
        return f"<{breaks[0]:g}"
    if index == len(breaks):
        return f">={breaks[-1]:g}"
    return f"[{breaks[index - 1]:g},{breaks[index]:g})"


def interval(values, confidence):
    tail = (1. - confidence) / 2.
    return np.quantile(values, [tail, 1. - tail]).tolist()


def wilson(successes, count, confidence):
    if not count:
        return None
    z = NormalDist().inv_cdf((1. + confidence) / 2.)
    p = successes / count
    scale = 1 + z * z / count
    center = (p + z * z / (2. * count)) / scale
    error = z * np.sqrt(p * (1 - p) / count + (z / (2 * count)) ** 2) / scale
    return [max(0., center - error), min(1., center + error)]


def conditional_intervals(costs, frozen_u, repetitions, confidence, rng):
    """Resample successful Batch B costs, retaining the independently fixed tilt."""
    costs = np.asarray(costs, dtype=float)
    if len(costs) < 2:
        return None
    sample = rng.choice(costs, size=(repetitions, len(costs)), replace=True)
    centered = sample - sample.min(axis=1, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore"):
        log_proposal = -frozen_u * centered
        log_weights = log_proposal - logsumexp(log_proposal, axis=1, keepdims=True)
        weights = np.exp(log_weights)
        kl_terms = np.where(weights > 0, weights * (log_weights + np.log(len(costs))), 0.)
    gain = centered.mean(axis=1) - (weights * centered).sum(axis=1)
    mean = sample.mean(axis=1)
    relative = gain[mean > 0] / mean[mean > 0]
    return {
        "gain": interval(gain, confidence),
        "relative_gain": interval(relative, confidence) if len(relative) else None,
        "conditional_kl": interval(kl_terms.sum(axis=1), confidence),
    }


def clustered_summary(items, repetitions, confidence, rng, *, variance=False):
    """Summarize one mean per question, bootstrapping within dataset strata."""
    by_question = defaultdict(list)
    for dataset, question, value in items:
        if value is not None:
            by_question[(dataset, question)].append(float(value))
    strata = defaultdict(list)
    for (dataset, _), values in by_question.items():
        strata[dataset].append(float(np.mean(values)))
    count = len(by_question)
    reduce = (lambda a, axis: np.var(a, axis=axis, ddof=1)) if variance else np.mean
    enough = count >= (2 if variance else 1)
    combined = [value for values in strata.values() for value in values]
    estimates = None
    # A singleton stratum is allowed descriptively, but cannot yield a useful CI.
    if strata and all(len(values) > 1 for values in strata.values()):
        draws = np.concatenate([
            rng.choice(values, size=(repetitions, len(values)), replace=True)
            for values in strata.values()
        ], axis=1)
        estimates = interval(reduce(draws, axis=1), confidence)
    return {
        "questions": count,
        "point": float(reduce(combined, axis=0)) if enough else None,
        "ci": estimates,
    }


def cross_validated_predictions(records, fold_by_question):
    """OLS fits and scaling are learned only on other questions' Batch A features."""
    predictors = {
        "Reference": (),
        "Mean-Length": ("mean",),
        "Difficulty": ("success_probability",),
        "Variance": ("variance",),
        "Controls": ("success_probability", "mean", "cap"),
        "Controls+Variance": ("success_probability", "mean", "cap", "variance"),
    }
    folds = sorted(set(fold_by_question.values()))
    output = []
    for fold in folds:
        train = [r for r in records if fold_by_question[r["question_id"]] != fold]
        test = [r for r in records if fold_by_question[r["question_id"]] == fold]
        # Analytic predictions still exist when a fold cannot fit a regression.
        if not train:
            output.extend(row | {"predictions": {}} for row in test)
            continue
        target = np.array([r["observed"] for r in train])
        # Give each question equal total weight across its eligible prefixes.
        counts = defaultdict(int)
        for row in train:
            counts[row["question_id"]] += 1
        weighting = np.sqrt([1. / counts[r["question_id"]] for r in train])
        predictions = {}
        for name, columns in predictors.items():
            design = np.asarray([[r[k] for k in columns] for r in train], dtype=float)
            checks = np.asarray([[r[k] for k in columns] for r in test], dtype=float)
            if not test:
                break
            mean, scale = design.mean(axis=0), design.std(axis=0)
            scale[scale == 0] = 1.
            design = np.column_stack([np.ones(len(train)), (design - mean) / scale])
            checks = np.column_stack([np.ones(len(test)), (checks - mean) / scale])
            # Constant fields (the common cap here) naturally have zero influence.
            if len(counts) <= np.linalg.matrix_rank(design):
                continue
            coef, *_ = np.linalg.lstsq(design * weighting[:, None], target * weighting, rcond=None)
            predictions[name] = checks @ coef
        for index, sample in enumerate(test):
            output.append(sample | {"predictions": {
                name: float(values[index]) for name, values in predictions.items()
            }})
    return output
