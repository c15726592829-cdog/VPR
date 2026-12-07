"""Report selection and support without treating unavailable gains as zero."""

from collections import Counter, defaultdict

import numpy as np

from vpr.statistics import numeric_band


ESTIMANDS = {
    "fixed_tilt": "fixed_tilt_B",
    "independent_frontier": "independent_frontier_B",
}


def fraction(count, denominator):
    return {"count": count, "denominator": denominator, "proportion": count / denominator if denominator else None}


def _distribution(rows, batch, key):
    values = [row[batch][key] for row in rows if row[batch][key] is not None]
    return {
        "observed": len(values), "cohort": len(rows),
        "mean": float(np.mean(values)) if values else None,
        "p10_p25_p50_p75_p90": np.quantile(values, [.10, .25, .50, .75, .90]).tolist() if values else None,
    }


def _summarize(entries, analysis, threshold):
    field = ESTIMANDS[analysis]
    planned = len(entries)
    constructed = [row for row, _ in entries if row["present"]]
    sampled = [row for row, _ in entries if row["fully_sampled"]]
    estimable = [(row, point) for row, point in entries if point["fit_A"] is not None and point[field] is not None]
    relative = [(row, point) for row, point in estimable if point[field]["relative_gain"] is not None]
    passed = [(row, point) for row, point in relative if point["quality"][analysis]["passed"]]
    achieved = sum(point[field]["relative_gain"] >= threshold for _, point in relative)
    achieved_passed = sum(point[field]["relative_gain"] >= threshold for _, point in passed)
    reasons = Counter(reason for _, point in entries for reason in point["quality"][analysis]["exclusion_reasons"])
    return {
        "populations": {
            "planned": fraction(planned, planned),
            "constructed": fraction(len(constructed), planned),
            "fully_sampled": fraction(len(sampled), len(constructed)),
            "frontier_estimable": fraction(len(estimable), len(sampled)),
            "relative_gain_estimable": fraction(len(relative), len(estimable)),
            "quality_pass": fraction(len(passed), len(relative)),
            "meaningful_gain": fraction(achieved, len(relative)),
        },
        "observed_attainment": {
            "all_planned": fraction(achieved, planned),
            "relative_gain_estimable": fraction(achieved, len(relative)),
            "quality_pass": fraction(achieved_passed, len(passed)),
        },
        "quality_pass_of_all_planned": fraction(len(passed), planned),
        "unestimable_of_all_planned": fraction(planned - len(relative), planned),
        "exclusion_reasons_of_all_planned": {reason: fraction(count, planned) for reason, count in sorted(reasons.items())},
    }


def coverage_report(entries, analysis, options):
    field = ESTIMANDS[analysis]
    threshold = options["meaningful_relative_gain"]
    strata = {name: defaultdict(list) for name in (
        "dataset", "prefix_type", "success_probability_A", "correct_count_A", "correct_count_B", "ess_B", "relative_ess_B",
    )}
    sampled, estimable, passed = [], [], []
    for row, point in entries:
        result = point[field]
        bands = {
            "dataset": row["dataset"],
            "prefix_type": row["prefix_id"],
            "success_probability_A": numeric_band(
                row["A"]["success_probability"] if row["A_complete"] else None, options["success_probability_breaks"]),
            "correct_count_A": numeric_band(row["A"]["correct_count"] if row["A_complete"] else None,
                                            options["correct_count_breaks"]),
            "correct_count_B": numeric_band(row["B"]["correct_count"] if row["B_complete"] else None,
                                            options["correct_count_breaks"]),
            "ess_B": numeric_band(result["ess"] if result is not None else None, options["ess_breaks"]),
            "relative_ess_B": numeric_band(result["relative_ess"] if result is not None else None,
                                           options["relative_ess_breaks"]),
        }
        for name, band in bands.items():
            strata[name][band].append((row, point))
        if row["fully_sampled"]:
            sampled.append(row)
        if point["fit_A"] is not None and result is not None:
            estimable.append(row)
        if point["quality"][analysis]["passed"]:
            passed.append(row)
    distributions = {}
    for name, cohort in (("fully_sampled", sampled), ("frontier_estimable", estimable), ("quality_pass", passed)):
        distributions[name] = {
            batch: {key: _distribution(cohort, batch, key) for key in (
                "success_probability", "mean_all", "mean_success", "mean_failure", "variance_success")}
            for batch in ("A", "B")
        }
    report = _summarize(entries, analysis, threshold)
    report["strata"] = {
        name: {band: _summarize(group, analysis, threshold) for band, group in sorted(groups.items())}
        for name, groups in strata.items()
    }
    report["selection_distributions"] = distributions
    return report
