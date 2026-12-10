"""Compare the independent RQ02 path-level recomputation with archived E001 evidence."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from research.S2_finite_sampling.e001 import ARCHIVE, LABELS, key


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(folder):
    result = read(folder / "finite_sample_summary.json")
    source = read(ARCHIVE / "kl_drift_summary.json")
    science = read(ARCHIVE / "scientific_results.json")
    delta = science["V0"]["primary_conditional_kl_nats"]
    margin = .025
    errors = {}
    for label in LABELS:
        target = result["verifiers"][label]
        archived = {
            g: {key(row): next(p["B_actual_and_fit"] for p in row["points"]
                              if p["target_conditional_kl_nats"] == delta)
                for row in values}
            for g, values in source[label]["by_size"].items()
        }
        common = set.intersection(*[{k for k, p in rows.items() if p is not None} for rows in archived.values()])
        assert common == {tuple(k) for k in target["common_estimable_keys"]}
        drift_error = []
        for g, rows in archived.items():
            rerun = {key(row): row for row in target["prefixes_by_scale"][g]}
            assert set(rerun) == set(rows)
            for k, point in rows.items():
                r = rerun[k]
                assert (r["drift"] is None) == (point is None)
                if point is None:
                    continue
                drift_error.extend([abs(r["drift"] - point["kl_drift_B_minus_A"]),
                                    abs(r["B_kl"] - point["actual_conditional_kl_B"])])
            levels = target["scales"][g]
            used = [point for point in rows.values() if point is not None]
            assert levels["dual_batch_estimable"] == len(used)
            assert levels["over_target"] == sum(p["actual_conditional_kl_B"] > delta for p in used)
            assert levels["absolute_drift_over_margin"] == sum(abs(p["kl_drift_B_minus_A"]) > margin for p in used)
            assert levels["over_target_plus_margin"] == sum(p["actual_conditional_kl_B"] > delta + margin for p in used)
            old_mean = np.mean([abs(rows[k]["kl_drift_B_minus_A"]) for k in sorted(common)])
            np.testing.assert_allclose(levels["common_abs_drift_prefix_mean"], old_mean, rtol=0, atol=1e-9)
        g_max = str(max(map(int, archived)))
        levels = target["scales"][g_max]
        reported = science[label]["by_conditional_kl_nats"][str(delta)]
        gain_error = []
        for model, field in (("fixed_tilt", "fixed_relative_question_mean"),
                             ("independent_frontier", "same_relative_question_mean")):
            baseline = reported[model]["effect_and_prediction_by_cohort"]["frontier_estimable"]["relative_gain_B"]["point"]
            gain_error.append(abs(levels[field] - baseline))
        errors[label] = {"max_path_KL_or_drift_abs_error": max(drift_error), "max_gain_abs_error": max(gain_error)}
        assert max(drift_error + gain_error) <= 1e-9
    return {"status": "PASS", "tolerance": 1e-9, "rows": result["rows"], "planned": result["planned"], "errors": errors}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    options = parser.parse_args()
    print(json.dumps(verify(options.evidence), indent=2))
