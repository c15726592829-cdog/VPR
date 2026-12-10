"""Reconcile exact geometry and finite sample outcome summaries from the archived evidence."""

import argparse
import json
from pathlib import Path
import math

import numpy as np


def verify(path):
    def read(name):
        return json.loads((path / (name + ".json")).read_text(encoding="utf-8"))

    data = read("numerical_results")
    exact = data["exact"]
    algebra_error = 0.
    for row in exact.values():
        if "score" not in row:
            continue
        q, r, cost, z = (np.asarray(row[k]) for k in ("q", "R", "C", "score"))
        p = q @ r
        mean = q @ (r * cost) / p if p else None
        f = np.zeros(len(q)) if mean is None else r * (mean - cost)
        for fit in row["directions"].values():
            v = np.asarray(fit["direction"])
            zv = z @ v
            algebra_error = max(algebra_error, abs(q @ (zv - f) ** 2 - fit["residual"]),
                                abs(q @ (zv ** 2) - fit["fisher_energy"]))
            if fit["V_safe"] is not None:
                algebra_error = max(algebra_error,
                    abs(np.dot(q, f ** 2) - fit["V_safe"] - fit["L_constraint"] - fit["L_repr"]))
    assert algebra_error <= 1e-9
    levels = data["nested"]
    for kind in ("equal", "nondecreasing"):
        assert np.min(np.diff([r["methods"][kind]["V_safe"] for r in levels])) >= -1e-9
    summary = read("projection_summary")
    total = per_direction = 0
    for c in summary["cases"]:
        rows = c["paired_rows"]
        total += len(rows)
        assert len(rows) == c["repeats"]
        assert sum(x["success_A"] == 0 for x in rows) == c["A_zero_success"]
        assert sum(x["success_B"] == 0 for x in rows) == c["B_zero_success"]
        for row in rows:
            assert sum(row["counts_A"]) == sum(row["counts_B"]) == c["G_each"]
        for name, row in c["methods"].items():
            values = [r["methods"][name] for r in rows]
            per_direction += len(values)
            for key in ("population_p_decrease", "B_raw_p_decrease"):
                assert math.isclose(np.mean([v[key] for v in values]), row[key]["mean"], abs_tol=1e-13)
            assert sum(v["B_cost_improvement"] is None for v in values) == c["B_zero_success"]
    candidate = read("candidate_replay_inventory")
    metadata = read("e001_replay_metadata")
    assert candidate["A"] == candidate["B"] == 96 and candidate["executed_models"] == 0
    assert candidate["maximum_total_sequence_tokens"] <= metadata["max_sequence_tokens_including_prefix"]
    assert metadata["rollouts"] == sum(metadata["finish_reason_counts"].values()) == 23040
    return {"status": "PASS", "exact_probability_models": sum("score" in x for x in exact.values()),
            "max_independent_energy_residual": algebra_error, "nested_dimensions": len(levels),
            "paired_samples": total, "per_direction_evaluations": per_direction,
            "frozen_replay_metadata_rows": metadata["rollouts"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.evidence), indent=2))
