"""Recompute selected witnesses and B metrics from the immutable rollout audit."""

import argparse
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from research.S2_finite_sampling.e001 import frozen_inputs, key, BATCHES, grand_mean
from research.S2_finite_sampling.T003.bands import dkw_band, dkw_width, empirical, rank_band
from research.S2_finite_sampling.T003.dual import lower_certificate
from research.S2_finite_sampling.T003.experiments import T001_DESIGN


ROOT = Path(__file__).resolve().parents[2]


def verify(folder):
    design = json.loads((ROOT / "research/S2_finite_sampling/T003/design.json").read_text(encoding="utf-8"))
    s = design["method"]
    delta, alpha = Fraction(s["delta"]), Fraction(s["alpha"])
    q_knots = tuple(map(Fraction, s["rank_knots"]))
    bounds = design["e001"]["bounds"]
    plan, groups, rows, _ = frozen_inputs(json.loads(T001_DESIGN.read_text(encoding="utf-8")))
    ef = json.loads((folder / "dual_certificate_summary.json").read_text(encoding="utf-8"))
    assert len(rows) == ef["rollouts"] and len(plan) == ef["planned_prefixes"]
    counts = {"witnesses": 0, "prefix_rows": 0, "B_outcomes": 0}
    residual = 0.
    for label, info in ef["verifiers"].items():
        for g, records in info["rows"].items():
            counts["prefix_rows"] += len(records)
            assert {key(r) for r in records} == set(plan) and len(records) == len(plan)
            for row in records:
                raw_a, raw_b = ([r["generated_tokens"] for r in groups[(*key(row), b)][:int(g)]
                                 if r[label + "_correct"] == "True"] for b in BATCHES)
                assert row["A_success"] == len(raw_a) and row["B_success"] == len(raw_b)
                values, freq = np.unique(raw_a, return_counts=True)
                a, cumulative = empirical(values, freq, bounds)
                n = len(raw_a)
                if n:
                    outer = dkw_band(a, cumulative, dkw_width(n, alpha)[1])
                    alternative = rank_band(a, cumulative, q_knots, alpha)
                for name, decision in row["certificates"].items():
                    if name not in ("dkw_grid", "dkw", "rank"):
                        continue
                    counts["witnesses"] += 1
                    if n:
                        j = lower_certificate(decision["t"], delta, decision["k"], alternative if name == "rank" else outer)
                        assert j == Decimal(decision["J_lower"])
                        assert j >= 0 and Decimal(decision["J_upper"]) >= j
                    else:
                        assert decision["t"] == 0.
                for name, method in row["methods"].items():
                    if len(raw_b) < 2:
                        assert method["B_KL"] is None
                        continue
                    counts["B_outcomes"] += 1
                    v = np.asarray(raw_b, dtype=float)
                    log_weights = -method["t"] * (v - v.min()) / (bounds[1] - bounds[0])
                    mass = np.exp(log_weights)
                    mass /= mass.sum()
                    kl = float(mass @ np.log(mass * len(v)))
                    gain = float(v.mean() - mass @ v)
                    residual = max(residual, abs(kl - method["B_KL"]), abs(gain - method["B_gain"]))
            for name, summary in info["scales"][g]["cohorts"]["all_planned"].items():
                available = [row | row["methods"][name] for row in records if row["methods"][name]["B_KL"] is not None]
                assert len(available) == summary["B_evaluable"]
                assert sum(row["B_KL"] > float(delta) + s["risk_tolerance"] for row in available) == summary["B_over_budget"]
                assert abs(grand_mean(available, "B_gain") - summary["B_gain_question_mean"]) <= 1e-11
    assert residual < 1e-8
    sy = json.loads((folder / "risk_utility_summary.json").read_text(encoding="utf-8"))["cells"]
    for cell in sy:
        for name in ("dkw_grid", "dkw", "rank"):
            assert cell["methods"][name]["negative_witness_count"] == 0
    n = json.loads((folder / "numerical_results.json").read_text(encoding="utf-8"))["primal_crosschecks"]
    assert all(r["optimizer_converged"] and abs(r["transport_minus_dual"]) < 1e-8 for r in n)
    return {"status": "PASS", **counts, "max_reconciled_B_difference": residual,
            "synthetic_repeats": sum(cell["n"] for cell in sy), "primal_crosschecks": len(n)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.evidence), indent=2))
