"""Check risk evidence, including laws with mass between empirical support points."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.S2_finite_sampling.finite_tilt import tilt
from research.S2_finite_sampling.T002.methods import dkw_upper_bounds, sharp_support_bound


def verify(folder):
    rng = np.random.default_rng(2026121014)
    largest = {"dkw_moments": -np.inf, "dkw_clipped_joint": -np.inf, "sharp_support": -np.inf}
    parameters = np.linspace(0., 8., 81)
    for _ in range(2048):
        full = np.r_[0., np.sort(rng.uniform(size=19)), 1.]
        true_mass = rng.dirichlet(np.full(len(full), .5))
        sample = rng.multinomial(int(rng.choice([1, 4, 8, 32, 128])), true_mass)
        support = sample > 0
        support[[0, -1]] = True
        p = sample / sample.sum()
        epsilon = np.max(np.abs(np.cumsum(p) - np.cumsum(true_mass))) + 4e-15
        box, clipped = dkw_upper_bounds(full[support], p[None, support], parameters, np.array([epsilon]))
        true = tilt(full, true_mass, parameters).kl
        for method, ub in (("dkw_moments", box[0]), ("dkw_clipped_joint", clipped[0]),
                           ("sharp_support", sharp_support_bound(parameters))):
            largest[method] = max(largest[method], float(np.max((true - ub)[1:])))
    assert max(largest.values()) <= 1e-12

    r = json.loads((folder / "risk_control_summary.json").read_text(encoding="utf-8"))
    assert r["rollouts"] == 23040 and r["planned_prefixes"] == 90
    verified = 0
    for v in r["verifiers"].values():
        for g, rows in v["prefix_rows"].items():
            assert len(rows) == len({(s["question_id"], s["prefix_id"]) for s in rows}) == 90
            verified += len(rows)
            for method, agg in v["scales"][g]["cohorts"]["all_planned"].items():
                vals = [s["methods"][method] for s in rows if s["methods"][method]["B_KL"] is not None]
                assert len(vals) == agg["B_evaluable"]
                assert sum(z["B_KL"] > .1 + 1e-10 for z in vals) == agg["B_over_budget_count"]
                assert sum(z["B_KL"] > .125 + 1e-10 for z in vals) == agg["B_over_margin_count"]
    synthetic = json.loads((folder / "numerical_results.json").read_text(encoding="utf-8"))
    cases = synthetic["development"] + synthetic["evaluation"]
    rules = ("popoviciu", "sharp_support", "dkw_moments", "dkw_clipped_joint")
    for c in cases:
        assert all(c["methods"][name]["over_budget_count"] == 0 for name in rules)
        assert c["zero_success"] <= c["success_below_two"] <= c["repetitions"]
    exact = json.loads((folder / "exact_enumeration.json").read_text(encoding="utf-8"))
    source = Path(__file__).resolve().parents[1] / "RQ02_T001" / "review01_exact_enumeration.json"
    prior = json.loads(source.read_text(encoding="utf-8"))
    assert exact["REVIEW01"] == prior and len(exact["additional_grid"]) == 120
    return {
        "status": "PASS", "between_empirical_support_dkw_trials": 2048,
        "tested_positive_t_per_trial": 80, "rng_seed": 2026121014,
        "largest_true_minus_bound_nat": largest, "synthetic_total_all_denominators": sum(c["repetitions"] for c in cases),
        "E001_prefix_rows_verified": verified, "review01_reproduced": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.evidence), indent=2))
