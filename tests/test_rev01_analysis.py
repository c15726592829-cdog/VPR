from fractions import Fraction
from functools import partial
from math import comb
from unittest.mock import patch

import numpy as np
import pytest

from experiments.E001.analyze_results import analyze, analyze_prefix_pairs
from experiments.E001.estimate_frontier import estimate, evaluate_point
from experiments.E001.run_smoke_test import exercise
from vpr.frontier import SuccessCosts
from vpr.io import read_config
from vpr.statistics import clustered_summary, dual_batch_coverage


@pytest.fixture
def config():
    cfg = read_config("experiments/E001/config.yaml")
    cfg["analysis"] |= {"conditional_bootstrap_repetitions": 16, "clustered_bootstrap_repetitions": 16}
    return cfg


@pytest.mark.parametrize("p", [0., .05, .10, .20, .25, .30, .50, 1.])
def test_dual_batch_coverage_exact_binomial_sum(p):
    prob = Fraction(str(p))
    exact = sum(comb(32, k) * prob**k * (1 - prob)**(32-k) for k in range(8, 33))**2
    assert dual_batch_coverage(p, 32, 8) == pytest.approx(float(exact), abs=1e-14)
    assert dual_batch_coverage(0., 32, 0) == 1.


def test_b_frontier_optimizes_independently_and_keeps_fixed_tilt(config):
    a = [12, 15, 23, 25] * 3
    b = [9, 14, 21, 47] * 3
    stats = {"success_probability": .5, "gold_unparseable_count": 0}
    point = evaluate_point(config["analysis"], a, b, stats, stats, .1, np.random.default_rng(42))
    a_fit, fixed, independent = (point[key] for key in ("fit_A", "fixed_tilt_B", "independent_frontier_B"))
    assert fixed["frozen_u_A"] == a_fit["frozen_u"]
    assert fixed["kl_drift_B_minus_A"] != pytest.approx(0.)
    assert fixed["actual_conditional_kl_A"] == a_fit["applied_fit_kl"]
    assert fixed["gain_gap_B_minus_A"] == fixed["gain"] - fixed["gain_A_at_frozen_u"]
    assert "B_minimum_below_A_support" in point["notes"]
    assert independent["finite_tilt_u_B"] != pytest.approx(fixed["frozen_u_A"])
    assert independent["conditional_kl"] == pytest.approx(.1, abs=1e-12)
    assert independent["gain_gap_B_minus_A"] == independent["gain"] - a_fit["gain"]
    assert independent["relative_gain_gap_B_minus_A"] == independent["relative_gain"] - a_fit["relative_gain"]
    assert "validation_kl_drift" in point["quality"]["fixed_tilt"]["exclusion_reasons"]
    assert "validation_kl_drift" not in point["quality"]["independent_frontier"]["exclusion_reasons"]

    real_solve = SuccessCosts.solve

    def replace_only_b(support, budget):
        return real_solve(support, budget / 2 if support.cost.tolist() == b else budget)

    with patch.object(SuccessCosts, "solve", replace_only_b):
        changed = evaluate_point(config["analysis"], a, b, stats, stats, .1, np.random.default_rng(42))
    assert changed["independent_frontier_B"] != independent
    assert changed["fixed_tilt_B"] == fixed


def test_exact_saturation_on_b_with_different_minimum(config):
    stats = {"success_probability": .5, "gold_unparseable_count": 0}
    point = evaluate_point(config["analysis"], [10, 12] * 4, [4, 4, 7, 9] * 2, stats, stats, 4., np.random.default_rng(2))
    assert point["fit_A"]["status"] == point["independent_frontier_B"]["status"] == "saturated"
    assert point["independent_frontier_B"]["ess"] == pytest.approx(4.)
    assert point["independent_frontier_B"]["conditional_kl"] == pytest.approx(-np.log(.5))
    assert point["fixed_tilt_B"]["frozen_u_A"] == point["fit_A"]["frozen_u"]


def make_prefixes():
    return [
        {"dataset": "gsm8k", "question_id": "g", "prefix_id": f"P{i}", "prefix_token_ids": tokens}
        for i, tokens in enumerate(([1], [1, 2], None))
    ] + [
        {"dataset": "math", "question_id": "m", "prefix_id": f"P{i}", "prefix_token_ids": [1]}
        for i in range(3)
    ]


def make_rollouts():
    inventory = [
        ("g", "P0", 8, 8), ("g", "P1", 8, 7), ("m", "P0", 8, 0),
        ("m", "P1", 8, 1), ("m", "P2", 8, 8),
    ]
    seed = 0
    for qid, prefix, correct_a, correct_b in inventory:
        for batch, count in (("A", correct_a), ("B", correct_b)):
            n = 11 if (qid, prefix, batch) == ("g", "P1", "B") else 12
            for index in range(n):
                seed += 1
                yield {
                    "question_id": qid, "prefix_id": prefix, "batch_id": batch, "seed": seed,
                    "rollout_id": index, "generated_tokens": (20 + index) if index < count else 80,
                    "correct": index < count, "finish_reason": "eos",
                    "verification_status": "correct" if index < count else "incorrect",
                }


def test_all_planned_denominator_stratification_and_missing(config):
    config["generation"]["rollouts_per_batch"] = 12
    config["analysis"]["meaningful_relative_gain"] = .01
    inventory = list(make_rollouts())
    prefixes = make_prefixes()
    rows = list(estimate(config, prefixes, inventory))
    assert rows[1]["present"] and not rows[1]["fully_sampled"]
    assert rows[1]["frontier"][0]["fixed_tilt_B"] is None
    assert rows[3]["B"]["sample_count"] == 12 and rows[3]["B"]["correct_count"] == 0
    assert rows[3]["frontier"][0]["independent_frontier_B"] is None
    with pytest.raises(ValueError, match="Incomplete batch"):
        list(estimate(config, prefixes, inventory, require_complete=True))
    result = analyze(config, rows)["by_conditional_kl_nats"]["0.2"]["independent_frontier"]["coverage"]
    populations = result["populations"]
    assert [populations[key]["count"] for key in (
        "planned", "constructed", "fully_sampled", "frontier_estimable", "quality_pass", "meaningful_gain",
    )] == [6, 5, 4, 2, 2, 2]
    assert [result["observed_attainment"][key]["denominator"] for key in (
        "all_planned", "relative_gain_estimable", "quality_pass",
    )] == [6, 2, 2]
    assert result["unestimable_of_all_planned"]["count"] == 4
    assert result["strata"]["dataset"]["math"]["populations"]["planned"]["count"] == 3
    assert result["strata"]["success_probability_A"]["unavailable"]["populations"]["planned"]["count"] == 1
    assert result["strata"]["correct_count_B"]["<1"]["populations"]["planned"]["count"] == 1
    assert result["strata"]["ess_B"]["unavailable"]["populations"]["planned"]["count"] == 4
    assert result["strata"]["prefix_type"]["P2"]["populations"]["planned"]["count"] == 2
    assert result["selection_distributions"]["fully_sampled"]["B"]["success_probability"]["mean"] < (
        result["selection_distributions"]["quality_pass"]["B"]["success_probability"]["mean"]
    )
    causes = result["exclusion_reasons_of_all_planned"]
    assert {"not_constructed", "B_incomplete", "B_no_success", "B_one_success", "B_low_success_count"} <= causes.keys()


def pair_item(qid, pid, a_relative, b_relative, *, present=True):
    row = {"question_id": qid, "dataset": "gsm8k", "prefix_id": pid, "present": present,
           "fully_sampled": present, "prefix_tokens": 99, "remaining_budget": 512}
    result = {"fit_A": {"relative_gain": a_relative, "gain": 2 if pid == "P1" else 20},
              "independent_frontier_B": {"relative_gain": b_relative, "gain": 2 if pid == "P1" else 20},
              "fixed_tilt_B": {"relative_gain": 1.-b_relative, "gain": 1 if pid == "P1" else 10},
              "quality": {k: {"passed": present, "exclusion_reasons": []} for k in
                          ("fixed_tilt", "independent_frontier")}}
    return row, result


def test_prefix_pair_uses_relative_direction_and_records_ties_and_missing(config):
    entries = [
        pair_item("signal", "P1", .30, .25), pair_item("signal", "P2", .10, .05),
        pair_item("b_tie", "P1", .70, .25), pair_item("b_tie", "P2", .20, .25),
        pair_item("a_tie", "P1", .25, .50), pair_item("a_tie", "P2", .25, .30),
        pair_item("missing", "P1", .10, .10), pair_item("missing", "P2", .20, .20, present=False),
        pair_item("not_planned", "P1", .1, .1),
    ]
    summarize = partial(clustered_summary, repetitions=100, confidence=.95, rng=np.random.default_rng(42))
    primary = analyze_prefix_pairs(entries, config["analysis"], "independent_frontier", "relative_gain",
                                   summarize, require_quality=True)
    assert primary["valid_pairs"] == 2 and primary["A_tied_pairs"] == 1 and primary["B_tied_pairs"] == 1
    assert primary["B_direction_replication"]["proportion"] == .5
    assert primary["signed_B_paired_effect"]["point"] == pytest.approx(.10)
    assert primary["signed_B_paired_effect"]["ci"] is not None
    assert primary["missing_or_excluded_reasons"] == {"P2_not_constructed": 1, "P2_not_in_plan": 1}
    fixed = analyze_prefix_pairs(entries, config["analysis"], "fixed_tilt", "relative_gain",
                                 summarize, require_quality=True)
    tokens = analyze_prefix_pairs(entries, config["analysis"], "independent_frontier", "gain",
                                  summarize, require_quality=True)
    assert fixed["signed_B_paired_effect"]["point"] == pytest.approx(-.10)
    assert tokens["signed_B_paired_effect"]["point"] == -18


def test_synthetic_end_to_end_two_estimands(tmp_path):
    result = exercise(tmp_path)
    assert result["verified_rollouts"] == 432 and result["model_downloaded_or_loaded"] is False
    assert result["stress_verified_rollouts"] == 407
    assert set(result["estimands"]) == {"fixed_tilt", "independent_frontier"}
    for estimand in result["estimands"].values():
        assert estimand["full"]["populations"]["planned"]["count"] == 18
        assert estimand["stress"]["populations"]["planned"]["count"] == 18
        assert estimand["stress"]["populations"]["constructed"]["count"] == 17
        assert estimand["stress"]["populations"]["fully_sampled"]["count"] == 16
        effect = estimand["full_effect_and_prediction"]["frontier_estimable"]
        assert effect["prediction_tokens"]["errors"]["Exact-Empirical-Frontier"]["MAE"]["point"] is not None
        assert effect["prediction_relative"]["errors"]["Exact-Empirical-Frontier"]["MAE"]["point"] is not None
    assert result["calibration"]["annotation_status"] == "NOT_RUN"
