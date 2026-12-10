import json
from pathlib import Path

import numpy as np
import pytest

from research.S2_finite_sampling import calibration, e001, h1_2, synthetic
from research.S2_finite_sampling.finite_tilt import finite_difference, solve, tilt


def test_influence_and_tilt_slope_match_finite_differences():
    cost = np.array([2., 7., 44., 210.])
    p = np.array([.02, .18, .55, .25])
    u = .015
    value = tilt(cost, p, u)
    np.testing.assert_allclose(value.influence[0], finite_difference(cost, p, u), atol=2e-9)
    assert abs(p @ value.influence[0]) < 1e-12
    slope = (tilt(cost, p, u + 1e-7).kl - tilt(cost, p, u - 1e-7).kl) / 2e-7
    np.testing.assert_allclose(slope, u * value.tilted_variance[0], rtol=1e-8)
    shifted = tilt(cost + 9000, p, u)
    np.testing.assert_allclose(shifted.kl, value.kl, atol=1e-12)
    np.testing.assert_allclose(shifted.influence, value.influence, atol=1e-12)


def test_interior_root_and_boundary_status():
    cost = np.array([1., 5.])
    mass = np.array([[0, 0], [1, 0], [0, 5], [99, 1], [0, 1], [2, 8]])
    roots, status, _ = solve(cost, mass, .1)
    assert status.tolist() == ["no_success", "one_success", "constant", "saturated", "one_success", "interior"]
    assert np.isnan(roots[:-1]).all()
    assert tilt(cost, mass[-1], roots[-1]).kl[0] == pytest.approx(.1, abs=1e-12)


def test_two_batch_population_and_B_errors_are_distinct():
    cost = np.array([10., 20., 60.])
    a, b = np.array([15, 20, 65]), np.array([30, 27, 43])
    u = solve(cost, a, .1)[0]
    k_a, k_b, k_p = (tilt(cost, weights, u).kl[0] for weights in (a, b, [.25, .25, .5]))
    assert k_a == pytest.approx(.1, abs=1e-12)
    assert abs(k_b - k_p) > 1e-4


def test_random_success_simulation_reproducible_and_keeps_missing_counts():
    settings = {"repetitions": 200, "confidence": .95, "excess_margin": .025}
    d = {"name": "d", "cost": [10, 25, 42], "probability": [.2, .5, .3]}

    def run():
        return synthetic.run_case(settings, d, .1, np.random.default_rng(21), np.random.default_rng(22),
                                  g=16, success=.15)

    observed = run()
    assert observed == run()
    assert observed["A_status"]["no_success"] > 0
    assert sum(observed["A_status"].values()) == 200
    assert observed["independent_B_KL_minus_target"]["n"] == observed["A_interior_with_nonempty_B"]


def test_text_free_calibration_and_blind_whitelist():
    audited = {
        "run_id": "r", "dataset": "math", "question_id": "q", "prefix_id": "P1", "batch_id": "A",
        "rollout_id": 9, "generated_tokens": 512, "V0_correct": "False", "V1_correct": "True",
        "V0_verification_status": "incorrect", "V1_verification_status": "correct", "finish_reason": "eos",
    }
    design = dict(seed=1, target=1, length_upper_bounds=[127, 511], min_per_nonempty_stratum=1)
    sample = calibration.sample([audited], design)
    assert sample["human_labels"] == "PENDING"
    entry = sample["sample"][0]
    assert entry["stratum"] == ("math", "V1_only", 2, False)
    private = audited | {"assistant_context": {"assistant_full_text": "A complete response."}}
    packet = calibration.materialize([entry], [private], [audited | {"question": "A question."}])
    assert set(packet[0]) == {"review_id", "question", "assistant_response"}
    with pytest.raises(ValueError, match="missing"):
        calibration.materialize([entry], [], [audited | {"question": "A question."}])


def test_h1_training_split_does_not_use_held_out_responses():
    x = np.arange(12., dtype=float).reshape(6, 2)
    y = np.arange(6., dtype=float)
    train, test = np.arange(6) < 4, np.arange(6) >= 4
    weights = np.ones(6)
    edited_y = y.copy()
    edited_y[test] = 1e6
    predict = h1_2.predict
    np.testing.assert_array_equal(predict(x, y, train, test, weights, 1.), predict(x, edited_y, train, test, weights, 1.))


def test_checked_in_e001_inventory_and_subsets():
    design = json.loads((Path(e001.__file__).parent / "design.json").read_text(encoding="utf-8"))
    plan, batches, rows, formal = e001.frozen_inputs(design)
    g = formal["generation"]["rollouts_per_batch"]
    assert len(rows) == sum(p["constructed"] for p in plan.values()) * 2 * g
    for records in batches.values():
        if records:
            assert [r["rollout_id"] for r in records[:16]] == list(range(16))
    assert e001.counts_and_fit([], "V0", .1)[0]["status"] == "no_success"


def test_quality_results_round_trip_to_strict_json():
    plan = {("math", "q", "P0"): {"constructed": True, "missing_reason": None}}
    rows = [{"V0_correct": "True", "V0_verification_status": "correct", "generated_tokens": x}
            for x in (12, 15, 30, 40)]
    grouped = {("math", "q", "P0", batch): rows for batch in ("A", "B")}
    options = {"kl_abs_tolerance": .02, "kl_relative_tolerance": .25, "min_success_per_batch": 2,
               "min_relative_ess": .5, "min_ess": 2}
    settings = {"g": [4], "delta": .1}
    output, _ = e001.observed(plan, grouped, {"analysis": options}, settings, "V0")
    result = output[4][("math", "q", "P0")]
    assert result["quality_fixed"] is True
    assert json.loads(json.dumps(result, allow_nan=False))["quality_fixed"] is True
