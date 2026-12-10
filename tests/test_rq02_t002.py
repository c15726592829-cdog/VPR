from fractions import Fraction
import itertools

import numpy as np
import pytest

from research.S2_finite_sampling.T002.methods import (
    choose, dkw_upper_bounds, normalize, sharp_coefficient, sharp_safe, sharp_support_bound,
)
from research.S2_finite_sampling.T002.private_packet import queue
from research.S2_finite_sampling.finite_tilt import tilt
from validation.RQ02_T001.review01_enumeration import enumerate_case


def test_support_envelope_attained_and_improves_popoviciu():
    for t in (.05, .4, 3., 8.):
        a = float(sharp_coefficient(t))
        low = (a - np.exp(-t)) / (1. - np.exp(-t))
        assert 0. < low < 1.
        value = tilt([0, 1], [low, 1. - low], t).kl[0]
        assert value == pytest.approx(sharp_support_bound(t), abs=1e-13)
        assert value <= t ** 2 / 8. + 1e-14
    assert sharp_support_bound(sharp_safe(.1, 8)) <= .1
    assert sharp_safe(0., 8) == 0.


def test_dkw_bounds_dominate_every_nearby_law_on_a_small_grid():
    x = np.array([0., .2, .7, 1.])
    p = np.array([[.15, .55, .2, .1], [0., 1., 0., 0.], [.5, 0., 0., .5]])
    ts = np.array([0., .1, .6, 1.5, 3., 8.])
    eps = np.array([.2, .12, .25])
    box, clipped = dkw_upper_bounds(x, p, ts, eps)
    for j in range(len(p)):
        for k1, k2, k3 in itertools.product(range(11), repeat=3):
            k4 = 10 - k1 - k2 - k3
            if k4 < 0:
                continue
            q = np.array([k1, k2, k3, k4], dtype=float) / 10
            if np.max(np.abs(np.cumsum(q) - np.cumsum(p[j]))) > eps[j] + 1e-14:
                continue
            truth = tilt(x, q, ts).kl
            assert np.all(truth <= clipped[j] + 1e-12)
            assert np.all(clipped[j] <= box[j] + 1e-12)


def test_cases_use_zero_fallback_and_stable_certificates():
    x = np.array([0., .4, 1.])
    masses = np.array([[0, 0, 0], [0, 1, 0], [0, 12, 0], [9, 0, 11]])
    options = dict(t_cap=8., t_grid_intervals=80, conservative_fraction=.5, bootstrap_repetitions=16)
    out = choose(x, masses, .1, .05, options, np.random.default_rng(42))
    assert all(v[0] == 0. for v in out.values())
    assert all(v[2] == 0. for name, v in out.items() if name in ("empirical_root", "influence_wald", "bootstrap"))
    assert np.all(out["dkw_clipped_joint"] >= out["dkw_moments"])
    assert np.all(out["dkw_moments"] >= out["sharp_support"])
    assert np.all(out["sharp_support"] >= out["popoviciu"])
    assert all(np.all(v == 0.) for v in choose(x, masses, 0., .05, options, np.random.default_rng(42)).values())
    single, mass = normalize(np.array([42]), np.array([[3]]), [42, 42])
    assert all(np.all(v == 0.) for v in choose(single, mass, .1, .05, options, np.random.default_rng(42)).values())
    with pytest.raises(ValueError, match="outside"):
        normalize(np.array([43]), np.array([[3]]), [42, 42])


def test_review01_binary_exact_rational_regression():
    result = enumerate_case()
    values = {k: Fraction(v["rational"]) for k, v in result["probabilities"].items()}
    assert result["joint_count_states"] == 81
    assert values == {
        "A_interior": Fraction(383808, 390625),
        "population_over_given_A_interior": Fraction(1432, 1999),
        "B_over_given_A_interior": Fraction(303973164, 780859375),
        "B_over_margin_given_A_interior": Fraction(119448684, 780859375),
    }


def test_private_packet_only_emits_blind_columns():
    entries = [{"review_id": "B1", "rollout_key": ["run", "math", "Q", "P0", "B", 1]}]
    inputs = [{"run_id": "run", "dataset": "math", "question_id": "Q", "prefix_id": "P0",
               "batch_id": "B", "rollout_id": 1, "correct": True,
               "assistant_context": {"assistant_full_text": "private content"}}]
    questions = [{"dataset": "math", "question_id": "Q", "question": "private question", "ground_truth": "gold"}]
    records = queue(entries, inputs, questions)
    assert set(records[0]) == {"review_id", "question", "assistant_response"}
    with pytest.raises(ValueError, match="Incomplete"):
        queue(entries, [], questions)
