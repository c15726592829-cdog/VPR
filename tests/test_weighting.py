from unittest.mock import patch

import numpy as np
import pytest
from scipy.special import rel_entr

from experiments.E001.estimate_frontier import evaluate_point, describe
from experiments.E001.generate_rollouts import generate_batch
from experiments.E001.run_smoke_test import SyntheticReference
from vpr.frontier import SuccessCosts
from vpr.io import read_config, seed_for


def config():
    return read_config("experiments/E001/config.yaml")


@pytest.mark.parametrize("p", [.2, .7, 1.])
def test_full_mass_and_conditional_kl_chain_rule(p):
    ref = SuccessCosts([1, 4, 9], [.2, .5, .3])
    u = .12
    tilted, conditional, _ = ref.tilt(u)
    q0 = np.r_[p * ref.q, (1-p) * np.array([.2, .8])]
    q_u = np.r_[p * tilted, q0[3:]]
    assert q_u[:3].sum() == pytest.approx(p, abs=1e-14)
    assert q_u[3:].tolist() == q0[3:].tolist()
    error = abs(rel_entr(q_u, q0).sum() - p * conditional)
    assert error < 1e-14
    print(f"p={p} full-path KL chain residual={error:.3e} (tol=1e-14)")


def test_no_success_no_zero_fill_and_one_success_flag():
    settings = config()["analysis"]
    empty_stats, _ = describe([], None, .95)
    missing = evaluate_point(settings, [], [2], empty_stats, empty_stats, .1, np.random.default_rng(42))
    assert missing["fit_A"] is None and missing["validation_B"] is None
    assert missing["flags"] == ["A_no_success", "B_one_success"]
    assert empty_stats["success_probability"] is None
    one, costs = describe([{
        "generated_tokens": 1, "correct": True, "finish_reason": "eos", "verification_status": "correct",
    }], 1, .95)
    assert costs == [1] and one["mean_success"] == 1
    assert one["variance_success"] is one["empirical_sample_min_gain"] is None


def test_independent_batch_validation_calls_optimizer_only_for_A():
    settings = config()["analysis"]
    settings["conditional_bootstrap_repetitions"] = 20
    a, b = [12, 15, 23, 25] * 3, [9, 14, 21, 47] * 3
    stats = {"success_probability": .5, "gold_unparseable_count": 0}
    real = SuccessCosts.solve
    fitted_on = []

    def spy(self, budget):
        fitted_on.append(self.cost.tolist())
        return real(self, budget)

    with patch.object(SuccessCosts, "solve", spy):
        point = evaluate_point(settings, a, b, stats, stats, .1, np.random.default_rng(42))
    assert fitted_on == [a]
    assert point["fit_A"]["frozen_u"] == point["validation_B"]["frozen_u"]
    expected = SuccessCosts(b).tilt(point["fit_A"]["frozen_u"])
    assert point["validation_B"]["conditional_kl"] == expected[1]
    assert point["validation_B"]["ess"] == pytest.approx(1 / (expected[0] @ expected[0]))
    assert point["validation_B"]["full_path_kl"] == expected[1] / 2
    assert "B_minimum_below_A_support" in point["notes"]


def test_reference_seed_and_A_B_seeds_are_disjoint_and_reproducible():
    cfg = config()
    prefix = dict(question_id="sample-1", prefix_id="P1", prefix_token_ids=[1, 2, 3],
                  ground_truth="7", dataset_revision="a"*40, dataset="gsm8k")
    a = list(generate_batch(cfg, "synthetic", prefix, "A", SyntheticReference()))
    b = list(generate_batch(cfg, "synthetic", prefix, "B", SyntheticReference()))
    assert len({r["seed"] for r in a + b}) == 64
    assert all(r["seed"] != seed_for(cfg["base_seed"], "reference", prefix["question_id"], 0) for r in a+b)
    assert a == list(generate_batch(cfg, "synthetic", prefix, "A", SyntheticReference()))
