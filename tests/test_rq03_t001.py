import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

from research.S3_parameter_realizability.T001.geometry import moments, project
from research.S3_parameter_realizability.T001.models import Model, autograd, compare_diff, make_nested
from research.S3_parameter_realizability.T001.experiments import multiple_prefix


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "research/S3_parameter_realizability/T001/design.json").read_text(encoding="utf-8"))


def model(name):
    return Model.from_dict(next(c for c in CONFIG["cases"] if c["name"] == name))


def fit(model, kind, **kwargs):
    m = model.moments()
    return project(model.q, m.score, m.f, m.g, kind=kind, **kwargs)


def test_exact_one_parameter_counterexample_and_AD():
    a = model("rq03_conflict")
    m = a.moments()
    d = autograd(a)
    np.testing.assert_allclose(a.q @ m.score, [0.], atol=1e-14)
    np.testing.assert_allclose([m.p, m.mu, m.F[0, 0], m.b[0], m.g[0], m.V], [.8, 2.5, 1.6, .6, -.4, .6])
    np.testing.assert_allclose([d["g"][0], -m.p * d["mu_grad"][0]], [m.g[0], m.b[0]], atol=1e-12)
    free = fit(a, "free")
    assert free.direction[0] == pytest.approx(.375)
    assert compare_diff(a, free.direction, 1e-4)["p_prime"] == pytest.approx(-.15, abs=1e-8)
    for kind in ("equal", "nondecreasing"):
        constrained = fit(a, kind)
        assert constrained.direction[0] == pytest.approx(0., abs=1e-14)
        assert constrained.L_repr == pytest.approx(.375)
        assert constrained.L_constraint == pytest.approx(.225)
        assert constrained.V_safe == pytest.approx(0., abs=1e-14)


def test_different_equality_and_one_sided_solutions_for_synergy():
    m = model("synergy")
    assert fit(m, "free").direction @ m.moments().g > 0.
    np.testing.assert_allclose(fit(m, "nondecreasing").direction, fit(m, "free").direction)
    assert fit(m, "equal").V_safe < fit(m, "nondecreasing").V_safe


def test_rank_deficient_metric_and_redundant_correctness_constraints():
    model_ = model("repeated_score")
    m = model_.moments()
    a = fit(model_, "equal")
    b = project(model_.q, m.score, m.f, np.column_stack([m.g, 2 * m.g, -m.g]), kind="equal")
    assert a.rank == b.rank == 2
    np.testing.assert_allclose(m.score @ a.direction, m.score @ b.direction, atol=1e-12)
    assert a.L_repr + a.L_constraint + a.V_safe == pytest.approx(m.V)


def test_damping_has_separate_objective_and_cost_identity():
    a = model("near_singular")
    m = a.moments()
    result = fit(a, "equal", damping=.03)
    assert result.L_repr is result.V_safe is None
    assert result.regularized_energy == pytest.approx(result.fisher_energy + .03 * (result.direction @ result.direction))
    assert result.alignment == pytest.approx(result.regularized_energy)
    assert abs(m.g @ result.direction) < 1e-12


def test_equal_at_reference_can_lose_correctness_at_finite_step():
    a = model("negative_finite_curvature")
    v = fit(a, "equal").direction
    m = a.moments()
    assert abs(m.g @ v) < 1e-14
    assert m.b @ v > 0.
    assert a.law(.1 * v) @ a.r < m.p


def test_nested_space_and_rank_zero_cases():
    spec = CONFIG["nested"]
    a = make_nested(spec, np.random.default_rng(spec["seed"]))
    for kind in ("equal", "nondecreasing"):
        scores = [fit(a.subset(d), kind).V_safe for d in spec["dimensions"]]
        assert np.min(np.diff(scores)) > -1e-12
    for name in ("constant_success_cost", "no_success"):
        assert fit(model(name), "equal").V_safe == 0.
    assert np.linalg.norm(model("all_success").moments().g) < 1e-12
    assert model("no_success").moments().mu is None


def test_multi_constraint_cone_matches_independent_quadratic_optimizer():
    analysis = multiple_prefix(CONFIG, project)
    spec = CONFIG["multi_prefix"]
    models = [Model.from_dict(row) for row in spec["cases"]]
    score = np.vstack([m.score() for m in models])
    q = np.concatenate([w * m.q for w, m in zip(spec["nu"], models, strict=True)])
    M = moments(q, np.concatenate([m.r for m in models]), np.concatenate([m.cost for m in models]), score)
    G = np.column_stack([m.moments().g for m in models])
    answer = minimize(lambda v: .5 * v @ M.F @ v - M.b @ v, np.zeros(2),
                      jac=lambda v: M.F @ v - M.b, constraints=[{"type": "ineq", "fun": lambda v: G.T @ v,
                                                               "jac": lambda v: G.T}],
                      method="SLSQP", options={"ftol": 1e-13})
    assert answer.success
    np.testing.assert_allclose(answer.x, analysis["methods"]["per_prefix_one_sided"]["direction"], atol=1e-6)
    assert analysis["methods"]["per_prefix_equal"]["V_safe"] < 1e-20
    assert analysis["pooled_mu"] != analysis["prefix_mean_mu"]


def test_existing_replay_token_inventory_is_integer_and_balanced():
    from research.S3_parameter_realizability.T001.candidate_replay import plan_replay

    candidate = plan_replay(CONFIG)
    assert candidate["A"] == candidate["B"] == 96
    assert candidate["teacher_forced_tokens_including_repeat_prefill"] > candidate["continuation_tokens"]
    assert candidate["maximum_total_sequence_tokens"] <= 1416
    assert candidate["executed_models"] == candidate["new_generation_required_for_fixed_path_score"] == 0
