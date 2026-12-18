"""Frozen small fixtures. No observation of the new test outcomes."""
from collections import defaultdict
from itertools import product
import numpy as np
import pytest
from scipy.optimize import linprog

from research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01 import analysis, control, estimation, run
from research.S3_parameter_realizability.GEOMETRY_E002_CONSTRAINED01 import allocation
from research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.actor import histories


def toy():
    cells = list(product(range(-5, 5), (10, 40, 85), (1, 2)))
    tab = {x+t: (.4 if t[0] < x[2] else 0., .5+.2*t[1]+.1*t[2])
           for x in cells for t in histories(x[2])}
    return cells, tab


def test_stream_matches_previous_simulator_at_new_index():
    grid, tab = toy()
    parts, digest = estimation.draw_counts(grid, tab, 777, 4)
    former, sha = allocation.draw_counts(grid, tab, 1777, 4)
    assert digest == sha
    np.testing.assert_array_equal(parts.sum(0), former)
    assert np.all(parts.sum((2, 3)) == 512)
    assert not parts[:, ::2, :, 4:].any()


def test_frozen_safe_uses_identical_decisions():
    cells, tab = toy()
    fit, _ = estimation.draw_counts(cells, tab, 999, 4)
    cal, _ = estimation.draw_counts(cells, tab, 999, 5)
    models = estimation.train(cells, tab, fit)
    plan = control.proposals(cells, tab, models)
    decisions, log = control.select(cells, cal.sum(0), plan)
    original, table = allocation.select(cells, cal.sum(0), plan[0], models[0][0])
    assert decisions["SAFE"] == original["SAFE"]
    assert len(log) == 263
    assert [d["passes"] for d in log[:130]] == [d["safe_ok"] for d in table]
    assert [d["delta"] for d in log[:130]] == [d["delta"] for d in table]


def test_half_counts_must_validate():
    g, p = toy()
    hist, _ = estimation.draw_counts(g, p, 111, 4)
    hist[1, 0, 1, 0] += 1
    with pytest.raises(ValueError):
        estimation.train(g, p, hist)


def test_no_difference_in_route_gives_zero():
    g, pol = toy()
    pol = {k: (v[0], .25) for k, v in pol.items()}
    parts, _ = estimation.draw_counts(g, pol, 666, 4)
    kernels, routes = estimation.train(g, pol, parts)
    assert all(not m.predict(g, pol).any() for m in routes)
    assert all(not m.predict(g).any() for m in kernels)


@pytest.mark.parametrize("cap", [1, 2])
def test_minimum_matches_independent_occupancy_lp(cap):
    rng = np.random.default_rng(213)
    for _ in range(12):
        action = rng.random((1, 4))
        if cap == 1:
            action[0, 1:] = 0.
        base = control.occupancy(action)
        g, f = rng.normal(0., .1, (1, 4)), np.array([[.08, .02, .04, .02]])
        p, idx, optimum = control.optimize(base, g, f, cap)
        program = linprog([0, 0, 0, 0, -1], A_ub=[[*-g[0], 1], [*f[0], 1],
            [-1, 1, 0, 0, 0], [-1, 0, 1, 0, 0], [-1, 0, 0, 1, 0]],
            b_ub=[-base[0]@g[0], base[0]@f[0], 0, 0, 0],
            bounds=[(0, 1)] + [(0, cap-1)]*3 + [(None, None)])
        assert program.success and -program.fun == pytest.approx(optimum[0], abs=1e-10)
        assert (p[0, 1:] <= p[0, 0]).all()


def test_cap_one_optimal_and_empty_option():
    x = [(1, 10, 1)]
    m = np.full((3, 3), 1/3)
    auto = np.array([[.8, 0., 0., 0.]])
    keep, _, info = control.propose(x, auto, np.ones((3, 1, 4)), m)
    np.testing.assert_array_equal(keep, auto)
    assert info[0, 1] < 1e-12
    cut, _, _ = control.propose(x, auto, -np.ones((3, 1, 4)), m)
    assert not cut.any()


def test_veto_and_fractional_mixture():
    m = np.array([[.25, .5, .25]]*3)
    x, auto = [(1, 100, 2)], np.array([[1., 1., 0., 1.]])
    g = np.array([[[0., 0., .3, 0.]]]*3)
    g[2, 0, 2] = -.3
    guarded, single, info = control.propose(x, auto, g, m)
    np.testing.assert_array_equal(guarded, auto)
    assert info[0, -1] == 0 and info[0, -2] == 1
    assert 0 < single[0, 0] < 1 and single[0, 2] == pytest.approx(1.)
    assert info[0, 2] == pytest.approx(info[0, 5])


def test_guard_rejects_tiny_changes_and_invalid_cap():
    m = np.array([[.25, .5, .25]]*3)
    auto = np.array([[1e-6, 0., 0., 0.]])
    g = -np.ones((3, 1, 4))
    np.testing.assert_array_equal(control.propose([(1, 80, 1)], auto, g, m)[0], auto)
    with pytest.raises(ValueError):
        control.propose([(1, 80, 3)], auto, g, m)


def test_occupancy_invariant_on_unreached_history():
    a = np.array([[0., 1., 1., 1.]])
    assert not control.occupancy(a).any()


def test_fallback_never_counts_as_joint():
    old = np.ones((2, 4, 7))*.4
    same = np.ones((2, 4), bool)
    d = analysis.metrics(old, old, same, np.array([True, False]), 2)
    assert analysis.row(d[0])["joint"] == 0 and analysis.row(d[0])["fallback"] == 1
    assert analysis.row(d[1])["inactive"] == 1 and analysis.row(d[1])["fallback"] == 0
    with pytest.raises(ValueError):
        analysis.metrics(old, old, ~same, np.ones(2, bool), 2)


def test_harm_before_vs_after_pooling():
    before = np.full((2, 4, 7), .5)
    s = before.copy()
    s[0, :2, 0] = s[1, 2:, 0] = .4
    s[0, 2:, 0] = s[1, :2, 0] = .7
    metrics = analysis.metrics(before, s, np.zeros((2, 4), bool), np.zeros(2, bool), 2)
    assert analysis.row(metrics[0])["harm"] == .5
    grid = list(product((1, 3), (20,), (1, 2)))
    assert sum(d["harm"] for d in analysis.risks("x", "a", grid, before, s)) == 0


def test_both_gates_and_all_table_denominators():
    grid = list(product(range(-20, 20), [20, 60, 120, 40, 90], [1, 2]))
    scores = np.full((64, 6, 400, 7), .5)
    scores[:, 5, :, 0] += .01
    scores[:, 5, :, 1] -= .05
    acts = np.zeros((64, 6, 400, 4))
    acts[:, 5, :, 0] = .1
    tables = defaultdict(list)
    report = analysis.analyse(grid, scores, acts, [{}]*64, tables)
    assert report["H1"] == "SUPPORTED" and report["H2"] == report["overall"] == "NOT_MET"
    for table, data in tables.items():
        assert len(data) == run.COUNTS[table]
    assert analysis.verdict([True], [False]) == "INSUFFICIENT_EVIDENCE"


def test_majority_is_strict_at_boundary():
    def limits(value):
        return dict(mean=value, lo025=value, hi975=value, lo01=value, hi99=value)
    stats = {("ROBUST", "success_delta"): limits(0.), ("ROBUST", "fee_delta"): limits(-.001),
             ("ROBUST", "joint"): limits(.65), ("ROBUST-SAFE", "joint"): limits(.2)}
    for field in ("loss", "harm", "fallback"):
        stats["ROBUST-SAFE", field] = limits(-.05)
    damage = {"SAFE": 8, "ROBUST": 2}
    assert analysis.judge(stats, damage)["overall"] == "SUPPORTED"
    stats["ROBUST", "joint"]["lo01"] = .5
    assert analysis.judge(stats, damage)["overall"] == "INSUFFICIENT_EVIDENCE"
    assert analysis.judge(stats, {"SAFE": 2, "ROBUST": 2})["overall"] == "NOT_MET"


def test_dual_envelope_and_true_room():
    from research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01.verify import dual
    from research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01.diagnose import ideal_margin
    # The balance optimum mixes the two extreme outcomes.
    assert dual(np.array([[.08, 0.]]), np.array([[0., .24]]))[0] == pytest.approx(.06)
    cells = [(1, 40, 1), (2, 40, 2)]
    a = np.array([[1, 0., 0., 0.], [1., 1., 0., 1.]])
    fee = np.array([[.04, .01, .02, .01]]*2)
    g = np.array([[.08, 0., 0., 0.], [0., 0., .08, 0.]])
    m = ideal_margin(cells, a, g, fee)
    assert m[0] == pytest.approx(0.) and m[1] > .001


def test_no_artificial_second_outcomes_in_auditor():
    from research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01.verify import estimators
    g, pol = toy()
    tab = {(x, t, h, z): pol[x+(t, h, z)] for x in g for t, h, z in histories(x[2])}
    f = np.zeros((2, 60, 3, 8), dtype=int)
    f[:, :, :, 0] = [128, 256, 128]
    f[:, ::2, :, 2] = 77
    f[:, ::2, :, 0] -= 77
    _, y, _ = estimators(g, tab, f)(g, tab)
    assert not y[:, :, 1:].any()


def test_dual_catches_changed_proposal():
    from research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01.verify import inspect_local, Audit
    cells = [(1, 10, 1), (1, 10, 2)]
    predictions = np.ones((3, 2, 4))
    mass = np.full((3, 3), 1/3)
    plain = np.zeros((2, 4))
    _, _, info = control.propose(cells, plain, predictions, mass)
    rec = [dict(zip(run.LOCAL, values, strict=True)) for values in info]
    inspect_local(cells, plain, predictions, mass, rec, Audit())
    rec[0]["optimum"] = .1
    with pytest.raises(ValueError, match="dual bound"):
        inspect_local(cells, plain, predictions, mass, rec, Audit())


def test_calibration_gate_labels():
    from research.S3_parameter_realizability.GEOMETRY_E002_ROBUST01.diagnose import gate_reason
    rejected = dict(passes="0", fee_delta="-.01", delta="0.")
    assert gate_reason(rejected, 0) == "no_local_proposal"
    assert gate_reason(rejected, 1) == "margin"
    assert gate_reason(dict(rejected, delta="-.1"), 1) == "negative_gain"
