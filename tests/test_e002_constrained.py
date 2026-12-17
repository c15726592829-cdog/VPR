"""Small analytic cases. These tests do not train actors or select on study items."""
from itertools import product
import numpy as np
import pytest
from research.S3_parameter_realizability.GEOMETRY_E002_CONSTRAINED01 import allocation as a
from research.S3_parameter_realizability.GEOMETRY_E002_CONSTRAINED01 import evaluate as e
from research.S3_parameter_realizability.GEOMETRY_E002_CONSTRAINED01.analysis import verdict
from research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.actor import histories


def toy():
    cells = list(product(range(11, 21), (10, 50, 110), (1, 2)))
    hist = np.zeros((60, 3, 8), dtype=np.int64)
    hist[:, :, 0] = [256, 512, 256]
    return cells, hist


def test_empty_stratum_stops_before_averaging():
    from research.S3_parameter_realizability.GEOMETRY_E002_CONSTRAINED01.analysis import strata
    with pytest.raises(ValueError, match="empty stratum"):
        strata("fixture", [(6, 10, 1), (7, 10, 2)], np.ones((1, 7, 2, 7)))


def test_no_changes_no_claim():
    assert verdict(0., 0., 0., 0.) == "NOT_MET"
    assert verdict(-1e-15, -1., -.01, -.5) == "NOT_MET"
    assert verdict(0., -1., 0., -.5) == "SUPPORTED"
    assert verdict(.01, -1., .001, 0.) == "INSUFFICIENT_EVIDENCE"


def test_policy_ties_and_future_option():
    cells = [(1, 125, 2), (1, 125, 1)]
    policy = a.rules(cells, np.array([[.125, .125, .375, 0]]*2),
                     np.array([.25, .5, .25]), np.array([8, 129]))
    np.testing.assert_array_equal(policy[0], [[1, 0, 1, 0], [0, 0, 0, 0]])
    assert not policy[1].any()


def test_cost_must_drop_and_choose_first_tie():
    d, s, c = np.zeros((3, 130))
    assert a.choose(d, s, c, 0.) == -1
    c[[3, 4, 5]] = -.01
    s[3] = .02
    assert a.choose(d, s, c, 0.) == 3
    assert a.choose(d, s, c, 1.645) == 4
    c[4:] = .1
    assert a.choose(d, s, c, 1.645) == -1
    d[0] = np.nan
    with pytest.raises(ValueError):
        a.choose(d, s, c, 0.)


def test_paired_se_and_fee():
    cells, hist = toy()
    hist[1, 1, 0] = 0
    hist[1, 1, 4] = 512
    cand = np.zeros((130, 60, 4))
    cand[0, 1] = [1., 0., 1., 0.]
    diff, se, fee = a.calibration(cells, hist, np.zeros((60, 4)), cand)
    assert diff[0] == pytest.approx(.5/60)
    assert se[0] == pytest.approx(.5/np.sqrt(1023)/60)
    assert fee[0] == pytest.approx(.015/60)
    assert not diff[1:].any()


def test_zero_gains_and_forbidden_outcomes():
    cells, hist = toy()
    m = a.learn(cells, hist)
    assert not m.predict(cells).any()
    hist[0, 0, 0] -= 1
    hist[0, 0, 4] += 1
    with pytest.raises(ValueError, match="impossible"):
        a.learn(cells, hist)


def test_same_route_same_uniform():
    cells, _ = toy()
    pol = {x+t: (0., .4) for x in cells for t in histories(x[2])}
    hist, digest = a.draw_counts(cells, pol, 999, 4)
    assert not hist[::2, :, [1, 2]].any()
    assert not hist[1::2, :, 1:7].any()
    assert a.draw_counts(cells, pol, 999, 5)[1] != digest


def test_score_includes_failure_cost():
    cells = [(1, 50, 2), (1, 50, 1)]
    y = np.array([[[.4, .8]]*3, [[.4, 0.]]*3])
    v = e.score(cells, y, np.array([[1, 0, 1, 0], [0, 0, 0, 0]]))
    np.testing.assert_allclose(v[0], [.6, .075, 1.5, 1, .5, .05, .525])
    np.testing.assert_allclose(v[1], [.7, 0, 0, 0, 0, 0, .7])
    with pytest.raises(ValueError):
        e.score(cells, y, np.ones((2, 4)))


def test_matched_resource_uses_joint_probability():
    cells = [(1, 20, 2), (-1, 20, 2), (-1, 20, 1)]
    pooled, flat = e.paired_controls(cells, np.array([[1., 0, 1, 0], [0., 1, 1, 1], [0., 0, 0, 0]]))
    np.testing.assert_allclose(pooled[0], [.5, .5, .5, .5])
    np.testing.assert_allclose(flat[0], [1., .5, .5, .5])
    assert not pooled[2].any()


def test_mixed_oracle_segment_and_infeasible_target():
    cells = [(1, 20, 1), (2, 50, 1)]
    y = np.array([[[.8, 0.]]*3, [[.8, 0.]]*3])
    assert e.floor(cells, y, .72) == pytest.approx(.004)
    assert e.floor(cells, y, .775) == pytest.approx(.0225)
    assert e.floor(cells, y, .68) == 0.
    with pytest.raises(ValueError):
        e.floor(cells, y, .9)


def test_no_counterfactual_signal_leaks_to_root():
    cells = [(2, 50, 2)]
    pol = {cells[0]+t: (0., float(t[-1] == 1)) for t in histories(2)}
    cond = e.answers(cells, pol)
    np.testing.assert_allclose(cond[0, :, 1], .754)
    assert e.score(cells, cond, np.zeros((1, 4)))[0, 0] == .7
