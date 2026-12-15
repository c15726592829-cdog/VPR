"""S3 E002 STABILITY01 contract tests. No model calls."""
import json
from pathlib import Path
import numpy as np
import pytest

from research.S3_parameter_realizability.GEOMETRY_E002_STABILITY01 import geometry as geo, study

cfg = json.loads(Path(geo.__file__).with_name("design.json").read_bytes())
q = cfg["real"]


@pytest.mark.parametrize("arm", q["arms"])
def test_coordinate_solution_and_signal_loss(arm):
    u = {"EQ":[1,5,0], "DIAG":[1,5,0], "CUT":[1,0,0],
         "RIDGE":[1/1.17, .2/.21, 0]}[arm]
    expected = np.array(u)*np.sqrt(.02/(u[0]**2+.04*u[1]**2))
    both = [r for r in geo.controls(cfg) if r["arm"] == arm]
    np.testing.assert_allclose(both[0]["v"], expected, atol=1e-14)
    assert both[1]["B_kl"] == pytest.approx(.01)
    assert both[0]["T"] == pytest.approx(expected[0]+.2*expected[1])


@pytest.mark.parametrize("arm", q["arms"])
def test_equality_and_raw_metric_not_regularized(arm):
    z = np.array([[4.,.1,1],[0,2,.5],[1.,3,0],[1.,0,0.]])
    F = z.T@z/len(z)
    g = np.array([1.,2,-1])
    a = np.array([-3.,.1,2.])
    op = geo.build(F, g, arm, q)
    v = geo.direction(op, a, q)
    assert g @ v == pytest.approx(0, abs=1e-12)
    assert (z@v)@(z@v)/8 == pytest.approx(.01)
    assert np.linalg.eigvalsh(op.K)[0] > -1e-12
    assert op.rank == (2 if arm == "CUT" else 3)


def test_missing_rank_and_wrong_arm_stop():
    with pytest.raises(ValueError, match="rank"):
        geo.build(np.diag([1.,0.]), np.zeros(2), "EQ", q)
    with pytest.raises(ValueError, match="unknown"):
        geo.build(np.eye(2), np.zeros(2), "TUNED", q)


def test_inactive_constraint_and_empty_direction():
    op = geo.build(np.diag([1.,.01]), np.array([0.,1]), "CUT", q)
    assert op.active == 0
    assert geo.direction(op, np.array([0.,1]), q) is None
    assert geo.cos_lr(None, np.ones(2), np.eye(2)) is None


def test_h2_requires_positive_and_no_harm():
    base = dict(status="OK", T=-4., D=.04, L=.01, T_star=-2, L_star=.005, W=2, B_all=3)
    for T, L, hit in [(-1,.01,0), (0,.009,0), (1,.0101,0), (1,.01,1)]:
        record = dict(base, T=T, D=.009, L=L)
        geo.compare(record, base)
        assert record["H1"] and record["H2"] == hit
    missing = dict(status="NOT_ESTIMABLE")
    geo.compare(missing, base)
    assert "H1" not in missing


def test_no_b_in_direction_and_posthoc_rescale():
    op = geo.build(np.eye(2), np.array([1.,0.]), "EQ", q)
    a = np.array([2.,3.])
    z = np.array([[[1.,2.],[1.,4.]]])
    out = [geo.measure(op,a,-a,z*s,np.array([[1,5]]),np.ones((1,2)),q,None) for s in [1,2]]
    np.testing.assert_array_equal(out[0][1],out[1][1])
    assert out[1][0]["B_kl"] == pytest.approx(out[0][0]["B_kl"]*4)
    assert out[0][0]["T_star"] == pytest.approx(out[1][0]["T_star"]*2)


def test_w_center_and_all_path_cost():
    dp, harm, cost, mass, kl = geo.local(np.ones(1),np.array([[[1.],[2.],[3.]]]),
        np.array([[9.,7.,2.]]), np.array([[1.,1.,0.]]))
    # The two successes have mean cost 8. Their centered decrease is -1*1 + 1*2.
    np.testing.assert_allclose([dp[0],harm[0],cost[0],mass[0],kl[0]], [1,0,7/3,1,7/3])


def test_negative_previous_support():
    row = dict(status="NOT_ESTIMABLE", unsupported="9.11")
    with pytest.raises(ValueError, match="support"):
        study.anchor(row, dict(row,unsupported="9"))


def test_reject_incomplete_masks():
    with pytest.raises(ValueError, match="allocation"):
        study.summarize([dict(rep=1,scope="TEN",fold=0,label="V0",d=64,arm="EQ")])


def test_nonfinite_is_not_missing():
    with pytest.raises(ValueError):
        study.finite([{"x":float("nan")}])
