"""Mechanism checks on artificial policies and out-of-study random streams only."""
import json
from pathlib import Path
import numpy as np
import pytest

from research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01 import system as s, learning as learn, analysis as a
from research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.actor import catalogue, forward, initialize

CFG = json.loads(Path(s.__file__).with_name("design.json").read_bytes())


def fake():
    x = s.cells(CFG, "source")
    t = [np.repeat(z[None], 9, 0) for z in initialize(79211)]
    law = s.empirical(x, s.draw(x, CFG, 701, 4)[0])
    return x, t, law


def test_masks_and_inputs_match_original_on_valid_nodes():
    x, t, law = fake()
    p, h = s.policy(t, x)
    _, design, may, _ = catalogue(x.tolist())
    valid = s.DEPTH <= x[:, 2:3]
    prior = forward([z[0] for z in t], design, may)[0]
    np.testing.assert_allclose(p[0][valid], prior, atol=1e-14)
    assert not p[..., 2][:, s.DEPTH >= x[:, 2:3]].any()
    assert not law.m[:, 4:][x[:, 2]==1].any()


def test_data_partitions_and_paired_streams():
    assert len(set(CFG["target"] + CFG["source"] + CFG["calibration"])) == 60
    grid = s.cells(CFG, "source")
    u, du = s.draw(grid, CFG, 701, 4)
    v, dv = s.draw(grid, CFG, 701, 5)
    assert du != dv and not np.array_equal(u, v)
    assert du == s.draw(grid, CFG, 701, 4)[1]
    assert not u[grid[:, 2] == 1, :, 1].any()


def test_hints_and_prices_known_strategies():
    x = np.array([[8., 20., 2.]])
    for mode, rel in [("main", .8), ("weak", .2)]:
        env = s.holdout(x, CFG["laws"][mode])
        p = np.zeros((3, 1, 10, 3))
        p[..., 0] = 1
        p[1:, :, 0] = [0, 0, 1]
        p[1, :, 1] = [0, 1, 0]
        p[2, :, 1:4] = [0, 0, 1]
        p[2, :, 4::2] = [0, 1, 0]
        results = s.score(p,env)[:, 0]
        np.testing.assert_allclose(results[:, 0], [.7, .7+.5*rel*.216, .916])
        np.testing.assert_allclose(results[:, 1], [0,.02,.04])
        np.testing.assert_allclose(results[:, 2], [0,1,2])


@pytest.mark.parametrize("error", ["mass","hidden","illegal","nan"])
def test_stop_on_bad_evidence(error):
    x,t,law = fake()
    c = s.draw(x, CFG, 701, 4)[0]
    p = s.policy(t,x)[0]
    with pytest.raises(ValueError):
        if error == "mass":
            c[0] *= 2
        elif error == "hidden":
            c[0] = c[0, :, ::-1].copy()
        elif error == "illegal":
            p[0, 0, 1] = [0, 0, 1]
        else:
            p[0, 0, 0, 1] = np.nan
        s.score(p,s.empirical(x,c))


def test_cfvo_analytic_mass_and_cost_zero_success_and_flat():
    q = np.array([[[.3, .4], [0, 0], [.25, 0]]])
    c = np.array([[.02,.12],[0,.2],[.02,.04]])
    t, lin, d = learn.tilt(q,c,10.)
    after = q*(1+10*t)
    np.testing.assert_allclose(after.sum(-1), q.sum(-1))
    assert (after*c).sum() < (q*c).sum() and d["zero"][0] == 1
    assert d["flat"][0]==2 and d["improved"][0]==1
    assert np.allclose((lin*q).sum(-1),0)
    assert abs(after[0,0,1]/after[0,0,0] - 4/(3*np.e)) < 1e-12


def test_visit_and_meta_ablations():
    x,t,law = fake()
    p,h = s.policy(t,x)
    base,extra,stat = learn.weights(p,law,10)
    for k in (2,7):
        assert np.array_equal(base[k],base[0])
    for k in (6,8):
        assert np.array_equal(base[k],base[5])
    assert np.array_equal(extra[2],extra[6]) and np.array_equal(extra[7],extra[8])
    assert not extra[[0,1,3,4,5]].any()
    assert not np.allclose(extra[2],extra[7])
    np.testing.assert_allclose(s.reach(p)[0,:,:,None]*base[5],base[0])
    assert not np.allclose(base[3],base[4]) and not np.allclose(base[4],base[5])


@pytest.mark.parametrize("k", [0,1,2,7])
def test_gradient_against_finite_difference_of_complete_trajectory(k):
    x,t,law = fake()
    p,h = s.policy(t,x)
    base,delta,_ = learn.weights(p,law,10)
    direct = learn.backprop(t,s.inputs(x),h,p,base+delta)
    mass = s.reach(p)*(p[..., :2]*law.y).sum(-1)
    exp,linear,_ = learn.tilt(mass,law.cost,10)
    coeff = {2:exp[k],7:linear[k]}.get(k,0.)
    rng = np.random.default_rng(829)
    change = [rng.normal(size=y.shape) for y in t]
    def value(scale):
        v = s.policy([a+scale*b for a,b in zip(t,change)],x)[0][k:k+1]
        results = s.score(v,law)
        bonus = (s.reach(v)*(v[..., :2]*law.y).sum(-1)*coeff).sum(-1)
        return (results[...,0]-(2 if k==1 else 1)*results[...,1]+bonus).mean()
    inner = sum((u[k]*v[k]).sum() for u,v in zip(direct,change))
    assert (value(1e-5)-value(-1e-5))/2e-5 == pytest.approx(inner, abs=1e-9)


def test_calibration_nochange_and_strict_threshold():
    grid,t,_ = fake()
    p = s.policy(t,grid)[0]
    tests = s.calibration(p,grid,s.draw(grid,CFG,701,5)[0],CFG["contrasts"])
    assert all(d == dict(ds=0,se=0,dc=0,accept=0) for d in tests.values())
    assert a.classify(0,0,0,0)=="NOT_MET"
    assert a.classify(0,-.01,-.01,-.01)=="INSUFFICIENT_EVIDENCE"
    assert a.classify(0,-.01,0,-.01)=="SUPPORTED"


def test_risk_before_pooling():
    y = np.broadcast_to([.6,.1,.2,.06,.1,.1],(2, 40, 6)).copy()
    z = y.copy()
    z[0,0,0] -= .1
    z[1,0,0] += .1
    d,m = a.risks(z,y)
    assert d["harm"][0] == .025 and np.allclose(m.mean(0),0)
    with pytest.raises(ValueError):
        a.analyse(CFG,{"main":z},{"main":np.zeros((40,3))},[])


def test_posthoc_projection_cannot_change_random_success_channel():
    from research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.diagnose import project
    from research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.verify import true_worlds
    p = np.zeros((1,1,10,3))
    p[:,:,:,:2] = .5
    p[:,:,0] = [.25,.25,.5]
    p[:,:,1] = [0,1,0]
    p[:,:,3] = [1,0,0]
    grid = np.array([[8.,60.,1.]])
    result = project(p,grid,list(true_worlds(grid,False)))
    assert result["kl_residual"][0]>0 and result["kl_check"][0]<1e-12
    assert result["ideal_dc"][0]<0 and result["projection_ds"][0]<0


def test_single_cost_has_no_variational_change():
    from research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.diagnose import project
    from research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.verify import true_worlds
    p = np.zeros((1,1,10,3))
    p[:,:,:,:2] = .5
    g = np.array([[5.,120.,2.]])
    result = project(p,g,list(true_worlds(g,False)))
    for name in ("ideal_dc","projection_ds","projection_dc","kl_residual"):
        assert abs(result[name][0])<1e-12


def test_resource_accounting_preserves_distinct_denominators():
    from research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.summarize import accounting
    d = accounting(6,[20,60,120],[1,2])
    assert d["terminal_labels"]==30
    assert [d[n]["queries"] for n in ("shared_prefix","per_stop_depth","separate_terminal_paths")]==[9,12,24]


def test_replay_fails_closed_on_incomplete_receipts(tmp_path):
    from research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.replay_check import verify
    (tmp_path/"receipt.json").write_text('{"clocks":{"exported":{}},"sha256":{}}', encoding="utf8")
    with pytest.raises(ValueError):
        verify([tmp_path,tmp_path])


def test_audit_rejects_count_tampering():
    from research.S3_parameter_realizability.GEOMETRY_E002_COMPARISON01.verify import worlds
    x = s.cells(CFG,"source")
    c,h = s.draw(x,CFG,701,4)
    c[0,0,0,0] += 1
    with pytest.raises(ValueError):
        worlds(x,701,4,c,h)
