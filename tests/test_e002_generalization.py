"""Source exclusion and mathematical controls for GENERALIZATION01."""
import numpy as np
import pytest
from research.S3_parameter_realizability.GEOMETRY_E002_GENERALIZATION01 import core as c, study
from research.S3_parameter_realizability.GEOMETRY_E002_GENERALIZATION01.analysis import summary, paired


def make_data(d=8):
    rng = np.random.default_rng(20261216)
    names = {f"X{k:02}":("gsm8k" if k<6 else "math") for k in range(12)}
    data = {i:c.Data(rng.normal(size=(2,32,d)),rng.integers(10,200,(2,32)).astype(float),
                     rng.integers(0,2,(2,32)).astype(float)) for i in names}
    return names,data


@pytest.mark.parametrize("mode,n",[("LOO",11),("SAME",5),("OTHER",6)])
@pytest.mark.parametrize("metric",["RIDGE","EQ"])
def test_holdout_never_enters_fit(mode,n,metric):
    names,data = make_data()
    x = "X08"
    def train(data):
        ids = c.targets(names,x,mode)
        assert x not in ids and len(ids)==n
        return c.fit({i:data[i] for i in ids},1,metric)
    a = train(data)
    data[x].z[:] = np.nan
    data[x].r[:] = 0.
    data[x].c[:] = 1e80
    b = train(dict(reversed(data.items())))
    assert a.train_digest==b.train_digest
    assert a.details==b.details
    np.testing.assert_array_equal(a.geo.g,b.geo.g)
    np.testing.assert_array_equal(a.geo.F,b.geo.F)
    for m in c.METHODS:
        assert a.directions[m][0]==b.directions[m][0]
        np.testing.assert_array_equal(a.directions[m][1],b.directions[m][1])


def test_domain_both_ways():
    names,_ = make_data()
    assert c.targets(names,"X00","OTHER")==c.targets(names,"X05","OTHER")
    assert set(c.targets(names,"X00","OTHER")).isdisjoint(c.targets(names,"X10","OTHER"))
    with pytest.raises(ValueError):
        c.targets(names,"X00","CHOOSE")


def test_separate_metric_and_gradients():
    _,d = make_data()
    for f in range(4):
        idx,j = c.split(f)
        assert len(idx)==8 and len(j)==24 and not set(idx)&set(j)
    g = c.fit(d,3,"EQ")
    for t in d.values():
        t.c[:,idx] += 10000.
    a = c.fit(d,3,"EQ")
    assert g.details==a.details
    for q in d.values():
        q.z[:,j] *= 3
    b = c.fit(d,3,"EQ")
    np.testing.assert_array_equal(a.geo.F,b.geo.F)
    assert a.train_digest != b.train_digest


def test_one_success_not_zero_gradient():
    _,d = make_data()
    t = d["X01"]
    t.r[:]=0
    t.r[0,0]=1
    grad = c.signals(t,np.arange(32))
    assert grad==[(1,None),(0,None)]
    x = c.readings(t,[np.ones(8)]*2,grad)
    assert x["sign"]=="NOT_ESTIMABLE" and x["T"] is None and np.isfinite(x["U"])
    assert x["s_B"]==0 and x["k"]>0


def test_missing_training_support_no_substitution():
    _,d = make_data()
    for q in d.values():
        q.r[:]=0
    fit = c.fit(d,1,"RIDGE")
    assert all(item==("NO_SUPPORT",None) for item in fit.directions.values())


def test_single_usable_source():
    g = c.Geometry(np.eye(2),np.eye(2),np.zeros(2),1,0)
    d,weights = c.extract({1:(np.ones(2),np.ones(2))},g)
    assert d["SHARED"]==("NO_WEIGHT",None) and weights[1]["h"] is None
    assert d["REPEAT"][0]=="OK"


def test_opposite_large_source_and_flip():
    a,b,opp,rev = study.controls()
    assert a["values"]["MEAN"]==pytest.approx(-np.sqrt(.02))
    assert a["values"]["SHARED"]==pytest.approx(np.sqrt(.02))
    assert b["weights"][1]["REPEAT"]==0
    assert opp["states"]["MEAN"]=="ZERO_DIRECTION"
    assert opp["states"]["SHARED"]=="NO_WEIGHT"
    assert rev["values"]["SHARED"] < 0
    assert a["weights"]==rev["weights"]


@pytest.mark.parametrize("method",["EQ","RIDGE"])
def test_matched_training_scale(method):
    _,d = make_data()
    g = c.fit(d,2,method)
    for status,v in g.directions.values():
        if status=="OK":
            assert g.geo.g@v==pytest.approx(0., abs=1e-10)
            assert v@g.geo.F@v/2==pytest.approx(.01)


def test_rank_and_nonfinite_guard(tmp_path):
    with pytest.raises(ValueError):
        c.geometry(np.ones((10,3)),np.ones(10),"RIDGE")
    with pytest.raises(ValueError):
        study.write(tmp_path/"bad.csv",[{"v":float("nan")}])


def test_controlled_self_and_cross_evaluation():
    names,data = make_data()
    q = data.pop("X07")
    ft = c.fit(data,0,"RIDGE")
    grads = c.signals(q,np.arange(32))
    pairs = list(c.pairwise(ft,"X07",q,grads,names))
    assert [sum(p["relation"]==k for p in pairs) for k in ("SELF","WITHIN","CROSS")]==[1,5,6]
    v = c.normalize(ft.geo.K@grads[0][1],ft.geo)
    assert pairs[7]["T_B"]==pytest.approx(grads[1][1]@v)


def test_complete_target_must_not_drop_abstentions():
    a = dict(state="OK",T=1.,Tstar=1.,L=.1,U=0.,k=.01,s=-.1,D=0.,sign="BOTH_POS")
    b = dict(state="NO_WEIGHT",sign="NO_DIRECTION")
    x = summary([a,b])
    assert x["T"]==1. and x["complete_T"] is None and x["directions"]==1
    assert paired([a,b],[a,a],"foo")["n_vs_foo"]==1
