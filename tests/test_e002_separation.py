"""Small analytic controls for the SEPARATION01 estimators."""
from itertools import combinations
import numpy as np
import pytest
from research.S3_parameter_realizability.GEOMETRY_E002_SEPARATION01.energy import (
    covariance, decomposition, pooled, near, fit_energy, examples)
from research.S3_parameter_realizability.GEOMETRY_E002_SEPARATION01.sim import scenario, truth
from research.S3_parameter_realizability.GEOMETRY_E002_SEPARATION01.panel import component_rows, success
from research.S3_parameter_realizability.GEOMETRY_E002_SEPARATION01.predict import train, outcome, summarize


@pytest.mark.parametrize("case,expected",[
    ("null",(0,0,0,0)), ("shared",(4,0,0,4)), ("domain",(0,4,0,-4/7)),
    ("residual",(0,0,4,-4/7)), ("mixed",(4,4,4,4-8/7)),
    ("orthogonal",(.5,.5,3,0))])
def test_estimands(case,expected):
    result = truth(*scenario(case),16,False)
    assert tuple(result[k] for k in ("S","G","Q","P")) == pytest.approx(expected)
    assert result["E"] == pytest.approx(result["N"]+result["D"])


def test_duplicate_is_spurious_same_task_energy():
    t,r = scenario("duplicated")
    a,b = [truth(t,r,4,x) for x in (True,False)]
    assert a["D"] == pytest.approx(b["N"]) == pytest.approx(128/3)
    assert a["N"] == a["P"] == b["S"] == 0.
    assert a["S"] == pytest.approx(b["N"]/8)


def test_negative_terms_and_unequal_dataset_sizes():
    u = np.array([2.,1.,-3.])
    x = decomposition(-np.outer(u,u),u*u,np.array([0,1,1]))
    assert x["S"]==0 and x["D"]==pytest.approx(-14/3)
    assert x["G"]==pytest.approx(-2.) and x["N"]==pytest.approx(28/3)
    assert x["P"]==pytest.approx(7/3)


def test_support_center_sign():
    c = np.array([1.,2.,6.])
    z = np.column_stack([c,c[::-1]])
    assert covariance(c[:1],z[:1]) is None
    assert covariance(c[:0],z[:0]) is None
    np.testing.assert_allclose(covariance(c+10,z+20),-np.cov(np.column_stack([c,z]).T)[0,1:])
    assert covariance(c,z)[0]<0
    with pytest.raises(ValueError):
        fit_energy(1,0.,0.,0.)
    with pytest.raises(ValueError):
        pooled(c,z,2)
    with pytest.raises(ValueError):
        near(np.nan,0,"bad")


@pytest.mark.parametrize("n,k",[(4,2),(6,4),(7,3),(8,2),(9,4),(10,7)])
def test_average_over_all_allocations(n,k):
    rng = np.random.default_rng(13+n)
    z,c = rng.normal(size=(n,4)), rng.integers(1,1025,size=n)
    a,d,f = pooled(c,z,k)
    bag = []
    for ix in combinations(range(n),k):
        left = np.isin(np.arange(n),ix)
        u,v = (covariance(c[mask],z[mask]) for mask in (left,~left))
        bag.append([*u,*v,u@v,(u@u+v@v)/2])
    np.testing.assert_allclose(np.mean(bag,0),[*a,*a,d,f],atol=1e-9)
    assert sum(x["splits"] for x in examples())==162


def test_asymmetric_pair_credits_sum():
    ids = list("abc")
    rng = np.random.default_rng(8)
    stats = {i:(*rng.normal(size=(3,5)),0.,.5) for i in ids}
    detail,matrix = [],[]
    rows = component_rows({},ids,np.array([1,1,0]),stats,detail,matrix)
    assert len(detail)==6 and len(matrix)==18
    for row in rows:
        for key in "SGQHDNEP":
            assert np.mean([q[key] for q in detail if q["allocation"]==row["allocation"]])==pytest.approx(row[key])


def toy():
    rng = np.random.default_rng(33)
    return {i:dict(cost_tokens=rng.integers(1,200,(2,32)),score=rng.normal(size=(2,32,6)),
                   V0=np.ones((2,32))) for i in "abcd"}


def test_source_geometry_isolation_and_success():
    data = toy()
    domains = dict(a=0,b=0,c=1,d=1)
    def run():
        return train({k:v for k,v in data.items() if k!="d"},domains,1,"V0",6,"EQ",0)
    geo,good,domain,global0,same = run()
    assert set(good)==set("abc") and set(domain)=={"c"}
    data["d"]["score"] *= 1000
    data["d"]["cost_tokens"][:] = 0
    data["d"]["V0"][:] = 0
    after = run()
    assert np.array_equal(after[3],global0) and np.array_equal(after[4],same)
    data["a"]["V0"][0,9:] = 0
    assert len(success(data["a"],"V0",np.arange(8,32),6)[0][0])==1
    newer = run()
    assert "a" not in newer[1]
    assert np.array_equal(geo.K,newer[0].K)
    np.testing.assert_allclose(global0@geo.g,0,atol=1e-10)
    result = outcome(geo,global0[0],data["d"],"V0",1,6)
    assert result["status"]=="NO_TARGET" and result["J"] is None
    assert result["U"]==result["s"]==0 and result["k"]>0


def test_J_is_loss_contrast_and_no_silent_missing():
    x = toy()
    test = x.pop("d")
    geo,_,_,p,_ = train(x,dict(a=0,b=1,c=1),0,"V0",6,"RIDGE",2)
    u = geo.K@covariance(test["cost_tokens"][1],test["score"][1])
    r = outcome(geo,p[0],test,"V0",1,6)
    assert r["J"]==pytest.approx(u@geo.F@u-(u-p[0])@geo.F@(u-p[0]))
    assert r["C_kl"]==pytest.approx(.01)
    assert outcome(geo,None,test,"V0",1,6)["status"]=="NO_PREDICTOR"
    zero = outcome(geo,p[0]*0,test,"V0",1,6)
    assert zero["status"]=="ZERO_DIRECTION" and zero["J"]==0 and "T" not in zero
    items = [dict(fold=2,metric="RIDGE",label="V0",d=6,method="SELF",target="X00",**v)
             for v in [zero,r]]
    summary = summarize(dict(ten=[0]),items)[0]
    assert (summary["complete"],summary["planned"],summary["n_J"],summary["n_T"])==(0,2,2,1)
