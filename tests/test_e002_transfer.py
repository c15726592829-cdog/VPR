"""Synthetic checks. No model calls."""
from itertools import permutations, product
import numpy as np
import pytest

from research.S3_parameter_realizability.GEOMETRY_E002_TRANSFER01.transfer import (
    K, fit, whitening, permutation, swap, swap_mask, response, load_grid, check)
from research.S3_parameter_realizability.GEOMETRY_E002_TRANSFER01.run import summarize


def sample():
    rng=np.random.default_rng(303)
    z=rng.normal(size=(2,12,32,9))
    r=rng.integers(2,size=z.shape[:-1]).astype(float)
    c=rng.integers(1,401,size=r.shape).astype(float)
    return z,c,r


@pytest.mark.parametrize("mode",["D1","D3"])
def test_same_and_opposite_batch(mode):
    z,c,r=sample()
    z[1],c[1],r[1]=z[0],c[0],r[0]
    H=whitening(z[0])
    same,detail=fit(z,c,r,H,mode,True)
    assert same["cosine"]==pytest.approx(1)
    assert same["B_W"]==pytest.approx(same["A_W"])
    assert np.allclose(detail["T"],detail["T"].T)
    c[1]=401-c[0]
    opposite, rev=fit(z,c,r,H,mode,True)
    assert opposite["cosine"]==pytest.approx(-1)
    assert np.array_equal(detail["v"], rev["v"])
    assert opposite["angle_loss"]==pytest.approx(2*same["A_W"])
    assert np.allclose(detail["T"],-rev["T"])


def test_coordinate_change():
    z,c,r=sample()
    x=np.random.default_rng(144).normal(size=(9,9)) + np.eye(9)*3
    one,dt=fit(z,c,r,whitening(z[0]),"D3",True)
    two,du=fit(z@x,c,r,whitening(z[0]@x),"D3",True)
    assert np.allclose(dt["T"],du["T"])
    assert np.allclose(dt["v"],x@du["v"])
    assert abs(one["raw_cos"]-two["raw_cos"])>1e-5


def test_zero_and_single():
    z,c,r=sample()
    r[1,0]=0
    r[0,1]=0
    r[0,1,2]=1
    row,dt=fit(z,c,r,whitening(z[0]),"D3",True)
    assert np.all(dt["T"][:,0]==0) and np.all(dt["T"][1]==0)
    assert row["n_diag"]==10 and row["n_off"]==111
    r[1]=0
    assert fit(z,c,r,whitening(z[0]),"D3")[0]["status"]=="ZERO_SUCCESS"


def test_zero_direction_and_orthogonal():
    z,c,r=sample()
    c[1]=10
    row,_=fit(z,c,r,whitening(z[0]),"D3")
    assert row["cosine"] is None and row["B_W"]==0
    c[0]=10
    assert fit(z,c,r,whitening(z[0]),"D3")[0]["status"]=="ZERO_DIRECTION"


def test_oblique_equality_against_kkt():
    z,c,r=sample()
    _,dt=fit(z,c,r,whitening(z[0]),"D3",True)
    x=z[0].reshape(-1,9)
    F=x.T@x/len(x)
    g=x.T@r[0].ravel()/len(x)
    b=x.T@response(c[0],r[0]).ravel()/len(x)
    u=np.linalg.solve(np.block([[F,g[:,None]],[g[None,:],np.zeros((1,1))]]),np.r_[b,0])[:-1]
    assert np.allclose(dt["v"], K*u/np.sqrt(u@F@u))
    assert abs(g@dt["v"])<1e-10


@pytest.mark.parametrize("strata",[False,True])
def test_exact_permutation_moments(strata):
    c=np.array([[2.,5.,4.,7.,11.,3.]])
    t=np.array([[.1,.4,-.2,.3,-.9,.1]])
    r=np.array([[1.,1.,1.,1.,1.,0.]])
    dev=np.array([[0,0,1,1,1,0]])
    result=permutation(c,r,t,dev)["prefix_device" if strata else "prefix"]
    groups=([0,1],[2,3,4]) if strata else ([0,1,2,3,4],)
    possible=[]
    for order in product(*(permutations(g) for g in groups)):
        cc=c.copy()
        cc[0,:5]=c[0,np.concatenate(order)]
        possible.append((response(cc,r)*t).sum()/5)
    assert result["mean"]==pytest.approx(np.mean(possible))
    assert result["sd"]==pytest.approx(np.std(possible))


def test_mask_involution_and_order():
    z,c,r=sample()
    a=swap_mask(0)
    assert np.array_equal(a,swap_mask(0)) and not np.array_equal(a,swap_mask(1))
    for v in (z,c,r):
        assert np.array_equal(swap(swap(v,a),a),v)
        assert np.array_equal(swap(v,a).sum(0),v.sum(0))


def test_invalid_table_and_nonfinite():
    with pytest.raises(ValueError,match="missing"):
        load_grid([])
    with pytest.raises(ValueError):
        check(float("nan"),1.,"bad")
    with pytest.raises(ValueError):
        summarize([])
