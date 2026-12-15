"""Signal/noise controls and failure handling. No model or historical data."""
import numpy as np
import pytest

from research.S3_parameter_realizability.GEOMETRY_E002_SIGNAL01.common import check, stats
from research.S3_parameter_realizability.GEOMETRY_E002_SIGNAL01.synthetic import signs, exhaustive, simulate, truth
from research.S3_parameter_realizability.GEOMETRY_E002_SIGNAL01.real import (gradients, split, exchange, operator,
                                                inverse_map, quantities, measure)


def test_population():
    z=signs()
    assert np.array_equal(z.T@z,128*np.eye(65))
    assert np.all(z.sum(0)==0)
    b=-(z[:,:64].T@(128-2*z[:,0]+4*z[:,64]))/128
    assert np.array_equal(b,2*np.eye(64)[0])


def test_rational_covariance():
    x=exhaustive()
    assert x[2]["variance_trace"]=="40"
    assert x[4]["outcomes"]==4096


def test_cancel_and_null_distinct():
    x=truth([[2,4,.5],[-2,4,.5]],8,8)
    y=truth([[0,4,.5],[0,4,.5]],8,8)
    assert x["S"]==y["S"]==0 and x["N"]>0 and y["N"]>0
    assert x["diagonal"]==-x["off"]==2 and y["diagonal"]==0


def test_support_probability():
    p=truth([[2,4,.5],[2,4,.5]],2,8)
    assert p["valid_probability"]==pytest.approx(.25**4)
    assert p["S"]==4 and p["N"]==80


def test_nested_stream():
    q=dict(seed=112,reps=4,block=4,d=[1,2,3,4])
    x=[[2,4,.5],[0,4,.5]]
    a,b=next(simulate(q,0,16,x,signs()))
    m,v=next(simulate(q,0,16,x,signs()))
    assert np.array_equal(a,m) and np.array_equal(b,v)
    assert (np.diff(b[:,:,0],axis=1)>=0).all()
    assert np.allclose(b[:,:,0]+b[:,:,1],2*(b[:,:,2]+b[:,:,3]))


def test_unbiased_covariance_and_fixed_weights():
    z=np.array([[[[1.],[3.],[8.]]],[[[3.],[1.],[0.]]]])
    r=np.array([[[1.,1.,0.]],[[1.,1.,1.]]])
    c=np.array([[[10.,4.,30.]],[[4.,10.,14.]]])
    n,u=gradients(z,c,r)
    assert np.array_equal(n,[[2],[3]])
    assert u[0,0,0]==6
    assert u[1,0,0]==pytest.approx(-np.cov(z[1,0,:,0],c[1,0])[0,1])


@pytest.mark.parametrize("sign",[1,-1,0])
def test_signed_energy(sign):
    U=np.array([[[1.,2.]],[[sign,2*sign]]])
    q,D=quantities(U,np.eye(2))
    assert q["S"]==D.sum()==5*sign
    assert q["E"]==q["S"]+q["N"]
    if not sign:
        assert q["cosine"] is None


def test_exact_cancellation():
    U=np.array([[[1.],[-1.]],[[1.],[-1.]]])
    q,D=quantities(U,np.eye(1))
    assert q["S"]==0 and q["ratio"] is None
    assert q["diagonal"]==.5 and q["off"]==-.5


def test_metric_projection():
    z=np.random.default_rng(4).normal(size=(2,12,8,7))
    r=(z[...,0]>0).astype(float)
    H,_=inverse_map(z)
    K,active=operator(H,z,r,True)
    g=(r[...,None]*z).mean((0,1,2))
    F=z.reshape(-1,7).T@z.reshape(-1,7)/r.size
    assert active==1 and np.allclose(K@g,0)
    assert np.allclose(K@F@K,K)
    W,active=operator(H,z,0*r,True)
    assert active==0 and np.allclose(F@W,np.eye(7))


def test_rank_failure():
    with pytest.raises(ValueError):
        inverse_map(np.ones((12,16,5)))


def test_missed_support_not_zero():
    n=np.array([[2,1],[2,2]])
    rec=measure({},None,0,0,n,None,None,None,None,np.arange(2))
    assert rec["status"]=="NOT_ESTIMABLE" and "S" not in rec
    assert stats([])["mean"] is None


def test_disjoint_folds():
    seen=[]
    for f in range(4):
        c,t=split(f,24)
        assert not set(c)&set(t) and len(set(c)|set(t))==32
        assert np.array_equal(t[:8],split(f,8)[1])
        seen.extend(c)
    assert sorted(seen)==list(range(32))
    with pytest.raises(ValueError):
        split(4,24)


def test_pair_exchange_no_replacement():
    mask=np.random.default_rng(1).integers(2,size=(12,24))
    x=np.arange(2*12*24*2).reshape(2,12,24,2)
    assert np.array_equal(x,exchange(exchange(x,mask),mask))
    assert np.array_equal(x.sum(0),exchange(x,mask).sum(0))


def test_invalid_and_mismatch():
    for x in (float("inf"),float("nan"),1.):
        with pytest.raises(ValueError):
            check(x,0,"reject")
