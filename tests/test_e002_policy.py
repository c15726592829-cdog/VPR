"""Policy-only credit, causal support, exploration and exact value checks."""
import itertools
import numpy as np
import pytest

from research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.actor import (
    ascent,catalogue,forward,gradient,histories,initialize)
from research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.train import center,trajectory,sample
from research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.evaluate import evaluate,oracle,mask60,evaluate_all


def test_mask60_uses_actual_reference_price_for_every_state():
    grid = list(itertools.product([-9,3],[20,60,120],[1,2]))
    rows,x,_,_ = catalogue(grid)
    masked = mask60(rows,x)
    np.testing.assert_array_equal(masked[:,1],np.full(len(rows),-.2))
    np.testing.assert_array_equal(masked[:,[0,2,3,4,5]],x[:,[0,2,3,4,5]])
    with pytest.raises(KeyError):
        mask60(rows[:4],x[:4])


def test_mask60_matches_full_but_pays_real_price():
    cfg = dict(target=[-7,9],prices=[20,60,120],unseen_prices=[40,90],budgets=[1,2])
    _,_,values = evaluate_all(cfg,{("FULL",0,0):initialize(9)})
    full = {(r["i"],r["b"],r["mode"]):r for r in values if r["arm"]=="FULL" and r["l"]==60}
    for r in values:
        if r["arm"]=="MASK60":
            other = full[r["i"],r["b"],r["mode"]]
            for k in ("first","second","success","left"):
                assert r[k]==other[k]
            assert r["cost"]==pytest.approx(other["queries"]*r["l"]/1000)


def test_observation_and_cap():
    rows,x,gate,roots = catalogue([(4,20,1),(-6,120,2)])
    assert roots.tolist()==[0,4]
    assert np.allclose(x[4],[-.6,1,1,-1,0,0])
    assert rows[9]==(-6,120,2,2,-1,1)
    assert gate.sum()==5
    p,_ = forward(initialize(2),x,gate,.3)
    assert np.all(p[~gate,2]==0) and np.all(p[gate,2]>=.1)
    np.testing.assert_allclose(p.sum(1),1)
    assert np.all(sample(p,np.flatnonzero(~gate),np.nextafter(1.,0.))!=2)


def test_leave_one_out():
    values = np.arange(24,dtype=float)
    baseline = values-center(values)
    for i in range(len(values)):
        group = values[(i//12)*12:(i//12)*12+12]
        assert baseline[i]==pytest.approx(np.delete(group,i%12).mean())
    v = values.copy()
    v[12:] *= -100
    assert np.array_equal(center(v)[:12],center(values)[:12])


def test_no_future_and_total_cost():
    p = np.eye(3)[[2,1,2,0,0,0,1,0,0,0]]
    draws = np.array([[.15,.2,.7,.5,.1,.5],[.65,.1,.7,.5,.2,.5],[.8,.6,.7,.5,.6,.5]])
    args = p,np.zeros(3,int),np.array([[10]*3,[60]*3,[2]*3])
    rewards,wins,t,a,idx,owners = trajectory(*args,draws,False)
    assert t.tolist()==[2,2,1] and a.tolist()==[1,0,0]
    assert wins.tolist()==[1,1,1]
    np.testing.assert_allclose(rewards,[.88,.88,.94])
    assert idx.tolist()==[2,2,2,8,8,9,19,21]
    assert owners.tolist()==[0,1,2,0,1,2,0,1]
    draws[:,-1] = .85
    assert trajectory(*args,draws,True)[1].sum()==0
    assert np.array_equal(trajectory(*args,draws,True)[4],idx)


def test_only_observed_signal():
    p = np.eye(3)[[2,1,0,0]]
    d = np.array([[.1,.6,.5,.1,.1,.4],[.9,.98,.5,.1,.9,.4]])
    # Same negative hint for opposite hidden signs. Cap is one probe.
    u,y,t,a,*_ = trajectory(p,np.zeros(2,int),np.array([[10,10],[20,20],[1,1]]),d,False)
    assert a.tolist()==[1,1] and t.tolist()==[1,1]
    d[:,-1] = .70
    u,y,t,a,*_ = trajectory(p,np.zeros(2,int),np.array([[10,10],[20,20],[1,1]]),d,False)
    assert y.tolist()==[1,0] and a.tolist()==[1,1]


@pytest.mark.parametrize("linear,eps",itertools.product([True,False],[0.,.04,.3]))
def test_log_trajectory_derivative(linear,eps):
    _,x,may,_ = catalogue([(3,20,2),(-3,120,1)])
    theta = initialize(5,linear)
    p,cache = forward(theta,x,may,eps)
    weights = np.zeros_like(p)
    weights[[0,1,5],[2,2,1]] = .96
    weights[[10,12],[2,1]] = -.08
    weights[0,0] = 1.
    g = gradient(theta,x,cache,p,eps,weights)
    select = weights!=0
    def objective(params):
        p,_ = forward(params,x,may,eps)
        return np.log(p[select])@weights[select]
    rng = np.random.default_rng(30)
    for _ in range(4):
        v = [rng.normal(size=a.shape)/5 for a in theta]
        h = 1e-5
        plus,minus = [objective([a+sign*h*b for a,b in zip(theta,v)]) for sign in (1,-1)]
        assert (plus-minus)/(2*h)==pytest.approx(sum((a*b).sum() for a,b in zip(g,v)),abs=1e-8)
    old = objective(theta)
    ascent(theta,g,[(np.zeros_like(t),np.zeros_like(t)) for t in theta],1)
    assert objective(theta)>old


def test_trajectory_credit_matches_complete_enumeration():
    _,x,may,_ = catalogue([(7,60,2)])
    theta = initialize(6)
    eps = .18
    p,cache = forward(theta,x,may,eps)
    weights = np.zeros_like(p)
    def visit(z,h,prob,path,state,t):
        for a in np.flatnonzero(p[state]):
            next_path = path+[(state,a)]
            mass = prob*p[state,a]
            if a==2:
                visit(z,h,mass,next_path,(2+h if t==0 else 4+2*(h+1)+int(z>0)),t+1)
            else:
                score = .7+.189*(1-2*a)*z-.06*t
                for step in next_path:
                    weights[step] += mass*score
    for z in [-1,1]:
        for h,chance in [(0,.5),(z,.45),(-z,.05)]:
            visit(z,h,chance/2,[],0,0)
    grad = gradient(theta,x,cache,p,eps,weights)
    for j in range(3):
        old = theta[-1][j]
        values = []
        for sign in [1,-1]:
            theta[-1][j] = old+sign*1e-5
            values.append(evaluate(7,60,2,forward(theta,x,may,eps)[0])["net"])
        theta[-1][j] = old
        assert grad[-1][j]==pytest.approx((values[0]-values[1])/2e-5,abs=1e-8)


@pytest.mark.parametrize("i,l,b",[(9,20,1),(-5,60,2),(3,40,2),(1,120,2),(-9,120,2)])
def test_optimal_by_complete_policy_enumeration(i,l,b):
    # The last symbol gives the best possible response after two observations.
    # Enumerate all possible stop/probe actions up to that point.
    scores = []
    for acts in itertools.product(range(3 if b==2 else 2),repeat=3):
        tail = [int(i*v<0) for t,u,v in histories(b) if t==2]
        p = np.eye(3)[[2,*acts,*tail]]
        scores.append(evaluate(i,l,b,p)["net"])
    ref = oracle(i,l,b)
    assert max([.7]+scores)==pytest.approx(ref["opt"])
    assert ref["blind"]<=ref["depth"]<=ref["opt"]+1e-13


def test_fixed_and_reactive():
    ref = oracle(5,60,2)
    assert ref["opt"]==pytest.approx(.70+.9*.135-.09)
    assert ref["depth"]==pytest.approx(.70+.135-.12)
    assert ref["adaptive_room"]>0
    for a in (0,1):
        v = evaluate(-7,20,2,np.eye(3)[[a]*10])
        assert v["net"]==.7 and v["queries"]==0
