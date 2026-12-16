"""Exact controls for the small conditional route simulator."""
from fractions import Fraction
import json
from pathlib import Path
import numpy as np
import pytest

from research.S3_parameter_realizability.GEOMETRY_E002_CONDITIONAL01.policy import (
    UNIT,choose,context,decide,learn,plans,quantize)
from research.S3_parameter_realizability.GEOMETRY_E002_CONDITIONAL01.system import (
    Case,blind_mix,cases,oracle,score,truth)
from research.S3_parameter_realizability.GEOMETRY_E002_CONDITIONAL01.statistics import contrasts

CFG = json.loads(Path("research/S3_parameter_realizability/GEOMETRY_E002_CONDITIONAL01/design.json").read_bytes())
COEFF = CFG["truth_coefficients_i_s_is"]


def test_support_and_denominators():
    qs = list(cases(CFG))
    assert not set(CFG["source"])&set(CFG["target"])
    assert len(set(qs))==len(qs)==90
    assert sum(q.group=="C3" for q in qs)==60
    assert [len(plans(2,c)) for c in [0,1]]==[16,25]
    assert len(plans(2,0,True))==4


@pytest.mark.parametrize("name,i,states,rho,cap,winner",[
    ("C1",-3,(-1,),795,0,"L"),("C2",-3,(1,),800,0,"R"),
    ("C2",3,(1,),800,0,"L"),("C3",9,(1,),740,1,"D"),
    ("C3",9,(1,),850,1,"L"),("C3",9,(1,),950,1,"V"),
    ("C3",9,(1,),950,0,"H"),("C4",1,(-1,1),800,0,"RL"),
    ("C4",9,(-1,1),800,0,"RD"),("C4",-9,(-1,1),800,0,"LD")])
def test_oracle_controls(name,i,states,rho,cap,winner):
    case = Case(name,i,states,rho,cap)
    p = truth(np.array([[i,s] for s in states]),COEFF)
    row = oracle(case,p)
    assert row["oracle"]==winner
    dec = choose(quantize(p[None]/1000),rho,cap)
    result, = score(case,p,row["min_cost"],"FULL",4,dec)
    assert result["route"]==winner and result["hit"]==1 and result["fallback"]==0


def test_blind_randomization_and_dynamic_advantage():
    case = Case("C4",1,(-1,1),800,0)
    p = truth(np.array([[1,-1],[1,1]]),COEFF)
    assert blind_mix(p,800,0)==Fraction(43,20)
    r = oracle(case,p)
    assert r["blind_cost"]==5 and r["min_cost"]==2
    assert Fraction(r["blind_mix_cost"])>r["min_cost"]


def test_ties_boundaries_and_fallback():
    p = quantize(np.array([[[.7,.8,.8,.98,.99]]]))
    assert choose(p,700,0)[0].item()==0
    assert choose(p,800,1)[0].item()==1
    p[0,0,2] += 1
    assert choose(p,800,1)[0].item()==2
    assert choose(p,801,1)[0].item()==3
    assert choose(p,801,0)[0].item()==4
    action,flag,y = choose(p,999,1)
    assert action.item()==4 and flag.item() and y.item()==99_000_000


def test_score_marks_low_cost_failure():
    c = Case("C2",-3,(1,),800,0)
    p = np.array([[751,742,838,965,990]])
    result, = score(c,p,2,"D",4,(np.array([[0]]),[False],[None]))
    assert (result["hit"],result["feasible"],result["gap"])==(0,0,-1)
    with pytest.raises(ValueError,match="tool violation"):
        list(score(c,p,2,"V",4,(np.array([[3]]),[False],[None])))


def test_hiding_state_cannot_switch_and_flip_preserves_outcomes():
    u = quantize(np.array([[[.65,.6,.95,.96,.99],[.65,.95,.6,.96,.99]]]))
    scores = {"FULL":u,"STATIC":u}
    # 0.65 and 0.95 meet the mean floor exactly. One direct answer is cheaper.
    assert decide(scores,"FULL",800,0,20)[0].tolist()==[[0,1]]
    u[:,:,0] = 64_000_000
    assert decide(scores,"FULL",800,0,20)[0].tolist()==[[2,1]]
    assert decide(scores,"STATIC",800,0,20)[0].tolist()==[[4,4]]
    assert decide(scores,"FLIP",800,0,20)[0].tolist()==[[1,2]]


def test_fixed_and_pad_change_requirements_only():
    p = {"FULL":quantize(np.array([[[.75,.81,.62,.965,.99]]]))}
    assert decide(p,"FIXED",950,1,20)[0].item()==1
    assert decide(p,"FULL",950,1,20)[0].item()==3
    assert decide(p,"PAD",950,1,20)[0].item()==4


def test_noise_free_learned_interaction_and_target_isolation():
    source = context(CFG["source"])
    # Small analytic checks only. Fit to known rates for a unit test, never in the trial.
    rates = truth(source,COEFF)/1000
    estimate = learn(source,rates,CFG["features"],.4,.05)
    queries = np.array([[3,-1],[-3,1],[9,1]])
    a = estimate(queries)
    expected = truth(queries,COEFF)*100000
    np.testing.assert_array_equal(a["FULL"],expected)
    assert np.all(a["ADD"][:,1:3]==79000000)
    rates[:] = 0
    for k,p in estimate(queries[::-1]).items():
        np.testing.assert_array_equal(p,a[k][::-1])


def test_invalid_and_clipping():
    with pytest.raises(ValueError):
        quantize(np.array([np.nan]))
    with pytest.raises(ValueError):
        choose(np.array([[[-1,0,0,0,0]]]),800,0)
    assert quantize(np.array([-5,7,.5])).tolist()==[0,UNIT,UNIT//2]
    with pytest.raises(ValueError,match="source rank"):
        learn(np.zeros((20,2)),np.ones((20,5)),CFG["features"],.4,.05)


def test_paired_interval_and_null():
    values = {(m,c,name):np.arange(64)/64 for name in [*CFG["methods"],"FLIP"]
              for c in CFG["conditions"] for m in CFG["m"]}
    out = contrasts(CFG,values)
    assert sum(r["primary"] for r in out)==4
    assert all(r["sign"]=="INCONCLUSIVE" and r["low"]==r["high"]==0
               for r in out if not r["comparison"].startswith("FULL-LEVEL"))
