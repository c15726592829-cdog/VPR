import hashlib
import json
from pathlib import Path

import numpy as np

from research.S3_parameter_realizability.T001_SUPPLEMENT01 import direction_bank, exact_gate, measure, sampling, statistics

BASE = Path(__file__).resolve().parents[1]
SPEC = json.loads(sampling.DESIGN_PATH.read_bytes())
OLD = json.loads((BASE/sampling.ORIGINAL).read_bytes())


def test_historical_mother_replay_is_bit_exact_and_uses_distinct_streams():
    models, _ = sampling.make_models("M1",OLD)
    pairs, evidence = sampling.produce_pairs("M1",SPEC,OLD,models)
    assert evidence["scheme"] == "RECOVERED_NESTED_5"
    assert len(pairs) == 640 and evidence["mismatch_G"] == []
    assert all(x.spawn_A != x.spawn_B and x.A[0].sum() == x.B[0].sum() == x.G for x in pairs)
    assert len({x.spawn_A for x in pairs}) == len({x.spawn_B for x in pairs}) == 4


def test_shared_sampling_is_stratified_with_non_reused_streams():
    models,_ = sampling.make_models("M2",OLD)
    pairs,_ = sampling.produce_pairs("M2",SPEC,OLD,models)
    assert len(pairs)==640
    for p in pairs:
        assert len(set(p.spawn_A+p.spawn_B))==4
        assert all(int(x.sum())==p.G for x in p.A+p.B)


def test_independent_shared_gate_matches_archived_exact_cost_and_energy():
    archived=json.loads((BASE/"validation/RQ03_T001/numerical_results.json").read_bytes())
    gate=exact_gate.validate_shared(OLD,archived)
    assert gate["status"]=="PASS"
    np.testing.assert_allclose(gate["methods"]["pooled_equal"]["derivatives"],
                               [-0.0711111111111111,0.1066666666666667],atol=1e-12)
    assert gate["methods"]["per_prefix_equal"]["V_safe"]<1e-12


def test_a_direction_is_invariant_to_b_and_failed_prefix_cost_is_undefined():
    models,nu=sampling.make_models("M2",OLD)
    space=measure.Space.create(models,nu)
    truth=space.context(tuple(m.q for m in models))
    A=space.context((np.array([.25,.5,.25]), np.array([0.,0.,1.])))
    broken=space.context((np.array([0.,0.,1.]), np.array([0.,0.,1.])))
    fit=measure.projector(SPEC)
    first=measure.calculate_direction(space,(A,truth,truth),"pooled_equal",SPEC,fit,"M2","pooled_equal")
    second=measure.calculate_direction(space,(A,broken,truth),"pooled_equal",SPEC,fit,"M2","pooled_equal")
    np.testing.assert_array_equal(first["v"],second["v"])
    assert second["scored"]["B"]["gain"] is None
    assert second["scored"]["A"]["prefixes"][1]["gain"] is None
    assert second["scored"]["A"]["prefix_mean_gain"] is None
    assert second["scored"]["pop"]["gain"] is not None


def test_bootstrap_retains_missing_pair_and_uses_shared_mother_draw():
    weights=np.array([[2,0],[1,1],[0,2]])
    a={0:{"gain":1.},1:{"gain":None}}
    b={0:{"gain":3.},1:{"gain":0.}}
    got=statistics.bootstrap(a,b,weights,[0,1],["gain"])["gain"]
    assert got == {"n":1,"mean":2.0,"ci_95":[2.0,2.0],"valid_bootstrap_replicates":2}


def test_direction_bank_factors_and_normalization():
    root=BASE/"validation/RQ03_T001_SUPPLEMENT01"
    info=json.loads((root/direction_bank.MANIFEST).read_bytes())
    binary=root/direction_bank.ARTIFACT
    assert hashlib.sha256(binary.read_bytes()).hexdigest()==info["bank_file_sha256"]
    U,V=np.load(binary,allow_pickle=False)
    np.testing.assert_allclose((U.T@U)*(V.T@V),np.eye(64),atol=1e-12,rtol=0)
    assert info["prefix_dimensions"]==[16,32,64]
