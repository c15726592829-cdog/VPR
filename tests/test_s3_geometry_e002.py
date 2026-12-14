"""No model, generation, gradients, or real response text."""
import numpy as np
import pytest
from research.S3_parameter_realizability.GEOMETRY_E002.audit import rational
from research.S3_parameter_realizability.GEOMETRY_E002.analysis import (
    boot_indices, nesting, paired, series)
from research.S3_parameter_realizability.GEOMETRY_E002.geometry import (
    Batch, analyze, constraints, fit, solve, terms, METHOD)


def sample(seed, centered=False):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(4, 12, 8))
    r = rng.integers(0, 2, (4, 12))
    r[0], r[1], r[2] = 0, np.arange(12)==0, 1
    c = rng.integers(1, 100, (4, 12))
    return Batch(z, r, c, centered)


def test_exact_cross():
    result = rational()
    assert result["shared_plus_cross"] == "8/21" and result["shared_minus_cross"] == "-8/21"


def test_missing_and_singleton_not_equated():
    a = sample(11)
    data, _ = analyze(a,a,8,True)
    p = data["methods"]["D1"]["B"]["prefix"]
    assert p[0]["W"] is None and p[1]["W"] == 0
    assert data["methods"]["D1"]["B"]["equal_question"] is None


def test_loo_success_only():
    a = sample(91)
    corrected = terms(a.r,a.c,True)[0]
    for x, row in enumerate(a.r):
        for i, label in enumerate(row):
            ids = np.flatnonzero(row)
            val = np.mean(a.c[x,ids[ids!=i]])-a.c[x,i] if label and len(ids)>1 else 0
            assert corrected[x,i,1] == pytest.approx(val)
    np.testing.assert_allclose(corrected[:,:,2],a.h[:,:,2])


def test_rank_and_direction_identity():
    a = sample(31)
    _, result, diag = fit(a,8,full=True)
    assert diag["linearity"] < 1e-9
    assert diag["rank"] == 8
    assert result[0]["constraint_rank"] == 1
    for j in (0,2,3):
        assert abs(a.g.mean(axis=0) @ result[j]["direction"]) < 1e-9


def test_centered_span():
    a = sample(45,True)
    _, _, diag = fit(a,8,full=True)
    assert diag["composition_norm_after_prefix_equal"] < 1e-9


def test_zero_and_rank_deficiency():
    a = sample(43)
    z = np.zeros_like(a.z)
    z[:,:,:2] = a.z[:,:,:1]
    v, _, diag = fit(Batch(z,a.r,a.c),8)
    assert diag["rank"] == 1 and np.isfinite(v).all()
    v, rows, _ = fit(Batch(z*0,a.r,a.c),8)
    assert all(row["scale"] is None for row in rows) and not v.any()


def test_nonnegative_dual():
    basis = constraints(np.array([[1,0],[0,1],[0,0],[2,0]],float))
    x, ids, _ = solve(np.array([-2.,1.]),basis,True)
    np.testing.assert_allclose(x,[0.,1.],atol=1e-10)
    assert ids == [0,3]


def test_A_independent_of_B_and_KL():
    a = sample(1)
    data, v = analyze(a,sample(2),8)
    _, v2 = analyze(a,sample(3),8)
    np.testing.assert_array_equal(v,v2)
    for obj in data["methods"].values():
        assert obj["A"]["kl"] == pytest.approx(.01)


def test_nested_balanced_and_repeatable():
    i = nesting(17,11)
    np.testing.assert_array_equal(i,nesting(17,11))
    for g in (8,16,24,32):
        assert np.all(np.sum(i[:,:g]%2,axis=1)==g//2)
        assert all(len(set(r[:g]))==g for r in i)
    assert not np.array_equal(boot_indices(17,1,0),boot_indices(17,1,1))


def test_pairing_requires_all_dimensions():
    sample_rows = {d:{"methods":{k:{"B":{"W":i,"L":-i,"all_cost":d}}
                                 for i,k in enumerate(METHOD)}} for d in [16,32,64]}
    assert paired(sample_rows)["W3-W0"] == 3
    sample_rows[16]["methods"]["D0"]["B"] = None
    assert paired(sample_rows)["W3-W0"] is None
    assert paired(sample_rows)["W3"] == 3
    assert series([1]*9+[None],.9)["interval"] == [1,1]
    assert series([1]*8+[None]*2,.9)["interval"] is None
