"""VPR-S3-E002-LLMVAR01 regression tests, offline and model-free."""
from pathlib import Path
import sys

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "research/S3_parameter_realizability/GEOMETRY_E002_LLMVAR01"
sys.path.insert(0, str(SRC))
from common import CFG, plan_batches, seed, table  # noqa: E402
from policy import cfvo, fit, linear, lock, soft, solve  # noqa: E402

sys.path.pop(0)


def roster():
    return [dict(ds=ds, id=f"{ds}-{split}-{i}", split=split) for ds in CFG["datasets"]
            for split, n in CFG["splits"].items() for i in range(n)]


def sample():
    return [dict(**q, a=a, rep=r, input=35, out=80 - a, stop="eos", v0=int(a < 2),
                 v0_status="correct" if a < 2 else "incorrect", v1=0, v1_status="answer_missing")
            for q in roster() if q["split"] == "fit" for a in range(4) for r in range(2)]


@pytest.mark.parametrize("kind", ["KL", "quadratic"])
def test_heldout_constraint_active(kind):
    s = np.array([.6, .8, .1, .3])
    c = np.array([300., 250., 50., 70.])
    q = solve(s, c, kind)
    assert np.min(q) >= 0 and np.isclose(q.sum(), 1)
    assert abs(q @ s - .6) < 1e-11
    lp, fixed = linear(s, c)
    assert lp @ c <= q @ c < fixed @ c


def test_tied_best_boundary_and_inactive_constraint():
    r = solve([1, 0, 1, 0], [130, 5, 66, 10])
    assert np.allclose(r[[0, 2]], soft(np.array([-1., 0.])))
    assert r[1] == r[3] == 0
    assert np.allclose(solve([0, 1, 1, 0], [1, 1, 1, 1]), .25)


def test_reweight_keeps_success():
    s = np.zeros((3, 2, 4))
    s[1, 0, :] = s[2, :, :] = 1
    c = np.arange(24.).reshape(s.shape)
    w = cfvo(s, c)
    assert np.all(w[~s.astype(bool)] == .125)
    assert np.allclose((w * s).sum((1, 2)), s.mean((1, 2)))
    assert (w * c).sum() < 3 * c.mean()


def test_disjoint_replication_and_commitment():
    plan = roster()
    keys = [key for split in CFG["splits"] for r in range(2)
            for key, *_ in plan_batches(plan, split, r)]
    assert len(keys) == len(set(seed("batch", k) for k in keys)) == 64
    model = fit(sample())
    locked = lock(model, plan)
    assert len(locked) == 768 and locked == lock(model, plan)
    assert all(row["selected"]["KL"] < 2 and "test" in row["id"] for row in locked)


@pytest.mark.parametrize("corrupt", ["incomplete", "label", "split", "length", "duplicate"])
def test_invalid_evidence_rejected(corrupt):
    x = sample()
    if corrupt == "incomplete":
        x.pop()
    elif corrupt == "label":
        x[0]["v0"] = 0
    elif corrupt == "split":
        x[0]["split"] = "test"
    elif corrupt == "length":
        x[0]["stop"] = "length"
    else:
        x.append(x[0])
    with pytest.raises(ValueError):
        table(x, "fit")


def test_unequal_padding_and_eos(monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    sys.path.insert(0, str(SRC))
    from worker import decode
    sys.path.pop(0)
    monkeypatch.setitem(CFG, "eos", [2, 3])
    monkeypatch.setitem(CFG, "pad", 3)
    monkeypatch.setitem(CFG, "max_new_tokens", 3)
    states = []

    def model(**kw):
        states.append((kw["position_ids"].tolist(), kw["attention_mask"].tolist()))
        x = torch.full((2, 1, 4), -float("inf"))
        x[0, :, 2] = x[1, :, 1] = 0
        return SimpleNamespace(logits=x, past_key_values=True)

    answers, steps, _ = decode(model, [[7, 9], [5]], 1., 19, torch, "cpu")
    assert states[0] == ([[0, 1], [0, 0]], [[1, 1], [0, 1]])
    assert states[1] == ([[2], [1]], [[1, 1, 0], [0, 1, 1]])
    assert answers == [[2], [1, 1, 1]] and steps == 3
