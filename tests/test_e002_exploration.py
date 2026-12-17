"""Regressions for EXPLORATION01. Only small controls, no complete training run."""
import json
from pathlib import Path

import numpy as np
import pytest

from research.S3_parameter_realizability.GEOMETRY_E002_EXPLORATION01 import learner, value, evaluate, statistics, run
from research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.actor import (
    catalogue, forward, initialize, histories)
from research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.train import trajectory
from research.S3_parameter_realizability.GEOMETRY_E002_POLICY01.evaluate import evaluate as old_tree

CFG = json.loads(Path(run.SOURCE + "design.json").read_bytes())


def test_partitions():
    a, b = learner.grid(CFG), learner.grid(CFG, True)
    assert len(a) == 60 and len(b) == 100
    assert not {i for i, _, _ in a} & {i for i, _, _ in b}
    assert sum(l in CFG["prices"] for _, l, _ in b) == 60


def test_schedule_counts_and_timing():
    for arm, per_block in (("BASE", (0, 0)), ("EARLY", (512, 0)), ("SPREAD", (128, 384))):
        masks = np.stack([learner.schedule(arm, k) for k in range(1, 513)]).reshape(512, 60, 12)
        for m, expected in zip((masks[:128], masks[128:]), per_block):
            assert (m.sum((0, 2)) == expected).all()
    with pytest.raises(ValueError):
        learner.schedule("unknown", 1)


def test_unforced_equals_previous_simulator():
    grid = learner.grid(CFG)
    _, x, may, base = catalogue(grid)
    inputs = (forward(initialize(23), x, may, .30)[0], np.repeat(base, 12),
              np.repeat(grid, 12, axis=0).T, learner.stream(5, 1).random((720, 6)))
    old = trajectory(*inputs, False)
    log, u, idx, owner = learner.episode(*inputs, learner.schedule("BASE", 1))
    assert log["forced"] == 0
    for a, b in zip((u, idx, owner), (old[0], old[4], old[5])):
        np.testing.assert_array_equal(a, b)


def test_forced_probe_pays_fee_but_gets_no_first_gradient():
    data = [(4, 60, 2)] * 2
    rows, _, _, roots = catalogue(data)
    policy = np.tile([1., 0., 0.], (len(rows), 1))
    log, u, idx, owner = learner.episode(policy, roots, np.array(data).T,
                                        np.zeros((2, 6)), np.array([True, False]))
    assert log["forced"] == 1 and log["voluntary"] == 0 and log["cost_units"] == 60
    np.testing.assert_allclose(u, [.94, 1.])
    assert list(owner) == [1, 0] and list(idx // 3) == [roots[1], roots[0] + 2]


def test_reject_cap_violation():
    with pytest.raises(ValueError, match="second query"):
        learner.episode(np.tile([0., 0., 1.], (4, 1)), np.array([0]),
                        np.array([[4], [20], [1]]), np.zeros((1, 6)), np.array([False]))


def test_separate_streams():
    a = learner.stream(5, 2).random(32)
    assert (a == learner.stream(5, 2).random(32)).all()
    for r, k in ((5, 1), (5, 3), (4, 2)):
        assert (a != learner.stream(r, k).random(32)).any()


def example():
    c = (9, 60, 2)
    pi = {c + (0, 0, 0): (.3, .8)}
    pred = {c + (0, 0): .1}
    for h in value.HINTS:
        pi[c + (1, h, 0)] = (.1, (1 + h) / 2)
        pred[c + (1, h)] = .2 if h == 0 else -.1
        for z in (-1, 1):
            pi[c + (2, h, z)] = (0., float(z == 1))
    return c, pi, pred


def test_equal_cost_control_and_same_suffix_identity():
    cell, pi, estimates = example()
    (a, v), hist, d = evaluate.evaluate_cell(cell, pi, estimates)
    assert v["net"] == pytest.approx(.8287)
    assert v["cost"] == pytest.approx(.09)
    assert v["second"] == pytest.approx(.5)
    assert v["timing"] == pytest.approx(.25 * (.183 + .0114))
    assert a["timing"] == pytest.approx(0.)
    assert d["root_effect"] + d["later_effect"] == pytest.approx(d["net"])
    assert hist[2]["gain"] == pytest.approx(.183)
    assert hist[1]["gain"] == pytest.approx(-.0114)
    assert hist[0]["gain"] != hist[0]["auto_gain"]


def test_tie_stops_and_counterfactual_keeps_unvisited():
    c, pi, estimates = example()
    estimates[c + (0, 0)] = 0.
    (a, v), hist, _ = evaluate.evaluate_cell(c, pi, estimates)
    assert v["first"] == v["second"] == 0 and v["success"] == .70
    assert len(hist) == 4 and all(r["reach_value"] == 0 for r in hist[1:])
    rows = statistics.calibration([dict(arm="BASE", **h) for h in hist])
    assert next(r["mae"] for r in rows if r["t"] and r["weighting"] == "reach_value") == ""


def test_intervention_price_counted_once():
    c, pi, est = example()
    draw = np.zeros((1, 2, 512, 4))
    draw[:, 0, :, 3] = 1.
    result, = value.intervention_rows([c], 0, pi, est, draw)
    assert result["gross"] == pytest.approx(.94) and result["extra"] == 512
    assert result["cost_units"] == 512 * 120
    draw[:, :, :180, 1] = .74
    draw[:, :, 180:350, 1] = .99
    counts = value.intervention_rows([c], 1, pi, {}, draw)
    assert sum(r["cost_units"] for r in counts) == 3 * 512 * 60
    assert all(r["gross"] == 1 and not r["extra"] for r in counts)


def test_missing_intervention_stops():
    c, pi, _ = example()
    with pytest.raises(ValueError, match="empty intervention"):
        value.intervention_rows([c], 1, pi, {}, np.zeros((1, 2, 512, 4)))


def test_kernel_and_price():
    k = value.kernel([(1, 60)], [(1, 60), (1, 120)])
    np.testing.assert_allclose(k, [[1, np.exp(-.5)]])
    m = {(0, 1, 0): ([(1, 60)], np.array([.06]))}
    assert value.predict(m, [(1, 60, 1)])[1, 60, 1, 0, 0] == 0


def test_policy_identity_for_all_deployment_cells():
    grid = learner.grid(CFG, True)
    theta = initialize(401)
    policy = learner.frozen_policy(theta, grid)
    for cell in grid:
        est = {cell + (0, 0): 1., **{cell + (1, h): -1. for h in value.HINTS}}
        (a, _), _, _ = evaluate.evaluate_cell(cell, policy, est)
        _, x, may, _ = catalogue([cell])
        truth = old_tree(*cell, forward(theta, x, may)[0])
        for k in ("success", "cost", "queries", "net"):
            assert a[k] == pytest.approx(truth[k], abs=1e-13)
        assert len(histories(cell[-1])) == len(x)


@pytest.mark.parametrize("dr,dc,lo,hi,verdict", [
    (0., -.01, 0., -.0001, "SUPPORTED"),
    (-1e-14, -.1, -.1, -.01, "NOT_MET"),
    (.001, 0., 0., .01, "NOT_MET"),
    (.004, -.02, -.001, -.01, "INSUFFICIENT_EVIDENCE"),
    (.004, -.02, .001, 0., "INSUFFICIENT_EVIDENCE")])
def test_joint_rule(dr, dc, lo, hi, verdict):
    assert statistics.classify(dr, dc, lo, hi) == verdict


def test_accounting_missing_panel_stops():
    with pytest.raises(ValueError):
        run.dimension_check({})


def test_audit_rejects_wrong_value_or_wrong_fee():
    from research.S3_parameter_realizability.GEOMETRY_E002_EXPLORATION01.verify import check_cell
    c, pi, est = example()
    deployed, decisions, delta = evaluate.evaluate_cell(c, pi, est)
    strings = lambda r: {k: str(v) for k, v in r.items()}
    prob = {k[3:]: v for k, v in pi.items()}
    actions = {(r["t"], r["h"]): strings(r) for r in decisions}
    modes = {r["mode"]: strings(r) for r in deployed}
    check_cell(c, prob, est, actions, modes, strings(delta))
    with pytest.raises(ValueError, match="predicted"):
        check_cell(c, prob, {**est, c + (0, 0): .11}, actions, modes, strings(delta))
    modes["VALUE"]["cost"] = "0.04"
    with pytest.raises(ValueError, match="cost"):
        check_cell(c, prob, est, actions, modes, strings(delta))


def test_post_hoc_cost_split_sums_exactly():
    from research.S3_parameter_realizability.GEOMETRY_E002_EXPLORATION01.account import split
    c, pi, est = example()
    _, hist, change = evaluate.evaluate_cell(c, pi, est)
    tree = {(r["t"], r["h"]): r for r in hist}
    parts = list(split(tree, .06))
    for j, metric in enumerate(("cost", "net", "success"), 3):
        assert sum(x[j] for x in parts) == pytest.approx(change[metric], abs=1e-13)


def test_unobserved_route_probabilities_with_extreme_logits():
    theta = initialize(7)
    theta[-1][2] = 950.
    with np.errstate(under="ignore"):
        pi = learner.frozen_policy(theta, [(7, 120, 2)])
    assert pi[7, 120, 2, 0, 0, 0][0] == 1
    assert 0 < pi[7, 120, 2, 0, 0, 0][1] < 1
