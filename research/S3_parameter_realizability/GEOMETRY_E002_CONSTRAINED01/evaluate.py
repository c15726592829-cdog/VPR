"""Exact finite evaluation after all fits are locked. No access from the learner."""
from itertools import product
import numpy as np
from ..GEOMETRY_E002_POLICY01.actor import require
from .allocation import H, auto, rules

M = np.array([.25, .5, .25])
MODES = ("AUTO", "UNIT", "POINT", "SAFE", "POOLED", "FLAT", "STOP")
MEASURES = ("success", "cost", "queries", "first", "second", "win_cost", "net")


def answers(cells, policy):
    """Expected success after one and two queries, conditional on the first hint."""
    answer = np.zeros((len(cells), 3, 2))
    for k, x in enumerate(cells):
        for m, h in enumerate(H):
            for z in (-1, 1):
                prob = (.25 if h == 0 else .225 if h == z else .025) / M[m]
                for depth in range(1, x[2]+1):
                    left = policy[x + (depth, h, z if depth == 2 else 0)][1]
                    answer[k, m, depth-1] += prob * (.7 + .027*x[0]*z*(2*left-1))
    return answer


def paired_controls(cells, safe):
    """Pool marginal depth rates within cell and then within price and cap."""
    first = safe[:, 0]
    conditional = safe[:, 1:] @ M
    flat = np.column_stack([first] + [conditional]*3)
    pooled = np.zeros_like(flat)
    for price, cap in sorted({x[1:] for x in cells}):
        mask = np.array([x[1:] == (price, cap) for x in cells])
        p = first[mask].mean()
        joint = (first[mask]*conditional[mask]).mean()
        pooled[mask, 0] = p
        pooled[mask, 1:] = joint/p if p else 0.
    return pooled, flat


def score(cells, response, action):
    require(action.shape == (len(cells), 4) and np.isfinite(action).all()
            and ((action >= 0) & (action <= 1)).all()
            and not action[np.asarray(cells)[:, 2] == 1, 1:].any(), "actions")
    p, q = action[:, 0], action[:, 1:]
    price = np.asarray(cells)[:, 1]/1000
    first_only = ((1-q)*response[:, :, 0]) @ M
    twice = (q*response[:, :, 1]) @ M
    success = .7*(1-p) + p*(first_only+twice)
    second = p*(q @ M)
    cost = price*(p+second)
    joint = price*p*(first_only+2*twice)
    require((success > 0).all() and (success < 1).all() and (joint <= cost+1e-14).all(), "outcomes")
    return np.column_stack([success, cost, p+second, p, second, joint, success-cost])


def evaluate(cells, policy, fit, choices):
    gains = fit.predict(cells)
    ids = [8, choices["POINT"], choices["SAFE"], 129]
    plain = auto(cells, policy)
    candidates = rules(cells, gains, fit.mass, np.maximum(ids, 0))
    unit, point, safe, stop = [a if j != -1 else plain for a, j in zip(candidates, ids, strict=True)]
    actions = [plain, unit, point, safe, *paired_controls(cells, safe), stop]
    response = answers(cells, policy)
    scores = np.stack([score(cells, response, a) for a in actions])
    for key in {x[1:] for x in cells}:
        group = np.array([x[1:] == key for x in cells])
        matched = scores[3:6][:, group, 1:5].mean(1)
        require(np.max(abs(matched - matched[0])) < 1e-12, "matched costs and depths")
    return gains, np.stack(actions), scores, response


def segments(price, cap, y):
    """Increasing cost, concave upper boundary for one cell. Each edge is divisible."""
    points = {0.: .7}
    for take in product((0, 1), repeat=3) if cap == 2 else [(0, 0, 0)]:
        cost = price*(1 + M @ take)
        reward = sum(M[j]*y[j, a] for j, a in enumerate(take))
        points[cost] = max(points.get(cost, 0.), reward)
    hull = []
    for c, s in sorted(points.items()):
        if hull and s <= hull[-1][1]:
            continue
        while len(hull) >= 2:
            a, u = hull[-2]
            b, v = hull[-1]
            if (v-u)*(c-b) > (s-v)*(b-a):
                break
            hull.pop()
        hull.append((c, s))
    return [((s-u)/(c-a), c-a, s-u) for (a, u), (c, s) in zip(hull, hull[1:])]


def floor(cells, response, target):
    need = max(0., target-.7)*len(cells)
    edges = [edge for x, y in zip(cells, response, strict=True)
             for edge in segments(x[1]/1000, x[2], y)]
    spent = 0.
    for slope, dc, ds in sorted(edges, reverse=True):
        if need <= 1e-13:
            break
        spent += dc if need >= ds else need/slope
        need -= min(need, ds)
    require(need <= 1e-10, "infeasible floor")
    return spent/len(cells)


def emit(rep, cells, policy, fit, choices, records):
    gains, actions, scores, response = evaluate(cells, policy, fit, choices)
    for t, (i, l, b) in enumerate(cells):
        key = dict(rep=rep, i=i, l=l, b=b)
        records["predictions.csv.gz"].append(dict(**key, a=gains[t, 0], b_neg=gains[t, 1],
                                                   b_empty=gains[t, 2], b_pos=gains[t, 3]))
        for m, mode in enumerate(MODES):
            p, neg, empty, pos = actions[m, t]
            records["test.csv.gz"].append(dict(**key, mode=mode, q_neg=neg, q_empty=empty,
                q_pos=pos, **dict(zip(MEASURES, scores[m, t], strict=True))))
    return scores, response
