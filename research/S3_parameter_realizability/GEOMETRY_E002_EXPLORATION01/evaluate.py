"""Enumerate evaluation paths and hold the continuation fixed for local comparisons."""
from ..GEOMETRY_E002_POLICY01.actor import require
from .value import HINTS

MASS = {-1: .25, 0: .5, 1: .25}
MODES = ("AUTO", "VALUE")


def decision(i, l, b, t, h, predicted, stop, gain, auto_gain, prob, a_reach, v_reach):
    take = int(predicted > 0)
    return dict(i=i, l=l, b=b, t=t, h=h, predicted=predicted, stop=stop, gain=gain,
                auto_gain=auto_gain, auto=prob, value=take,
                weight=MASS[h] if t else 1., reach_auto=a_reach, reach_value=v_reach,
                error=predicted - gain, wrong=int(take != (gain > 0)),
                loss=max(0., gain) - take * gain, auto_loss=max(0., auto_gain) - prob * auto_gain,
                disagree=abs(prob - take))


def evaluate_cell(cell, policy, predictions):
    i, l, b = cell
    fee = l / 1000
    get = lambda t, h=0, z=0: policy[cell + (t, h, z)]
    root = predictions[cell + (0, 0)]
    first = {"AUTO": get(0)[0], "VALUE": int(root > 0)}
    q = {"AUTO": {}, "VALUE": {}}
    records = []
    # Use the joint z,h probabilities. Terminal action probabilities condition on stopping.
    stop, after = {}, {}
    for h in HINTS:
        stop[h] = after[h] = 0.
        for z in (-1, 1):
            weight = (.25 if h == 0 else .225 if z == h else .025) / MASS[h]
            def win(p):
                return p * (.7 + .027 * i * z) + (1 - p) * (.7 - .027 * i * z)
            stop[h] += weight * win(get(1, h)[1])
            if b == 2:
                after[h] += weight * win(get(2, h, z)[1])
        q["AUTO"][h] = get(1, h)[0]
        q["VALUE"][h] = 0
        if b == 2:
            estimate = predictions[cell + (1, h)]
            q["VALUE"][h] = int(estimate > 0)
            gain = after[h] - fee - stop[h]
            records.append(decision(i, l, b, 1, h, estimate, stop[h], gain, gain,
                                    q["AUTO"][h], MASS[h] * first["AUTO"], MASS[h] * first["VALUE"]))
    outcomes = {}
    for mode in MODES:
        p = first[mode]
        qbar = sum(MASS[h] * q[mode][h] for h in HINTS)
        def conditional(probs):
            return sum(MASS[h] * ((1 - probs[h]) * stop[h] + probs[h] * after[h]) for h in HINTS)
        win_if_ask = conditional(q[mode])
        flat_win = conditional(dict.fromkeys(HINTS, qbar))
        win = .7 * (1 - p) + p * win_if_ask
        flat = .7 * (1 - p) + p * flat_win
        cost = p * fee * (1 + qbar)
        gain = win_if_ask - .7 - fee * (1 + qbar)
        require(0 <= p <= 1 and 0 <= qbar <= b - 1 and 0 < win < 1, "evaluation")
        require(abs(win - cost - (.7 + p * gain)) < 1e-12, "root identity")
        outcomes[mode] = dict(i=i, l=l, b=b, mode=mode, first=p, second=p * qbar,
                              queries=p * (1 + qbar), success=win, cost=cost, net=win - cost,
                              ask_gain=gain, root_loss=max(0., gain) - p * gain,
                              empty=q[mode][0], informative=(q[mode][-1] + q[mode][1]) / 2,
                              flat_net=flat - cost, timing=win - flat,
                              value_calls=(1 + p * (b == 2)) if mode == "VALUE" else 0)
    a, v = outcomes.values()
    records.insert(0, decision(i, l, b, 0, 0, root, .7, v["ask_gain"], a["ask_gain"],
                               first["AUTO"], 1., 1.))
    root_effect = (v["first"] - a["first"]) * v["ask_gain"]
    later_effect = a["first"] * sum(r["weight"] * (r["value"] - r["auto"]) * r["gain"]
                                    for r in records[1:])
    require(abs(v["net"] - a["net"] - root_effect - later_effect) < 1e-12, "effect decomposition")
    delta = {field: v[field] - a[field] for field in ("success", "cost", "queries", "net")}
    difference = dict(i=i, l=l, b=b, **delta, root_effect=root_effect, later_effect=later_effect)
    return list(outcomes.values()), records, difference


def evaluate(cells, policy, predictions):
    deployed, decisions, effects = [], [], []
    for cell in cells:
        out, records, difference = evaluate_cell(cell, policy, predictions)
        deployed.extend(out)
        decisions.extend(records)
        effects.append(difference)
    require(len(decisions) == len(predictions), "decision coverage")
    return deployed, decisions, effects
