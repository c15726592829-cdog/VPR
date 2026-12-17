"""Backward fitted value differences from independent, forced-action training samples."""
from collections import defaultdict
import hashlib
import numpy as np

from ..GEOMETRY_E002_POLICY01.actor import require
from .learner import world, success, stream

HINTS = (-1, 0, 1)
GROUPS = ((1, 2, -1), (1, 2, 0), (1, 2, 1), (0, 1, 0), (0, 2, 0))


def kernel(a, b):
    distance = (np.array(a)[:, None, :] - np.array(b)[None, :, :]) / [2.5, 60.]
    return np.exp(-.5 * (distance ** 2).sum(-1))


def intervention_rows(cells, t, policy, downstream, draw):
    """STOP and ASK have distinct trials. t=1 trials already paid for hint one."""
    require(draw.shape == (len(cells), 2, 512, 4), "intervention size")
    z, hints = world(draw)
    evidence = []
    for n, cell in enumerate(cells):
        i, l, b = cell
        u = hints[n]
        # Only query the corresponding visible branch for each intervention.
        left = np.empty((2, 512))
        extra = np.zeros(512, dtype=bool)
        if t == 0:
            left[0] = policy[cell + (0, 0, 0)][1]
        for h in HINTS:
            after = policy[cell + (1, h, 0)][1]
            if t == 1:
                left[0, u[0] == h] = after
            mask = u[1] == h
            if t == 1 or (b == 2 and downstream[cell + (1, h)] > 0):
                # At t=1 the second fee is the immediate fee, not an extra one.
                extra[mask] = t == 0
                for sign in (-1, 1):
                    left[1, mask & (z[n, 1] == sign)] = policy[cell + (2, h, sign)][1]
            else:
                left[1, mask] = after
        y = success(i, z[n], draw[n, :, :, 2] < left, draw[n, :, :, 3])
        for h in HINTS if t else (0,):
            stop, ask = u == h if t else np.ones_like(u, dtype=bool)
            ns, na = int(stop.sum()), int(ask.sum())
            require(min(ns, na) > 0, "empty intervention")
            ws, wa = int(y[0, stop].sum()), int(y[1, ask].sum())
            extra_n = int(extra[ask].sum())
            gross = (wa - l * extra_n / 1000) / na - ws / ns
            evidence.append(dict(i=i, l=l, b=b, t=t, h=h, stop_n=ns, ask_n=na,
                                 stop_wins=ws, ask_wins=wa, extra=extra_n, gross=gross,
                                 cost_units=l * (t * (ns + na) + na + extra_n)))
    return evidence


def regress(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["t"], row["b"], row["h"]].append(row)
    fit = {}
    for group, records in groups.items():
        nodes = [(r["i"], r["l"]) for r in records]
        require(len(records) == len(set(nodes)) == 30, "kernel node count")
        targets = [r["gross"] for r in records]
        weight = np.linalg.solve(kernel(nodes, nodes) + .08 * np.eye(30), targets)
        require(np.isfinite(weight).all(), "fit")
        fit[group] = nodes, weight
    return fit


def predict(fit, cells):
    result = {}
    for (t, b, h), (nodes, weight) in fit.items():
        features = [(i, l) for i, l, cap in cells if cap == b]
        if features:
            gross = kernel(features, nodes) @ weight
            for (i, l), v in zip(features, gross, strict=True):
                require(np.isfinite(v), "estimate")
                result[i, l, b, t, h] = float(v) - l / 1000
    return result


def learn(rep, source, policy):
    models, log, ids = {}, [], {}
    for t, k in ((1, 2), (0, 3)):
        cells = [s for s in source if s[2] > t]
        draw = stream(rep, k).random((len(cells), 2, 512, 4))
        ids[f"draw_t{t}"] = hashlib.sha256(draw.astype("<f8", copy=False).tobytes()).hexdigest()
        downstream = predict(models, cells)
        rows = intervention_rows(cells, t, policy, downstream, draw)
        log.extend(rows)
        models.update(regress(rows))
    require(tuple(models) == GROUPS, "value groups")
    return models, log, ids
