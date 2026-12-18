"""Separate implementation for the public archive. No imports from runtime/analysis."""
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, linprog, minimize
from scipy.special import softmax

NAMES = ["standard", "cool", "compact", "compact_cool"]
DS = ["gsm8k", "math"]


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def close(a, b, tol=1e-10):
    if not np.allclose(a, b, atol=tol, rtol=tol):
        raise ValueError(f"mismatch {str(a)[:80]} vs {str(b)[:80]}")


def number(*x):
    return int(hashlib.sha256("|".join(["2026121801", *map(str, x)]).encode()).hexdigest()[:15], 16)


def check_weights(train, fitted):
    R, C = train[:, :, :, 0], train[:, :, :, 1]
    s, c = R.mean(axis=(0, 1)), C.mean(axis=(0, 1))
    close(fitted["s"], s)
    close(fitted["c"], c)
    w = fitted["weights"]
    support = (s == s.max()) if s.max() == s[0] else np.ones(4, bool)

    def smooth(u):
        return softmax(np.where(support, (u*s-c)/64, -np.inf))

    def above(u):
        return smooth(u) @ (s-s[0])

    lagrange = 0. if above(0) >= 0 else brentq(above, 0., 1e7)
    close(w["KL"], smooth(lagrange))
    close(w["unconstrained"], softmax(-c/64))
    close(w["prior"], np.repeat(.25, 4))
    for i, name in enumerate(NAMES):
        close(w[name], np.eye(4)[i])
    feasible = dict(A_eq=[np.ones(4)], b_eq=[1], A_ub=[-s], b_ub=[-s[0]])
    lp = linprog(c, **feasible)
    require(lp.success, "LP")
    close(w["LP"] @ c, lp.fun)
    close(w["fixed"], np.eye(4)[np.argmin(np.where(s >= s[0], c, np.inf))])
    quadratic = minimize(lambda q: c @ q / 64 + 2 * sum((q-.25)**2), np.eye(4)[0],
                         jac=lambda q: c/64 + 4*(q-.25), method="SLSQP", bounds=[(0, 1)]*4,
                         constraints=[dict(type="eq", fun=lambda q: q.sum()-1),
                                      dict(type="ineq", fun=lambda q: (s-s[0]) @ q)], tol=1e-12)
    require(quadratic.success, "quadratic")
    close(w["quadratic"], quadratic.x, 1e-7)
    ww = np.zeros(4)
    ideal_cost = 0.
    for rr, cc in zip(R, C):
        z = sum(math.exp(-c0/64) for c0, r in zip(cc.flat, rr.flat) if r)
        for i, (cost, flag) in enumerate(zip(cc.flat, rr.flat)):
            mass = rr.sum()*math.exp(-cost/64)/z if flag else 1.
            ww[i % 4] += mass / C.size
            ideal_cost += mass * cost / C.size
    close(ww, w["projected"])
    close(ideal_cost, fitted["ideal_cost"])
    close(R.mean(), fitted["ideal_success"])
    for key, q in w.items():
        close(sum(q), 1)
        require(min(q) >= 0, "probability")
        if key in ("KL", "quadratic", "LP", "fixed"):
            require(q @ s >= s[0]-1e-12, "fit feasibility")
    return float(lagrange)


def verify(folder):
    path = folder / "export"

    def get(name):
        return json.loads((path / (name + ".json")).read_bytes())

    for name, expected in get("commitment").items():
        require(hashlib.sha256((path/name).read_bytes()).hexdigest() == expected, name)
    roster = get("roster")
    items = {r["id"]: r for r in roster}
    require(len(items) == len(set(r["normalized_sha256"] for r in roster)) == 512, "roster")
    keys = {sp: sorted(k for k, r in items.items() if r["split"] == sp) for sp in ("fit", "test")}
    fit = get("policies")
    batches, records, totals, devices = {}, {}, {}, []
    for phase, n in (("fit", 128), ("test", 384)):
        rows = get(phase)
        require(len(rows) == n*8 and len(keys[phase]) == n, "denominator")
        require([items[x]["ds"] for x in keys[phase]] == ["gsm8k"]*(n//2)+["math"]*(n//2), "strata")
        chosen = get(phase+"_devices")["chosen"]
        devices.append([r["fingerprint"] for r in chosen])
        usage = get(phase+"_resources")
        require(usage["completed"] and usage["exit_codes"] == [0, 0], "GPU errors")
        require(min(z[0] for obs in usage["observations"] for z in obs[1:]) >= 4096, "runtime memory")
        require(min(r["free_mib"] for r in chosen) >= 32768, "start memory")
        slots = {}
        for r in rows:
            q = items[r["id"]]
            a, rep = r["a"], r["rep"]
            require(r["ds"] == q["ds"] and phase == q["split"] == r["split"], "split")
            require(r["input"] == q["prompt_sizes"][a//2], "prompt sizes")
            require(1 <= r["out"] <= 1024 and (r["stop"] == "eos" or
                    r["stop"] == "length" and r["out"] == 1024), "stopping")
            for v in ("v0", "v1"):
                require(r[v] == int(r[v+"_status"] == "correct"), "class")
            k = r["key"]
            require(k.startswith(f"{phase}-{rep}-{q['ds']}-") and k.endswith("-"+NAMES[a]), "batch")
            slots[r["id"], rep, a] = [r["v0"], r["input"]+r["out"], r["v1"], r["out"], r["stop"]=="length"]
            batches.setdefault(k, []).append(r)
        records[phase] = np.array([slots[k, rep, a] for k in keys[phase]
                                   for rep in range(2) for a in range(4)]).reshape(n, 2, 4, 5)
        totals[phase] = dict(n=n*8, tokens=sum(r["out"] for r in rows))
    require(devices[0] == devices[1] and len(set(devices[0])) == 2, "device binding")
    require(sum(get(p+"_resources")["wall_s"] for p in ("fit","test")) <= 3600, "time")
    require(len(batches) == len(set(number("batch", k) for k in batches)) == 64, "streams")
    for key, rows in batches.items():
        stamp = get(key)
        require(stamp["batch_seed"] == number("batch", key), "stream")
        require(stamp["out"] == sum(r["out"] for r in rows), "tokens")
        require(stamp["total_input"] == sum(r["input"] for r in rows), "inputs")
        require(stamp["steps"] == max(r["out"] for r in rows), "static padding")
        require(stamp["reserved"] <= 24*2**30, "allocator")
        require(sorted(r["pos"] for r in rows) == list(range(64)), "batch coordinates")
    dual = {d: check_weights(t, fit[d]) for d, t in zip(DS, np.split(records["fit"], 2))}
    sent = get("choices")
    drawn = {(r["id"], r["rep"]): r["selected"] for r in sent}
    require(len(drawn) == len(sent) == 768, "decision coverage")
    for (k, r), picks in drawn.items():
        u = (number("choice", k, r) // 128) / 2**53
        for name, w in fit[items[k]["ds"]]["weights"].items():
            expected = min(sum(u >= sum(w[:j]) for j in range(1,5)), 3)
            require(picks[name] == expected, "decision mismatch")
    results = json.loads((folder / "results.json").read_bytes())
    rng = np.random.Generator(np.random.PCG64(number("bootstrap")))
    ix = np.column_stack([rng.integers(192, size=(10000, 192))+offset for offset in (0, 192)])
    checks = 0
    for mode, v in itertools.product(("expected", "drawn"), ("v0", "v1")):
        result = results[mode][v]
        score = {}
        for name, record in result["policies"].items():
            empirical = []
            for k, row in zip(keys["test"], records["test"]):
                if mode == "expected":
                    z = np.dot(fit[items[k]["ds"]]["weights"][name], row.mean(0))
                else:
                    z = sum(row[r, drawn[k, r][name]] for r in range(2))/2
                empirical.append(z)
            x = np.array(empirical)
            score[name] = x[:, [0 if v == "v0" else 2, 1]]
            close([record["all"][k] for k in ("success", "cost", "out", "length")],
                  [*score[name].mean(0), *x[:, 3:].mean(0)])
        for key, targets in (("KL_minus", [("KL", a) for a in score if a != "KL"]),
                             ("versus_standard", [(a, "standard") for a in score if a != "standard"])):
            for a, b in targets:
                delta = score[a] - score[b]
                e = result[key][b if key == "KL_minus" else a]
                close(delta.mean(0), [e["success_delta"], e["cost_delta"]])
                close(-delta[:, 1].sum()/score[b][:, 1].sum(), e["saving"])
                require(int((delta[:, 0] < -1e-12).sum()) == e["worse"], "loss count")
                checks += 1
        pair = score["KL"] - score["standard"]
        main = result["KL_minus"]["standard"]
        samples = pair[ix].mean(1)
        close(np.percentile(samples, [2.5, 97.5], axis=0).T, [main["success_ci"], main["cost_ci"]])
        close(np.percentile(-samples[:,1]/score["standard"][:,1][ix].mean(1), [2.5, 97.5]),
              main["saving_ci"])
    return dict(result="PASS", coverage=totals, devices=2, batches=len(batches), dual=dual,
                paired_mean_comparisons=checks, bootstrap_comparisons=4, committed_decisions=len(sent),
                tolerance=1e-10, quadratic_tolerance=1e-7)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2, sort_keys=True))
