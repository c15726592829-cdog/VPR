"""Offline policy evaluation. No text, weight, gold or GPU access."""
import csv
import sys
from pathlib import Path

import numpy as np

from common import CFG, DATA, check, file_sha, obj, save, seed, table
from policy import fit, lock


def interval(draws):
    return np.quantile(draws, [.025, .975], method="linear").tolist()


def decide(ds, dc, s_lo, c_hi):
    if ds < 0 or dc >= 0:
        return "NOT_MET"
    return "SUPPORTED" if s_lo >= 0 and c_hi < 0 else "INSUFFICIENT_EVIDENCE"


def counts():
    n = CFG["splits"]["test"]
    b = CFG["bootstrap"]
    rng = np.random.default_rng(seed("bootstrap"))
    freq = np.zeros((b, 2*n), dtype=np.int16)
    for k in range(2):
        picks = rng.integers(n, size=(b, n))
        np.add.at(freq, (np.arange(b)[:, None], n*k + picks), 1)
    return freq.astype(float) / (2*n)


def aggregate(x, w):
    return np.sum(x * w, axis=2)


def summary(arr, weights, verifier):
    s = arr[verifier]
    result = {k: aggregate(arr[k], weights) for k in ("input", "out", "cost", "length")}
    result["success"] = aggregate(s, weights)
    result["successful_cost_mass"] = aggregate(arr["cost"] * s, weights)
    return result


def means(m, ix):
    result = {k: float(v[ix].mean()) for k, v in m.items()}
    den = result["success"]
    result["cost_per_success"] = result["cost"] / den if den else None
    result["conditional_cost"] = result["successful_cost_mass"] / den if den else None
    return result


def compare(m, ref, freq):
    s0 = ref["success"].mean(1)
    s1 = m["success"].mean(1)
    c0 = ref["cost"].mean(1)
    c1 = m["cost"].mean(1)
    delta = s1 - s0
    ds = float(delta.mean())
    dc = float((c1-c0).mean())
    boot = freq @ np.column_stack((s1-s0, c1-c0, c0))
    left, right = interval(boot[:, 0]), interval(boot[:, 1])
    shared = (s1 > 0) & (s0 > 0)
    within = conditional = residual = None
    if s0.sum() > 0 and s1.sum() > 0:
        m0, m1 = [v["successful_cost_mass"].mean(1) for v in (ref, m)]
        conditional = float(m1.sum()/s1.sum() - m0.sum()/s0.sum())
        if shared.any():
            within = float(np.average(m1[shared]/s1[shared] - m0[shared]/s0[shared], weights=s0[shared]))
            residual = conditional - within
    return dict(success_delta=ds, cost_delta=dc, saving=float(-dc/c0.mean()),
                success_ci=left, cost_ci=right, saving_ci=interval(-boot[:, 1]/boot[:, 2]),
                decision=decide(ds, dc, left[0], right[1]),
                worse=int((delta < -1e-12).sum()), better=int((delta > 1e-12).sum()),
                mean_shortfall=float(np.maximum(0, -delta).mean()), worst=float(delta.min()),
                shared_success_questions=int(shared.sum()), conditional_delta=conditional,
                within_common_success=within, composition_remainder=residual)


def run(folder):
    path = folder / "export"
    for name, digest in obj(path / "commitment.json").items():
        check(file_sha(path / name) == digest, "deployment lock")
    fitted = obj(path / "policies.json")
    repeat = fit(obj(path / "fit.json"))
    for ds in DATA:
        for name, weights in fitted[ds]["weights"].items():
            check(np.allclose(weights, repeat[ds]["weights"][name], rtol=0, atol=1e-12), "refit")
    choices = obj(path / "choices.json")
    check(choices == lock(fitted, obj(path / "roster.json")), "decision lock")
    selected = {(r["id"], r["rep"]): r["selected"] for r in choices}
    ids, data = table(obj(path / "test.json"), "test")
    check({q for _, q in ids} == {r["id"] for r in choices}, "test denominator")
    freq = counts()
    groups = {"all": slice(None), "rep0": (slice(None), 0), "rep1": (slice(None), 1)}
    groups.update({d: np.array([ds == d for ds, _ in ids]) for d in DATA})
    out, paired = {}, []
    for mode in ("expected", "drawn"):
        all_w = {}
        for name in fitted[DATA[0]]["weights"]:
            if mode == "expected":
                all_w[name] = np.array([fitted[ds]["weights"][name] for ds, _ in ids])[:, None, :]
            else:
                all_w[name] = np.eye(4)[[[selected[k, r][name] for r in range(2)] for _, k in ids]]
        out[mode] = {}
        for verifier in ("v0", "v1"):
            measures = {name: summary(data, w, verifier) for name, w in all_w.items()}
            results = {name: {g: means(m, ix) for g, ix in groups.items()}
                       for name, m in measures.items()}
            out[mode][verifier] = dict(policies=results,
                KL_minus={name: compare(measures["KL"], ref, freq) for name, ref in measures.items()
                          if name != "KL"},
                versus_standard={name: compare(m, measures["standard"], freq) for name, m in measures.items()
                                 if name != "standard"})
            for i, (ds, k) in enumerate(ids):
                paired.append([ds, k, mode, verifier] +
                              [float(measures[name][v][i].mean()) for name in ("standard", "KL")
                               for v in ("success", "cost")])
    with (folder / "per_question.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["dataset", "question_id", "estimator", "label", "standard_s", "standard_c",
                         "kl_s", "kl_c"])
        writer.writerows(paired)
    save(folder / "results.json", out)
    return out


if __name__ == "__main__":
    print(run(Path(sys.argv[1]))["expected"]["v0"]["KL_minus"]["standard"])
