"""Replay the same synthetic samples with the historical uncapped empirical policy."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from research.S2_finite_sampling.finite_tilt import sample_counts, solve
from research.S2_finite_sampling.T002.experiments import STAGE
from research.S2_finite_sampling.T002.methods import evaluate, normalize
from vpr.frontier import SuccessCosts


HERE = Path(__file__).resolve().parent


def historical(x, raw, delta):
    t = np.zeros(len(raw))
    if delta == 0.:
        return t
    roots, state, _ = solve(x, raw, delta)
    interior = state == "interior"
    t[interior] = roots[interior]

    @lru_cache
    def saturated_proxy(row):
        counts = np.asarray(row)
        occupied = counts > 0
        return SuccessCosts(x[occupied], counts[occupied]).solve(delta).frozen_u

    for i in np.flatnonzero(state == "saturated"):
        t[i] = saturated_proxy(tuple(raw[i]))
    return t


def replay(config, frozen_cells):
    synthetic = config["synthetic"]
    t001 = json.loads((STAGE / "design.json").read_text(encoding="utf-8"))
    out = {}
    for group, definitions, seed in (
        ("development", t001["synthetic"]["distributions"], synthetic["development_seed"]),
        ("evaluation", synthetic["evaluation_distributions"], synthetic["evaluation_seed"]),
    ):
        by_name = {d["name"]: d for d in definitions}
        rows = frozen_cells[group]
        compare = []
        for cell, seed_sequence in zip(rows, np.random.SeedSequence(seed).spawn(len(rows)), strict=True):
            d = by_name[cell["distribution"]]
            rng = np.random.default_rng(seed_sequence.spawn(2)[0])
            options = {"m": cell["m"]} if "m" in cell else {"g": cell["g"], "success": cell["p_success"]}
            prob = np.array(d["probability"])
            cost = np.array(d["cost"])
            counts = sample_counts(rng, prob, cell["repetitions"], **options)
            assert int(np.sum(counts.sum(axis=1) == 0)) == cell["zero_success"]
            x, mass = normalize(cost, counts, cell["bounds"])
            _, law = normalize(cost, prob, cell["bounds"])
            t = historical(x, mass, cell["delta"])
            width = np.ptp(cell["bounds"])
            kl, gain, _ = evaluate(x, law, t, width)
            budget = cell["delta"]
            tol = config["method"]["tie_tol"]
            margin = config["method"]["strict_margin"]
            optimal = cell["oracle_gain"]
            compare.append({
                "distribution": cell["distribution"], "alpha": cell["alpha"], "delta": budget, **options,
                "n": cell["repetitions"], "uncapped_over": float(np.mean(kl > budget + tol)),
                "uncapped_over_margin": float(np.mean(kl > budget + margin + tol)),
                "uncapped_gain": float(np.mean(gain)),
                "uncapped_gain_divided_by_capped_oracle": float(np.mean(gain)) / optimal if optimal > 0. else None,
                "t_above_registered_cap": int(np.sum(t > config["method"]["t_cap"])),
                "capped_over": cell["methods"]["empirical_root"]["over_budget_rate"],
                "capped_gain": cell["methods"]["empirical_root"]["gain"]["mean"],
            })
        out[group] = compare
    return out


def historical_e001(config):
    source = json.loads((HERE.parent / "RQ02_T001/finite_sample_summary.json").read_text(encoding="utf-8"))
    out = {}
    width = float(np.ptp(config["e001"]["bounds"]))
    for label, v in source["verifiers"].items():
        out[label] = {}
        for g, stats in v["scales"].items():
            rows = [r for r in v["prefixes_by_scale"][g] if r["drift"] is not None]
            out[label][g] = {
                "historical_dual_batch_estimable": stats["dual_batch_estimable"],
                "historical_over_target": stats["over_target"],
                "historical_over_target_plus_margin": stats["over_target_plus_margin"],
                "historical_fixed_tilt_relative_gain_question_mean": stats["fixed_relative_question_mean"],
                "historical_A_t_above_T002_cap": sum(r["A"]["u"] * width > config["method"]["t_cap"] for r in rows),
            }
    return out


if __name__ == "__main__":
    config = json.loads((STAGE / "T002/design.json").read_text(encoding="utf-8"))
    cells = json.loads((HERE / "numerical_results.json").read_text(encoding="utf-8"))
    result = {"status": "SUPPLEMENTAL_UNCAPPED_REFERENCE", **replay(config, cells),
              "historical_e001": historical_e001(config)}
    print(json.dumps(result, indent=2))
