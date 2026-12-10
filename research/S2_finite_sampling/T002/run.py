"""Run the T002 preregistered CPU analysis using frozen text-free E001 evidence."""

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from ..e001 import frozen_inputs
from ..run import write_json
from .experiments import evaluate_e001, exact, lower_bound, synthetic
from .methods import GUARANTEES


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = json.loads((HERE / "design.json").read_text(encoding="utf-8"))
    t001 = json.loads((HERE.parent / "design.json").read_text(encoding="utf-8"))
    timings = {}
    ts = perf_counter()
    data = exact(config["exact"])
    write_json(args.out, "exact_enumeration.json", data)
    timings["enumeration_seconds"] = perf_counter() - ts
    print(f"Exact binary enumeration: {1 + len(data['additional_grid'])} cases.", flush=True)
    ts = perf_counter()
    samples = synthetic(config)
    cases = lower_bound(config["lower_bound"], config["method"]["t_cap"])
    write_json(args.out, "numerical_results.json",
               {"design": config["synthetic"], "guarantee_types": GUARANTEES,
                "lower_bound_cases": cases, **samples}, compact=True)
    timings["synthetic_seconds"] = perf_counter() - ts
    print(f"Synthetic CPU cells: {sum(map(len, samples.values()))}.", flush=True)
    ts = perf_counter()
    e001 = evaluate_e001(config, frozen_inputs(t001))
    write_json(args.out, "risk_control_summary.json",
               {"status": "EXECUTED_EXPLORATORY_E001", "guarantee_types": GUARANTEES, **e001}, compact=True)
    timings["e001_seconds"] = perf_counter() - ts
    write_json(args.out, "environment.json",
               {"execution": "CPU_ONLY", "platform": platform.system(), "python": platform.python_version(),
                "numpy": np.__version__, "scipy": scipy.__version__, "wall_times": timings})
    print(f"E001 inputs verified: {e001['rollouts']} paths, {e001['planned_prefixes']} prefixes.", flush=True)


if __name__ == "__main__":
    main()
