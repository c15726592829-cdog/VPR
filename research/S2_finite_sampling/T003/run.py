"""Run registered CPU experiment and numerical validation."""

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from ..run import write_json
from .crosscheck import validation
from .experiments import experimental_e001, sharp_value, synthetic


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=("numerical", "synthetic", "E001", "all"), default="all")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((HERE / "design.json").read_text(encoding="utf-8"))
    start = perf_counter()
    stages = {}
    if args.only in ("numerical", "all"):
        t = perf_counter()
        rows = validation(config["method"])
        write_json(out, "numerical_results.json", {"status": "EXECUTED", "primal_crosschecks": rows})
        print(f"Independent primal validation: {len(rows)} cases.", flush=True)
        stages["numerical"] = perf_counter() - t
    sharp = sharp_value(config["method"])
    if args.only in ("E001", "all"):
        t = perf_counter()
        evidence = experimental_e001(config, sharp)
        write_json(out, "dual_certificate_summary.json", evidence, compact=True)
        print(f"E001: {evidence['rollouts']} rows, {evidence['planned_prefixes']} planned prefixes.", flush=True)
        stages["E001"] = perf_counter() - t
    if args.only in ("synthetic", "all"):
        t = perf_counter()
        results = synthetic(config, sharp)
        write_json(out, "risk_utility_summary.json", {
            "status": "EXECUTED", "seed": config["synthetic"]["seed"], "method": config["method"],
            "sharp_t": sharp, "criteria": config["preconditions"], "cells": results,
        }, compact=True)
        print(f"Independent synthetic evaluation: {len(results)} cells, {sum(c['n'] for c in results)} repeats.", flush=True)
        stages["synthetic"] = perf_counter() - t
    write_json(out, "environment.json", {"execution": "CPU_ONLY", "platform": platform.system(),
                                       "python": platform.python_version(), "numpy": np.__version__,
                                       "scipy": scipy.__version__, "seconds": stages,
                                       "elapsed": perf_counter() - start})
    print("Registered CPU run completed.", flush=True)


if __name__ == "__main__":
    main()
