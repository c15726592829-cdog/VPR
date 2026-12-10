"""Execute the registered RQ03-T001 CPU-only toy calculations."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
import torch

from research.S2_finite_sampling.run import write_json
from .candidate_replay import plan_replay
from .experiments import run


HERE = Path(__file__).resolve().parent


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    config = json.loads((HERE / "design.json").read_text(encoding="utf-8"))
    start = perf_counter()
    exact, finite = run(config)
    checks = config["tolerances"]
    cases = exact["exact"]
    for case in config["cases"]:
        values = cases[case["name"]]
        for key in ("ad_max_score_error", "ad_max_F_error", "ad_max_g_error", "ad_max_b_error"):
            value = values[key]
            if value is not None and value > checks["AD_abs"]:
                raise ArithmeticError(f"CPU AD identity check failed: {case['name']} {key}")
        for kind, fit in values["directions"].items():
            kkt = fit["kkt"]
            if max(kkt[k] for k in ("whitened_stationarity", "whitened_primal", "whitened_complementarity",
                                    "whitened_dual_sign", "objective_identity")) > checks["KKT_abs"]:
                raise ArithmeticError(f"KKT check failed: {case['name']} {kind}")
            balance = fit["L_metric_balance"]
            if balance is not None and abs(balance) > checks["energy_identity_abs"]:
                raise ArithmeticError(f"Projection energy balance failed: {case['name']} {kind}")
        for kind, row in values["directional_checks"].items():
            for key, bound in (("p_prime", checks["derivative_abs"]), ("mu_prime", checks["derivative_abs"]),
                               ("KL_curvature", checks["KL_curvature_abs"])):
                target = row["analytic"][key]
                if target is not None and abs(row["finite_difference"][key] - target) > bound:
                    raise ArithmeticError(f"Finite difference failed: {case['name']} {kind} {key}")
    write_json(args.out, "numerical_results.json", {"status": "EXECUTED", **exact})
    write_json(args.out, "projection_summary.json", {"status": "EXECUTED", "design": config["finite_sample"],
                                                     "cases": finite}, compact=True)
    write_json(args.out, "candidate_replay_inventory.json", plan_replay(config))
    write_json(args.out, "environment.json", {
        "scope": "CPU_ONLY", "platform": platform.system(), "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
        "tensor_device": "cpu", "threads": torch.get_num_threads(), "model_generation_requests": 0,
        "model_weights_loaded": 0, "CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES"),
        "elapsed": perf_counter() - start,
    })
    print(f"{len(config['cases'])} exact toys, {len(exact['nested'])} nested levels.", flush=True)
    print(f"{len(finite)} finite-sample cells, {sum(x['repeats'] for x in finite)} independent A/B pairs.", flush=True)
    print("S3 CPU calculation and read-only replay inventory completed.", flush=True)


if __name__ == "__main__":
    main()
