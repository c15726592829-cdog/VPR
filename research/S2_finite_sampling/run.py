"""Run VPR-RQ02-T001 using the frozen text-free E001 evidence and CPU only."""

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

from . import calibration, e001, h1_2, synthetic


HERE = Path(__file__).resolve().parent


def write_json(folder, name, data, *, compact=False):
    path = folder / name
    with path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=None if compact else 2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    design = json.loads((HERE / "design.json").read_text(encoding="utf-8"))
    timings = {}
    start = perf_counter()
    numerical = synthetic.run(design["synthetic"])
    write_json(folder, "numerical_results.json", numerical)
    timings["synthetic_seconds"] = perf_counter() - start
    print(f"Synthetic cells completed: {len(numerical['cases'])}", flush=True)

    now = perf_counter()
    inputs = e001.frozen_inputs(design)
    finite = e001.run(design, inputs)
    write_json(folder, "finite_sample_summary.json", finite, compact=True)
    timings["e001_seconds"] = perf_counter() - now
    print(f"E001 rows verified: {finite['rows']}, planned prefixes: {finite['planned']}", flush=True)

    now = perf_counter()
    write_json(folder, "h1_2_sensitivity.json", h1_2.run(design, finite, inputs[0]), compact=True)
    write_json(folder, "calibration_candidate_sample.json", calibration.sample(inputs[2], design["calibration"]))
    timings["h1_2_and_calibration_seconds"] = perf_counter() - now
    timings["total_wall_seconds"] = perf_counter() - start
    write_json(folder, "environment.json", {
        "permission": "CPU_ONLY", "platform": platform.system(), "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "timings": timings,
    })
    print(f"CPU analysis finished in {timings['total_wall_seconds']:.2f} seconds.", flush=True)


if __name__ == "__main__":
    main()
