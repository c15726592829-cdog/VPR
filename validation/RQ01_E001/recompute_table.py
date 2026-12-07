"""Independently reproduce the frozen E001 frontier and coverage from public evidence."""

import csv
from pathlib import Path

from experiments.CAL01.provenance import read_json
from experiments.E001.analyze_results import analyze
from experiments.E001.coverage import ESTIMANDS
from experiments.E001.estimate_frontier import estimate
from experiments.E001.formal import FORMAL, validate_design
from validation.RQ01_CAL01.recompute_table import residual
from vpr.io import read_config


FOLDER = Path(__file__).resolve().parent


def main():
    config = read_config(FORMAL)
    validate_design(config)
    prefixes = read_json(FOLDER / "prefix_summary.json")
    if "prefixes" not in prefixes:
        raise SystemExit("The formal E001 run has not produced a completed public table.")
    planned = [
        row | {"prefix_token_ids": [0] * row["prefix_tokens"] if row["constructed"] else None}
        for row in prefixes["prefixes"]
    ]
    if len(planned) != 90:
        raise ValueError("Incomplete planned prefix inventory.")
    with (FOLDER / "rollout_audit.csv").open(encoding="utf-8", newline="") as file:
        records = [
            row | {key: int(row[key]) for key in ("seed", "rollout_id", "generated_tokens", "prefix_tokens")}
            for row in csv.DictReader(file)
        ]
    expected = read_json(FOLDER / "performance.json")["rollout_count"]
    if len(records) != expected:
        raise ValueError("Incomplete public rollout inventory.")
    frontier = read_json(FOLDER / "frontier_summary.json")
    coverage = read_json(FOLDER / "coverage_summary.json")
    for label in ("V0", "V1"):
        normalized = []
        for row in records:
            decision = row[label + "_correct"]
            boolean = {"True": True, "False": False}.get(decision)
            if boolean is None:
                raise ValueError("Malformed public correctness field.")
            normalized.append(row | {"correct": boolean,
                                     "verification_status": row[label + "_verification_status"]})
        observed = list(estimate(config, planned, normalized, require_complete=True))
        frontier_error = residual(observed, frontier[label])
        clusters = analyze(config, observed)["by_conditional_kl_nats"]
        levels = {k: {mode: value[mode]["coverage"] for mode in ESTIMANDS} for k, value in clusters.items()}
        cover_error = residual(levels, coverage[label])
        print(f"{label}: {len(records)} records, {len(planned)} planned slots. "
              f"Max residual: frontier {frontier_error:.8g}, coverage {cover_error:.8g}.")


if __name__ == "__main__":
    main()
