"""Recompute PRE01 V0 and V1 frontiers using only committed, text-free data."""

import csv
import json
import math
from pathlib import Path

from experiments.CAL01.replay import PREFIX, frontier_by_prefix, key


DIRECTORY = Path(__file__).resolve().parent
ABSOLUTE_TOLERANCE = 1e-9
RELATIVE_TOLERANCE = 1e-11


def residual(actual, expected):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Recomputed dictionary fields differ from the archive.")
        return max((residual(actual[k], v) for k, v in expected.items()), default=0.)
    if isinstance(expected, list):
        return max((residual(a, e) for a, e in zip(actual, expected, strict=True)), default=0.)
    if isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=RELATIVE_TOLERANCE, abs_tol=ABSOLUTE_TOLERANCE):
            raise ValueError(f"Recomputed floating-point value {actual} differs from {expected}.")
        return abs(actual - expected)
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"Recomputed value {actual} differs from {expected}.")
    return 0.


def main():
    def boolean(value):
        if value not in ("True", "False"):
            raise ValueError("Expected a CSV Boolean literal.")
        return value == "True"

    with (DIRECTORY / "pre01_rollouts_audit.csv").open(encoding="utf-8", newline="") as file:
        table = [row | {"rollout_id": int(row["rollout_id"]), "generated_tokens": int(row["generated_tokens"]),
                        "V0_correct": boolean(row["V0_correct"]), "V1_correct": boolean(row["V1_correct"])}
                 for row in csv.DictReader(file)]
    archived = json.loads((DIRECTORY / "kl_drift_diagnostics.json").read_text(encoding="utf-8"))
    prefixes = {key(row, PREFIX) for row in table}
    if (len(table) != 288 or len(prefixes) != 18
            or len({row["anonymous_rollout_id"] for row in table}) != len(table)
            or len({key(row) for row in table}) != len(table)):
        raise ValueError("Unexpected PRE01 coverage or duplicate identities.")
    for version, reference in (("V0", "per_prefix"), ("V1", "V1_per_prefix")):
        recalculated = frontier_by_prefix(table, prefixes, version)
        error = residual(recalculated, archived[reference])
        print(f"{version}: PASS. Maximum absolute residual {error:.8g}. "
              f"Tolerances abs={ABSOLUTE_TOLERANCE:.1g}, rel={RELATIVE_TOLERANCE:.1g}.")


if __name__ == "__main__":
    main()
