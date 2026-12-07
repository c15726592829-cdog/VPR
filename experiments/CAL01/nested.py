"""Analyze nested subsets of an existing E001 checkpoint entirely on CPU."""

from argparse import ArgumentParser
from pathlib import Path

from experiments.CAL01.design import SCALES, nested_analysis
from vpr.io import read_config, rows, write_json


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("config", "prefixes", "rollouts", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    if config["experiment_id"] != "VPR-E001":
        parser.error("Use the exact configuration of the E001 checkpoint.")
    full = config["generation"]["rollouts_per_batch"]
    if full not in SCALES:
        parser.error("Expected a reviewed E001 nested size.")
    result = nested_analysis(config, list(rows(args.prefixes)), list(rows(args.rollouts)),
                             scales=[size for size in SCALES if size <= full])
    write_json(args.output, result)


if __name__ == "__main__":
    main()
