"""Recompute all archived partial LEN01 summaries from the text-free CSV."""

from pathlib import Path

from experiments.CAL01.provenance import read_json
from experiments.LEN01.analyze import analyze, read_table
from experiments.LEN01.prepare import load_config
from validation.RQ01_CAL01.recompute_table import residual


def main():
    directory = Path(__file__).resolve().parent
    table = list(read_table(directory / "paired_rollouts_audit.csv"))
    config = load_config()
    expected = read_json(directory / "pairing_summary.json")
    if len(table) != config["max_requests"]:
        raise ValueError("The audit CSV lacks planned rollout slots.")
    results = analyze(table, config["conditional_kl_nats"], expected["LEN01"])
    max_error = max(residual(data, read_json(directory / (name + ".json"))) for name, data in results.items())
    real = sum(row["record_status"] == "OBSERVED" for row in table)
    print(f"Verified all {len(results)} summaries from {len(table)} planned, {real} observed slots.")
    print(f"Maximum absolute floating-point residual: {max_error:.10g}.")


if __name__ == "__main__":
    main()
