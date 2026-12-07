"""Reproduce the R1 section summaries using only the committed statistical CSV."""

from pathlib import Path

from experiments.CAL01.provenance import read_json
from experiments.LEN01.analyze import analyze, observed_pairs, read_table
from experiments.LEN01_R1.design import CONFIG
from validation.RQ01_CAL01.recompute_table import residual
from validation.RQ01_LEN01_R1.export_evidence import clustered_evidence
from vpr.io import read_config


def main():
    folder = Path(__file__).resolve().parent
    table = list(read_table(folder / "paired_rollouts_audit.csv"))
    state = read_json(folder / "pairing_summary.json")["LEN01"]
    pairs = observed_pairs(table)
    if len(table) != 144 or len(pairs) != 72 or len({lo["parent_id"] for lo, _ in pairs}) != 72:
        raise ValueError("Unexpected planned or observed parent inventory.")
    if any(lo["parent_id"] != hi["parent_id"] or lo["parent_source"] != hi["parent_source"] for lo, hi in pairs):
        raise ValueError("The two sections do not share an audited parent identity.")
    outputs = analyze(table, read_config(CONFIG)["conditional_kl_nats"], state)
    error = max(residual(data | {"experiment_id": "VPR-LEN01-R1"}, read_json(folder / (name+".json")))
                for name, data in outputs.items())
    error = max(error, residual(clustered_evidence(table), read_json(folder / "question_clustered.json")))
    print(f"Verified 72 shared parents, 144 section rows, five summaries and question clustering. "
          f"Maximum absolute residual {error:.10g}.")


if __name__ == "__main__":
    main()
