"""Exercise all four nested scales on a reproducible CPU-only synthetic inventory."""

from argparse import ArgumentParser
from pathlib import Path

from experiments.CAL01.design import nested_analysis
from experiments.LEN01.prepare import BASELINE
from vpr.io import read_config, seed_for, write_json


def example():
    cfg = read_config(BASELINE)
    cfg["generation"]["rollouts_per_batch"] = 128
    cfg["analysis"].update(conditional_bootstrap_repetitions=12, clustered_bootstrap_repetitions=48)
    prefixes, records = [], []
    for dataset in ("gsm8k", "math"):
        for q in range(2):
            question = f"synthetic-{dataset}-{q}"
            for p in range(3):
                prefix_id = f"P{p}"
                identity = {"dataset": dataset, "question_id": question, "prefix_id": prefix_id}
                missing = dataset == "math" and q == 1 and p == 2
                prefixes.append(identity | {"prefix_token_ids": None if missing else [1, 2]})
                if missing:
                    continue
                for b, batch in enumerate(("A", "B")):
                    for i in range(128):
                        success = (i + p + b) % (3 + q) != 0 and not (dataset == "math" and p == 1 and i < 14)
                        cost = 60 if p == 0 and i < 16 else 40 + (i * (7 + b) + q + 8 * p) % 130
                        records.append(identity | {"run_id": "synthetic-len01", "batch_id": batch, "rollout_id": i,
                            "seed": seed_for(cfg["base_seed"], "rollout", question, prefix_id, batch, i),
                            "generated_tokens": cost, "finish_reason": "eos", "correct": success,
                            "verification_status": "correct" if success else "incorrect"})
    return cfg, prefixes, records


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config, prefixes, records = example()
    result = nested_analysis(config, prefixes, records)
    paired = result["paired_cross_G"]
    summary = {comparison: {name: {k: value[k] for k in ("common_prefixes", "planned_prefixes",
                "low_plan_coverage", "high_plan_coverage", "paired_plan_coverage",
                "equal_question_mean_high_minus_low", "question_cluster_ci")}
                if "common_prefixes" in value else value
                for name, value in budgets["0.1"].items()}
                for comparison, budgets in paired["comparisons"].items()}
    write_json(args.output, {"kind": "SYNTHETIC_CPU_ONLY", "constructed_prefixes": 11,
                            "planned_prefixes": len(prefixes), "rollouts": len(records),
                            "nested_sizes": list(result["results"]), "independent_replicates": False,
                            "bootstrap": paired["bootstrap"], "primary_budget_paired_metrics": summary})
    print(f"All four nested G scales and {len(paired['comparisons'])} paired comparisons passed on synthetic CPU data.")


if __name__ == "__main__":
    main()
