"""CPU-only synthetic check of selection, prefix construction, dual batches and analysis."""

import argparse
import json
from pathlib import Path
import tempfile

from jsonschema import Draft202012Validator

from experiments.E001.analyze_results import analyze
from experiments.E001.calibrate_verifier import draw_calibration_sample
from experiments.E001.construct_prefixes import construct
from experiments.E001.estimate_frontier import estimate
from experiments.E001.generate_rollouts import generate
from experiments.E001.prepare_data import select_questions
from experiments.E001.verify_answers import verify_rollouts
from vpr.io import read_config, rows, write_json


ROOT = Path(__file__).resolve().parents[2]


class SyntheticReference:
    def prompt_ids(self, prompt):
        return [101, len(prompt), 102]

    def render(self, token_ids):
        return "synthetic reasoning"

    def __call__(self, prefix, seed, decoding):
        cap = decoding["max_new_tokens"]
        if cap == 65:
            tokens = [10 + seed % 130000] + [7] * 64
        else:
            tokens = [7] * (11 + seed % 31) + [151645]
        return {
            "generated_token_ids": tokens,
            "response_text": f"Only synthetic data. \\boxed{{{7 if seed % 3 else 8}}}",
            "finish_reason": "length" if cap == 65 else "eos",
            "elapsed_seconds": 0.0,
        }


def exercise(directory, evidence_sample=None):
    config = read_config(ROOT / "experiments/E001/config.yaml")
    config["datasets"] = {"gsm8k": config["datasets"]["gsm8k"] | {"count": 6}}
    config["generation"]["rollouts_per_batch"] = 12
    config["analysis"] |= {"conditional_bootstrap_repetitions": 32, "clustered_bootstrap_repetitions": 64}
    shard = next(iter(config["datasets"]["gsm8k"]["files"]))
    questions = select_questions(config, {
        ("gsm8k", shard): [{"question": f"Synthetic question {i}", "answer": "#### 7"} for i in range(6)]
    })
    reference = SyntheticReference()
    artifacts = list(construct(config, questions, reference))
    prefixes = [row for row in artifacts if "prefix_id" in row]
    chunks = list(generate(config, "smoke-synthetic", prefixes, directory, reference))
    assert list(generate(config, "smoke-synthetic", prefixes, directory, reference)) == chunks
    verified = list(verify_rollouts(row for part in chunks for row in rows(part)))
    schema = json.loads((ROOT / "results/E001/schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    for record in verified:
        validator.validate(record)
    frontier = list(estimate(config, prefixes, verified, require_complete=True))
    summary = analyze(config, frontier)
    assert len(verified) == 432 and len(chunks) == 36 and len(frontier) == 18
    assert any(point["fixed_tilt_B"] and point["independent_frontier_B"] for row in frontier for point in row["frontier"])
    assert all(result["experimental_conclusion"] is None for result in summary["by_conditional_kl_nats"].values())
    missing, incomplete = questions[0]["question_id"], questions[1]["question_id"]
    diagnostic_plan = [
        row | {"prefix_token_ids": None} if (row["question_id"], row["prefix_id"]) == (missing, "P2")
        else row for row in prefixes
    ]
    diagnostic_inventory = [
        row for row in verified
        if (row["question_id"], row["prefix_id"]) != (missing, "P2")
        and (row["question_id"], row["prefix_id"], row["batch_id"], row["rollout_id"]) != (incomplete, "P1", "B", 11)
    ]
    diagnostic = list(estimate(config, diagnostic_plan, diagnostic_inventory))
    stressed = analyze(config, diagnostic)
    budget = str(config["analysis"]["primary_kl_nats"])
    base = summary["by_conditional_kl_nats"][budget]
    stress = stressed["by_conditional_kl_nats"][budget]
    blind, linkage = draw_calibration_sample(config, questions, verified)
    if evidence_sample is not None:
        one_id = blind[0]["review_id"]
        write_json(evidence_sample, {
            "input": "synthetic_only", "formal_experiment": "NOT_RUN", "human_annotation": "NOT_RUN",
            "closed_fixture_example": next(row for row in frontier if row["frontier"][2]["fixed_tilt_B"]),
            "missing_prefix_example": next(row for row in diagnostic if not row["present"]),
            "verified_rollout_example": verified[0],
            "unlabelled_blind_queue_example": blind[0],
            "restricted_linkage_example_synthetic_only": next(row for row in linkage if row["review_id"] == one_id),
        })
    return {
        "input": "synthetic",
        "questions": len(questions),
        "prefix_references": len(artifacts) - len(prefixes),
        "prefixes": len(prefixes),
        "batches": len(chunks),
        "verified_rollouts": len(verified),
        "frontier_rows": len(frontier),
        "stress_verified_rollouts": len(diagnostic_inventory),
        "model_downloaded_or_loaded": False,
        "formal_experiment": "NOT_RUN",
        "primary_conditional_kl_nats": float(budget),
        "coverage_model": summary["theoretical_dual_batch_success_count"],
        "estimands": {
            name: {
                "full": base[name]["coverage"],
                "stress": stress[name]["coverage"],
                "full_matched_pairs": base[name]["H1_3_pairs"],
                "full_effect_and_prediction": base[name]["effect_and_prediction_by_cohort"],
            }
            for name in ("fixed_tilt", "independent_frontier")
        },
        "calibration": {"blinded_items": len(blind), "linkage_items": len(linkage), "annotation_status": "NOT_RUN"},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-sample", type=Path, help="Optional small synthetic-only audit sample.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as directory:
        print(json.dumps(exercise(directory, evidence_sample=args.evidence_sample), allow_nan=False))
