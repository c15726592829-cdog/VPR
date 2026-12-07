"""CPU-only synthetic check of selection, prefix construction, dual batches and analysis."""

import json
from pathlib import Path
import tempfile

from jsonschema import Draft202012Validator

from experiments.E001.analyze_results import analyze
from experiments.E001.construct_prefixes import construct
from experiments.E001.estimate_frontier import estimate
from experiments.E001.generate_rollouts import generate
from experiments.E001.prepare_data import select_questions
from experiments.E001.verify_answers import verify_rollouts
from vpr.io import read_config, rows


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


def exercise(directory):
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
    frontier = list(estimate(config, prefixes, verified))
    summary = analyze(config, frontier)
    assert len(verified) == 432 and len(chunks) == 36 and len(frontier) == 18
    assert any(point["validation_B"] for row in frontier for point in row["frontier"])
    assert all(result["experimental_conclusion"] is None for result in summary["by_conditional_kl_nats"].values())
    return {
        "input": "synthetic",
        "questions": len(questions),
        "prefix_references": len(artifacts) - len(prefixes),
        "prefixes": len(prefixes),
        "batches": len(chunks),
        "verified_rollouts": len(verified),
        "frontier_rows": len(frontier),
        "model_downloaded_or_loaded": False,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as directory:
        print(json.dumps(exercise(directory)))
