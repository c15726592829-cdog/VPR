import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

from experiments.E001.calibrate_verifier import draw_calibration_sample
from vpr.io import read_config


def make_rollouts():
    questions = [{"dataset": d, "question_id": f"{d}:q", "question": "Synthetic only"} for d in ("gsm8k", "math")]
    records = []
    cases = [
        ("gsm8k", 127, "correct", "eos"),
        ("gsm8k", 129, "incorrect", "eos"),
        ("gsm8k", 512, "answer_missing", "length"),
        ("math", 32, "answer_unparseable", "eos"),
        ("math", 390, "verification_timeout", "length"),
        ("math", 210, "incorrect", "eos"),
    ]
    for i, (dataset, count, status, finish) in enumerate(cases):
        for j in range(6):
            records.append({"dataset": dataset, "question_id": f"{dataset}:q", "run_id": "synthetic-test",
                            "prefix_id": "P0", "batch_id": "A", "rollout_id": 6*i+j,
                            "generated_tokens": count, "verification_status": status,
                            "correct": status == "correct", "finish_reason": finish,
                            "response_text": "Synthetic response", "ground_truth": "1",
                            "u": 10, "importance_weight": .75, "gain": 200})
    return questions, records


def test_calibration_strata_weights_and_blind_fields():
    cfg = read_config("experiments/E001/config.yaml")
    questions, records = make_rollouts()
    blind, linkage = draw_calibration_sample(cfg, questions, records)
    assert len(blind) == len(linkage) == 24
    assert (blind, linkage) == draw_calibration_sample(cfg, questions, reversed(records))
    assert all(row["sampling_weight"] == 1.5 and row["inclusion_probability"] == 4/6 for row in linkage)
    assert any(item["stratum"][2:] == ["math_symbolic_failure", "length"] for item in linkage)
    assert {item["stratum"][1] for item in linkage} == {"<128", "[128,384)", ">=384"}
    assert {row["review_id"] for row in blind} == {row["review_id"] for row in linkage}
    validator = Draft202012Validator(json.loads(Path("results/E001/calibration_review_item.schema.json").read_text()))
    for row in blind:
        validator.validate(row)
        assert set(row) == {"review_id", "question", "response_text", "ground_truth"}
    with pytest.raises(ValueError, match="Duplicate rollout"):
        draw_calibration_sample(cfg, questions, records + records[:1])


def test_human_annotation_schema_requires_labels_and_blocks_primary_fields():
    validator = Draft202012Validator(json.loads(Path("results/E001/calibration_annotation.schema.json").read_text()))
    sample = {"review_id": "1"*16, "annotator_id": "unit-test-only", "verdict": "indeterminate",
              "reason_code": "gold_ambiguous", "note": "schema test, synthetic"}
    validator.validate(sample)
    with pytest.raises(ValidationError):
        validator.validate(sample | {"automatic_status": "correct"})
    with pytest.raises(ValidationError):
        validator.validate(sample | {"verdict": "NOT_RUN"})
