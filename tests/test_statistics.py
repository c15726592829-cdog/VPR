import numpy as np
import pytest

from experiments.E001.construct_prefixes import construct
from experiments.E001.run import validate_approval
from experiments.E001.run_smoke_test import SyntheticReference
from pathlib import Path
from vpr.io import read_config
from vpr.statistics import clustered_summary, conditional_intervals, cross_validated_predictions, wilson


def test_question_cluster_and_stratum_coverage():
    repeated = [("gsm8k", "q1", 1.0)] * 100
    items = repeated + [("gsm8k", "q2", 3.0), ("math", "q3", 2.0), ("math", "q4", None)]
    outcome = clustered_summary(items, 512, .95, np.random.default_rng(2))
    assert outcome == {"questions": 3, "point": 2., "ci": None}
    outcome = clustered_summary(items + [("math", "q4", 4.0)], 512, .95, np.random.default_rng(2))
    assert outcome["questions"] == 4 and outcome["point"] == 2.5
    assert outcome["ci"][0] < 2.5 < outcome["ci"][1]


def test_conditional_interval_and_wilson_degeneracies():
    assert wilson(0, 0, .95) is None
    assert wilson(0, 10, .95)[0] == pytest.approx(0.)
    assert conditional_intervals([1], 2., 32, .95, np.random.default_rng(2)) is None
    assert conditional_intervals([0, 0], 2., 32, .95, np.random.default_rng(2))["relative_gain"] is None


def test_predictor_heldout_question_not_seen_twice():
    rows = [dict(question_id=f"q{i}", prefix_id=str(j), observed=6. if i == 0 else 1.,
                 mean=8., success_probability=.5, variance=1., cap=512)
            for i in range(5) for j in range(3)]
    fitted = cross_validated_predictions(rows, {f"q{i}": i for i in range(5)})
    held = [r for r in fitted if r["question_id"] == "q0"]
    assert len(held) == 3
    assert all(r["predictions"]["Reference"] == pytest.approx(1.) for r in held)


def test_prefix_candidate_selection_preserves_missing_rows():
    class SameReference(SyntheticReference):
        def __call__(self, prefix, seed, decoding):
            return super().__call__(prefix, 1, decoding)

    cfg = read_config("experiments/E001/config.yaml")
    records = list(construct(cfg, [{"question": "test", "question_id": "qid"}], SameReference()))
    assert sum("kind" in row for row in records) == 4
    p0, p1, p2 = [row for row in records if "prefix_id" in row]
    assert len(p1["prefix_token_ids"]) - len(p0["prefix_token_ids"]) == 64
    assert p2["prefix_id"] == "P2" and p2["prefix_token_ids"] is None


def test_approval_guard_rejects_current_draft():
    path = Path("experiments/E001/config.yaml")
    with pytest.raises(SystemExit, match="approve"):
        validate_approval(path, read_config(path), "invalid")
