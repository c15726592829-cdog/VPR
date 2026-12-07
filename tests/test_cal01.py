"""CPU regression tests for CAL01 review, replay diagnostics and E001 design."""

import csv
from pathlib import Path

import pytest

from experiments.CAL01.annotations import COLUMNS, review_packet, summarize
from experiments.CAL01.design import nested_analysis, nested_subsets, request_budget
from experiments.CAL01.frontier import diagnose, solve, tilt
from experiments.CAL01.provenance import verify_question_sets
from experiments.CAL01.replay import frontier_by_prefix, paired_deltas, verify_review_sample
from experiments.CAL01.verifier import VERSION, verify_candidate
from experiments.E001.run import make_request_ledger, validate_approval
from experiments.E001.calibrate_verifier import draw_calibration_sample
from experiments.E001.verify_answers import verify_rollouts
from vpr.io import read_config, seed_for, sha256, write_rows


ROOT = Path(__file__).resolve().parents[1]


def labels(path, person, verdicts):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows((rid, person, verdict, "equivalent" if verdict == "CORRECT" else "missing_final",
                          "42" if verdict == "CORRECT" else "", "") for rid, verdict in verdicts)
    return path


def item(rid, pred, n, length, finish="eos"):
    return {"review_id": rid, "automatic_correct": pred, "stratum": ["gsm8k", length, "test", finish],
            "population_count": n, "sample_count": 1, "inclusion_probability": 1/n, "sampling_weight": n}


def test_weighted_matrix_preserves_uncertainty_and_adjudication(tmp_path):
    linkage = [item("a", True, 6, "<128"), item("b", False, 2, "[128,384)"),
               item("c", True, 4, ">=384", "length"), item("d", True, 8, ">=384")]
    a = labels(tmp_path / "1.csv", "R1", [("a", "CORRECT"), ("b", "CORRECT"),
                ("c", "UNCERTAIN"), ("d", "INCORRECT")])
    b = labels(tmp_path / "2.csv", "R2", [("a", "CORRECT"), ("b", "INCORRECT"),
                ("c", "UNCERTAIN"), ("d", "INCORRECT")])
    c = labels(tmp_path / "3.csv", "R3", [("b", "CORRECT")])
    assert summarize(linkage, a, b)["human_metrics"] is None
    result = summarize(linkage, a, b, c, v1={i["review_id"]: False for i in linkage})
    assert result["status"] == "COMPLETE"
    m = result["human_metrics"]["V0"]["all"]
    assert m["false_negative_rate"] == .25
    assert m["false_positive_rate"] == 1
    assert m["uncertain_fraction"] == .2
    assert m["weighted_inter_rater_agreement_before_adjudication"] == .9
    assert m["auto_human_agreement_among_decided"] == 6 / 16
    assert m["weighted_confusion_auto_by_human"]["CORRECT/UNCERTAIN"] == 4
    assert result["human_metrics"]["V0"]["by_stratum_margin"]["finish/length"]["false_negative_rate"] is None
    assert result["human_metrics"]["V1"]["all"]["false_positive_rate"] == 0


def test_labels_reject_duplicate_invalid_and_shared_reviewer(tmp_path):
    linkage = [item("a", True, 3, "<128")]
    assert summarize(linkage)["status"] == "PENDING"
    a = labels(tmp_path / "bad.csv", "R1", [("a", "CORRECT")] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        summarize(linkage, a)
    b = labels(tmp_path / "valid.csv", "R1", [("a", "INCORRECT")])
    with pytest.raises(ValueError, match="distinct"):
        summarize(linkage, b, b)
    with pytest.raises(ValueError, match="probability"):
        summarize([linkage[0] | {"sampling_weight": 6}])


def test_reviewer_packet_escapes_text_and_excludes_labels(tmp_path):
    review_packet([{"review_id": "a", "question": "<script>bad</script>", "ground_truth": "1",
                    "response_text": "tail", "automatic_status": "hidden",
                    "assistant_context": {"assistant_full_text": "headtail", "assistant_prefix_text": "head",
                                          "chat_prompt_text": "prompt"}}], tmp_path)
    html = (tmp_path / "review.html").read_text(encoding="utf-8")
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert "headtail" in html and "tail" in html and "hidden" not in html


def test_review_sample_replay_publishes_only_blind_file_checksums(tmp_path):
    cfg = read_config(ROOT / "experiments/E001/config.yaml")
    question = {"dataset": "gsm8k", "question_id": "q", "question": "One?"}
    ctx = {"chat_prompt_text": "prompt", "assistant_prefix_text": "", "assistant_full_text": "1",
           "chat_prompt_tokens": 3, "assistant_prefix_tokens": 0, "assistant_suffix_tokens": 1}
    row = question | {"run_id": "synthetic", "prefix_id": "P0", "batch_id": "A", "rollout_id": 0,
                      "generated_tokens": 1, "verification_status": "answer_missing", "correct": False,
                      "finish_reason": "eos", "response_text": "1", "ground_truth": "1", "assistant_context": ctx}
    queue, linkage = draw_calibration_sample(cfg, [question], [row])
    raw = tmp_path / "raw"
    write_rows(raw / "calibration/blinded/review_queue.jsonl", queue)
    write_rows(raw / "calibration/restricted/review_linkage.jsonl", linkage)
    reviewer, restricted = tmp_path / "reviewer", tmp_path / "restricted"
    status, evidence = verify_review_sample(raw, cfg, [question], [row], [row | {"V1_correct": True}],
                                            reviewer, restricted)
    assert status["status"] == "PENDING"
    assert evidence["packet_files"]["review.html"] == sha256(reviewer / "review.html")
    assert set(evidence["packet_files"]) == {"review.html", "annotations_template.csv"}
    assert (restricted / "v1_predictions.jsonl").is_file()


@pytest.mark.parametrize(("answer", "status"), [
    (r"An intermediate value is 42. Continue reasoning.", "answer_missing"),
    ("Final answer: 42", "correct"),
    (r"First \boxed{42} is a subtotal. Continue.", "answer_missing"),
    ("Final answer: 42\nFinal answer: 2", "conflicting_final_answers"),
    (r"Final answer: \fbox{\frac{84}{2}}", "correct"),
    (r"Final answer: \boxed{42", "answer_unparseable"),
    ("Final answer: 2, then use 42 as an intermediate value", "answer_unparseable"),
    (r"Final answer: \boxed{2}", "incorrect"),
])
def test_v1_final_extraction(answer, status):
    assert verify_candidate("gsm8k", answer, "42").verification_status == status


def test_v0_v1_version_and_labels_are_isolated():
    raw = {"dataset": "gsm8k", "ground_truth": "42", "response_text": "42}",
           "correct": False, "verification_status": "answer_missing"}
    previous = dict(raw)
    v0 = next(verify_rollouts([raw]))
    v1 = verify_candidate("gsm8k", r"Final answer: \boxed{42}", raw["ground_truth"])
    assert VERSION == "CAL01-V1.0" and not v0["correct"] and v1.correct and raw == previous


def test_paired_frontier_support():
    prefix = "gsm8k", "q1", "P0"
    rows = [dict(zip(("dataset", "question_id", "prefix_id"), prefix)) |
            {"batch_id": batch, "generated_tokens": 10 + i, "V0_correct": i < 2, "V1_correct": i < 1}
            for batch in ("A", "B") for i in range(2)]
    older = frontier_by_prefix(rows, [prefix], "V0")
    newer = frontier_by_prefix(rows, [prefix], "V1")
    changed = paired_deltas(older, newer)["0.1"]["fit_B"]
    assert changed["common_estimable"] == 0
    assert changed["support_counts"]["V0_estimable:True/V1_estimable:False"] == 1


def test_local_kl_and_variance_ratio():
    a, b = [1, 3, 7], [1, 5, 13]
    u = 1e-5
    import numpy as np
    assert tilt(a, u)["kl"] == pytest.approx(np.var(a) * u ** 2 / 2, rel=1e-4)
    d = diagnose(a, b, 1e-5)
    assert d["B_fixed"]["kl"] == pytest.approx(d["B_local_kl_using_target"], rel=.01)
    assert d["classification"] == "within_conservative_10pct_bound"


def test_zero_variance_and_saturation():
    assert diagnose([4, 4], [1, 2], .1)["classification"] == "zero_variance"
    assert solve([4, 4], .1)["ess"] == 2
    assert solve([1, 1, 4], 1)["weights"] == [.5, .5, 0.]
    p = diagnose([99, 100], [1, 1000], .1)
    assert p["classification"] == "B_near_saturation"
    assert p["B_fixed"]["kl"] == pytest.approx(p["B_fixed"]["saturation_kl"])


def sample(config):
    p = {"dataset": "gsm8k", "question_id": "q1", "prefix_id": "P0", "prefix_token_ids": [1]}
    rows = []
    for b in ("A", "B"):
        for i in reversed(range(config["generation"]["rollouts_per_batch"])):
            rows.append({"dataset": p["dataset"], "question_id": p["question_id"], "prefix_id": p["prefix_id"],
                         "run_id": "synthetic", "batch_id": b, "rollout_id": i, "generated_tokens": i + 20,
                         "verification_status": "correct", "correct": True, "finish_reason": "eos",
                         "seed": seed_for(config["base_seed"], "rollout", "q1", "P0", b, i)})
    return p, rows


def test_nested_sampling_order_rng_and_sharing():
    cfg = read_config(ROOT / "experiments/E001/config.yaml")
    cfg["generation"]["rollouts_per_batch"] = 4
    p, rows = sample(cfg)
    subsets = nested_subsets(cfg, [p], rows, scales=(2, 4))
    assert [r["rollout_id"] for r in subsets[2]] == [0, 1, 0, 1]
    assert {r["seed"] for r in subsets[2] if r["batch_id"] == "A"}.isdisjoint(
        r["seed"] for r in subsets[2] if r["batch_id"] == "B"
    )
    assert {r["seed"] for r in subsets[2]} < {r["seed"] for r in subsets[4]}
    with pytest.raises(ValueError, match="seed"):
        nested_subsets(cfg, [p], rows + [rows[0]], scales=(2, 4))
    with pytest.raises(ValueError, match="seed"):
        nested_subsets(cfg, [p], rows[:-1] + [rows[-1] | {"seed": rows[0]["seed"]}], scales=(2, 4))
    with pytest.raises(ValueError, match="constructed"):
        nested_subsets(cfg, [p], rows[:-1], scales=(2, 4))


def test_nested_analysis_is_correlated_and_keeps_estimands():
    cfg = read_config(ROOT / "experiments/E001/config.yaml")
    cfg["generation"]["rollouts_per_batch"] = 32
    cfg["analysis"].update(conditional_bootstrap_repetitions=2, clustered_bootstrap_repetitions=4)
    p, rows = sample(cfg)
    result = nested_analysis(cfg, [p], rows, scales=(16, 32))
    assert not result["independent_replicates"] and result["largest_G_reference_is_empirical"]
    for g, values in result["results"].items():
        group = values["per_prefix"][0]
        assert group["A"]["sample_count"] == int(g)
        assert group["frontier"][0]["fixed_tilt_B"]
        assert group["frontier"][0]["independent_frontier_B"]


def test_formal_draft_and_request_caps(tmp_path):
    path = ROOT / "experiments/E001/config.yaml"
    cfg = read_config(path)
    with pytest.raises(SystemExit, match="approve"):
        validate_approval(path, cfg, "0" * 40)
    limit = request_budget(128, 1024, 30, 90, 4, 65)
    assert limit["rollout_requests"] == 23040
    assert limit["max_total_new_tokens"] == 23040 * 1024 + 120 * 65
    cfg["datasets"] = {"gsm8k": {"count": 1}}
    cfg["prefixes"]["reference_count"] = 1
    ledger = make_request_ledger(cfg, tmp_path)
    calls = []

    def backend(prefix, seed, decoding):
        calls.append(seed)
        return {"generated_token_ids": [5], "elapsed_seconds": .01}

    reference = ledger.wrap("reference", backend)
    with pytest.raises(ValueError, match="token limit"):
        reference([1], 3, {"max_new_tokens": 66})
    reference([1], 3, {"max_new_tokens": 65})
    replay = make_request_ledger(cfg, tmp_path).wrap("reference", backend)
    replay([1], 3, {"max_new_tokens": 65})
    with pytest.raises(RuntimeError, match="request budget"):
        replay([1], 4, {"max_new_tokens": 65})
    assert calls == [3]


def test_question_deduplication_also_checks_normalized_content():
    baseline = {"datasets": {"gsm8k": {"count": 1}}}
    dev = [{"dataset": "gsm8k", "question_id": "d", "normalized_question_sha256": "one"}]
    reserved = [{"dataset": "gsm8k", "question_id": "e", "normalized_question_sha256": "two"}]
    assert verify_question_sets(dev, reserved, dev, reserved, baseline)["status"] == "PASS"
    with pytest.raises(ValueError, match="normalized_question"):
        verify_question_sets(dev, [reserved[0] | {"normalized_question_sha256": "one"}], dev, reserved, baseline)
