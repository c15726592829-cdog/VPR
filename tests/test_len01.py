"""LEN01 pairing, pipeline gates, historical-label compatibility and nested CIs."""

from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from experiments.CAL01.provenance import read_json
from experiments.E001.nested_pairs import question_bootstrap_index, summarize_changes
from experiments.E001.run import validate_approval
from experiments.E001.verify_dual import verifier_view, verify_with_context
from experiments.LEN01.analyze import analyze, public_rows, read_table, write_table
from experiments.LEN01.prepare import BASELINE, CONFIG, ROOT, load_config, planned_pairs
from experiments.LEN01.run import check_pair, execute_pairs, main, make_ledgers
from experiments.PRE01.authorization import checked_window
from vpr.io import read_config


class TinyTokenizer:
    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        tokens = {1: "prompt", 2: "", 3: r"\boxed{", 4: "42}", 5: "", 6: r"\boxed{42}"}
        return "".join(tokens[token] for token in ids)


class CpuReference:
    tokenizer = TinyTokenizer()

    def __init__(self):
        self.calls = []

    def __call__(self, prefix, seed, decoding):
        self.calls.append((seed, decoding["max_new_tokens"]))
        return {"generated_token_ids": [6, 151645], "response_text": r"\boxed{42}",
                "finish_reason": "eos", "elapsed_seconds": .01}


def design():
    return load_config(CONFIG) | {"questions": 1, "planned_prefixes": 3, "pairs_per_prefix": 1,
                                  "max_requests": 6, "max_new_tokens_total": 4608}


def prefixes():
    q = {"dataset": "gsm8k", "question_id": "dev", "dataset_revision": "a"*40, "ground_truth": "42"}
    return [q | {"prefix_id": tag, "prefix_token_ids": [1] + [2]*63 + [3] if tag != "P0" else [1]}
            for tag in ("P0", "P1", "P2")]


def rollout(ids, ending="eos"):
    return {"generated_token_ids": ids, "finish_reason": ending}


def test_len_entry_requires_its_own_authorization(tmp_path):
    args = Namespace(config=CONFIG, output=tmp_path / "out", pre01_raw=tmp_path / "raw",
                     model=None, datasets=None, run_id="len01-unit", execute=True, authorization=None)
    with pytest.raises(PermissionError, match="LEN01 GPU allocation"):
        main(args)
    assert not args.output.exists()
    allocation = {"task": "VPR-RQ01-PRE01", "server": "model196", "mode": "authorized_shared",
                  "gpu_uuid": "GPU-00000000-0000-0000-0000-000000000001", "approval_reference": "test",
                  "valid_from": "2026-12-07T13:00:00+08:00", "valid_until": "2026-12-07T16:00:00+08:00"}
    with pytest.raises(ValueError, match="LEN01-specific"):
        checked_window(allocation, task="VPR-RQ01-LEN01")
    approval = allocation | {"task": "VPR-RQ01-LEN01"}
    assert checked_window(approval, datetime(2026, 12, 7, 6, tzinfo=timezone.utc), task="VPR-RQ01-LEN01")
    with pytest.raises(PermissionError, match="inactive"):
        checked_window(approval, datetime(2026, 12, 7, 8, tzinfo=timezone.utc), task="VPR-RQ01-LEN01")


def test_pair_seed_unique_deterministic_and_length_conditions_share_seed():
    cfg, p = design(), prefixes()
    plan = planned_pairs(cfg, p)
    assert plan == planned_pairs(cfg, list(reversed(p)))
    assert len({pair["pair_seed"] for pair in plan}) == 3
    with pytest.raises(ValueError, match="RNG seed"):
        planned_pairs(cfg, p, {plan[0]["pair_seed"]})
    with pytest.raises(ValueError, match="budgets"):
        planned_pairs(cfg | {"max_requests": 8}, p)


@pytest.mark.parametrize(("short", "long", "ok", "difference", "early"), [
    (rollout([3, 4]), rollout([3, 4]), True, None, True),
    (rollout([3, 4]), rollout([3, 4, 5]), False, 3, False),
    (rollout([3]*512, "length"), rollout([3]*512 + [4]), True, None, None),
    (rollout([3, 4]), rollout([3]), False, 2, False),
    (rollout([3, 4]), rollout([3, 5]), False, 2, False),
])
def test_prefix_and_early_eos(short, long, ok, difference, early):
    result = check_pair(short, long)
    assert (result["coupled"], result["first_difference_1_based"], result["early_eos_full_match"]) == (ok, difference, early)


def test_dual_labels_restore_complete_boundary_without_overwriting():
    p = prefixes()
    source = p[1] | {"generated_token_ids": [4, 5], "response_text": "42}",
                     "generated_tokens": 2, "prefix_tokens": len(p[1]["prefix_token_ids"]), "correct": False,
                     "verification_status": "answer_missing"}
    before = dict(source)
    [row] = verify_with_context([source], p, TinyTokenizer())
    Draft202012Validator(read_json(ROOT / "results/E001/dual_verification.schema.json")).validate(row)
    assert source == before
    assert row["assistant_context"]["assistant_prefix_tokens"] == 64
    assert row["assistant_context"]["assistant_full_text"] == r"\boxed{42}"
    assert not row["correct"] and row["verifiers"]["V1"]["correct"]
    assert next(verifier_view([row], "V1"))["correct"] and not next(verifier_view([row], "V0"))["correct"]


def test_dual_labels_preserve_symbolic_timeout(monkeypatch):
    from vpr.verification import Verdict
    monkeypatch.setattr("experiments.E001.verify_answers.verify_answer",
                        lambda *a, **k: Verdict("42", "verification_timeout", False))
    p = prefixes()
    source = p[0] | {"generated_token_ids": [6, 5], "response_text": r"\boxed{42}",
                     "generated_tokens": 2, "prefix_tokens": 1}
    [result] = verify_with_context([source], p, TinyTokenizer())
    assert result["verifiers"]["V0"]["verification_status"] == "verification_timeout"
    assert result["verifiers"]["V1"]["verification_status"] == "correct"


def test_cpu_paired_pipeline_resumes_without_requests(tmp_path):
    class Mock(CpuReference):
        class Tokenizer(TinyTokenizer):
            def decode(self, ids, **kwargs):
                return super().decode([5 if i == 151645 else i for i in ids], **kwargs)
        tokenizer = Tokenizer()

    cfg, p, ref = design(), prefixes(), Mock()
    plan = planned_pairs(cfg, p)
    first = execute_pairs(cfg, read_config(BASELINE), tmp_path, p, plan, ref, make_ledgers(cfg, tmp_path, lambda: None))
    assert ref.calls == [(pair["pair_seed"], size) for pair in plan for size in (512, 1024)]
    second = execute_pairs(cfg, read_config(BASELINE), tmp_path, p, plan, ref, make_ledgers(cfg, tmp_path, lambda: None))
    assert first == second and len(ref.calls) == 6


def test_ledgers_two_caps_enforce_limits_and_unknown_request_blocks(tmp_path):
    cfg = design()
    make = lambda: make_ledgers(cfg, tmp_path, lambda: None)
    ledgers = make()
    for i in range(3):
        ledgers[512].wrap("rollout", CpuReference())([1], i, {"max_new_tokens": 512})
    with pytest.raises(RuntimeError, match="request budget"):
        ledgers[512].wrap("rollout", CpuReference())([1], 4, {"max_new_tokens": 512})
    with pytest.raises(ValueError, match="Unapproved token limit"):
        ledgers[1024].wrap("rollout", CpuReference())([1], 0, {"max_new_tokens": 512})

    def interrupted(*args):
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        ledgers[1024].wrap("rollout", interrupted)([1], 0, {"max_new_tokens": 1024})
    with pytest.raises(RuntimeError, match="unknown consumption"):
        make()


def test_mismatch_checkpoint_preserved_and_replay_stops(tmp_path):
    class Mock(CpuReference):
        class Tokenizer(TinyTokenizer):
            def decode(self, ids, **kwargs):
                return super().decode([5 if i == 151645 else i for i in ids], **kwargs)
        tokenizer = Tokenizer()

        def __call__(self, prefix, seed, decoding):
            row = super().__call__(prefix, seed, decoding)
            if decoding["max_new_tokens"] == 1024:
                row |= {"generated_token_ids": [3, 151645], "response_text": r"\boxed{"}
            return row

    cfg, p, ref = design(), prefixes(), Mock()
    plan = planned_pairs(cfg, p)
    for _ in (1, 2):
        with pytest.raises(RuntimeError, match="failed token"):
            execute_pairs(cfg, read_config(BASELINE), tmp_path, p, plan, ref, make_ledgers(cfg, tmp_path, lambda: None))
    assert len(ref.calls) == 2 and len(list((tmp_path / "pairs").glob("*.json"))) == 1


def checkpoint(plan_item, a, b):
    def output(cap, correct, length):
        return {"cap": cap, "generated_tokens": length, "prefix_tokens": 5, "elapsed_seconds": .1,
                "finish_reason": "length" if length == cap else "eos", "verification_status": "incorrect",
                "verifiers": {label: {"correct": correct, "verification_status": "correct" if correct else "incorrect"}
                              for label in ("V0", "V1")}}
    return {"pair": plan_item, "rollouts": [output(512, a, 512), output(1024, b, 540)],
            "pairing": {"token_prefix_match": True, "early_eos_full_match": None, "coupled": True,
                        "first_difference_1_based": None, "mismatch_reason": None}}


def test_archived_rows_reproduce_flip_cost_and_missing_cases(tmp_path):
    plan = planned_pairs(design(), prefixes())
    results = [checkpoint(plan[0], False, True), checkpoint(plan[1], True, False)]
    table = list(public_rows(plan, results, [512, 1024], "EXECUTED_INCOMPLETE"))
    out = tmp_path / "audit.csv"
    write_table(out, table)
    computed = analyze(list(read_table(out)), [.1], "EXECUTED_INCOMPLETE")
    accuracy = computed["accuracy_comparison"]["V0"]["all"]
    assert accuracy["coupled_pairs"] == 2 and accuracy["paired_delta_p"] == 0
    assert accuracy["paired_flips"] == {"correct_to_correct": 0, "failed_to_correct": 1,
                                        "correct_to_failed": 1, "failed_to_failed": 0}
    assert accuracy["by_cap"]["512"]["planned_paths"] == 3
    assert computed["cost_summary"]["V0"]["all"]["paired_cost_delta_by_flip"]["failed_to_correct"]["mean"] == 28
    assert computed["frontier_summary"]["V0"]["by_budget"]["0.1"]["shared_estimable"] == 0
    empty = analyze(list(public_rows(plan, [], [512, 1024], "NOT_RUN")), [.1], "NOT_RUN")
    assert empty["pairing_summary"]["prefix_match_fraction"] is None
    assert empty["accuracy_comparison"]["V0"]["all"]["by_cap"]["1024"]["automatic_p"] is None


def test_paired_bootstrap_draw_index_is_common_and_missing_stays_missing():
    keys = [("g", "q1", "P0"), ("g", "q1", "P1"), ("g", "q2", "P0"), ("g", "q3", "P0")]
    questions, draws, ok = question_bootstrap_index(keys, 30, 42)
    _, repeated, _ = question_bootstrap_index(keys, 30, 42)
    assert ok and np.array_equal(draws, repeated)
    low = dict(zip(keys, [0., 2., 0., None]))
    high = dict(zip(keys, [2., 4., 2., 3.]))
    result = summarize_changes(low, high, keys, questions, draws, ok, .95)
    assert result["common_prefixes"] == 3 and result["common_questions"] == 2
    assert result["question_cluster_ci"] == [2, 2]
    assert result["paired_plan_coverage"] == .75 and result["high_plan_coverage"] == 1
    assert result["equal_question_mean_high_minus_low"] == 2


def test_e001_draft_remains_blocked_and_cannot_silently_switch():
    old = read_config(BASELINE)
    with pytest.raises(SystemExit, match="approve"):
        validate_approval(BASELINE, old, "0"*40)
    with pytest.raises(SystemExit, match="requires V0"):
        validate_approval(BASELINE, old | {"primary_verifier": "V1", "protocol_status": "approved"}, "0"*40)
