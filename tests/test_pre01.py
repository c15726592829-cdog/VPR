import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.E001.calibrate_verifier import draw_calibration_sample
from experiments.E001.estimate_frontier import estimate
from experiments.PRE01.assets import content_hash, select_pre01
from experiments.PRE01.authorization import checked_window
from experiments.PRE01.budget import RequestLedger
from experiments.PRE01.config import E001, load_profile
from experiments.PRE01.run import execute_pipeline, main, preserve_incomplete_materializations
from vpr.assistant_context import context_index, restore_assistant_context
from vpr.io import read_config, rows
from vpr.sampling import FrozenReference
from vpr.verification import verify_answer


def test_profile_cannot_accept_e001_or_widen_the_budget(tmp_path):
    profile, config, baseline = load_profile()
    assert config["experiment_id"] == "VPR-PRE01" and config["generation"]["rollouts_per_batch"] == 8
    assert baseline["protocol_status"] == "draft" and baseline["generation"]["rollouts_per_batch"] == 32
    with pytest.raises(ValueError, match="only.*capped"):
        load_profile(E001)
    widened = tmp_path / "wide.json"
    widened.write_text(json.dumps(profile | {"max_rollouts": 289}), encoding="utf-8")
    with pytest.raises(ValueError, match="only.*capped"):
        load_profile(widened)
    assert read_config(E001)["protocol_status"] == "draft"


def test_execution_gate_precedes_file_and_model_access(tmp_path):
    args = argparse.Namespace(config=Path("experiments/PRE01/config.yaml"), execute=True, authorization=None,
                              output=tmp_path / "not-created", run_id="pre01-gate")
    with pytest.raises(PermissionError, match="specific current GPU allocation"):
        main(args)
    assert not args.output.exists()


def test_one_gpu_time_limited_allocation():
    window = {"task": "VPR-RQ01-PRE01", "server": "model196", "mode": "exclusive",
              "gpu_uuid": "GPU-12345678-1234-1234-1234-123456789abc", "approval_reference": "TEST_ONLY",
              "valid_from": "2026-12-07T14:00:00+08:00", "valid_until": "2026-12-07T15:00:00+08:00"}
    now = datetime(2026, 12, 7, 6, 30, tzinfo=timezone.utc)
    assert checked_window(window, now) == window["gpu_uuid"]
    with pytest.raises(PermissionError):
        checked_window(window, datetime(2026, 12, 7, 7, tzinfo=timezone.utc))
    with pytest.raises(ValueError):
        checked_window(window | {"gpu_uuid": "0,1"}, now)


def test_selection_excludes_normalized_content_and_id_across_splits():
    _, config, baseline = load_profile()
    baseline["datasets"] = {
        "gsm8k": {"files": {"train/data": "hash"}, "split": "train", "revision": "a"*40, "count": 1},
    }
    config["datasets"] = {"gsm8k": baseline["datasets"]["gsm8k"] | {"count": 2}}
    table = {("gsm8k", "train/data"): [
        {"question": question, "answer": "#### 7"} for question in (
            "Ａ core   TEST", "a CORE test", "Independent 2", "Independent 3", "Reserved confirming", "Independent 4",
        )
    ]}
    selected, manifest = select_pre01(config, baseline, table, [{
        "dataset": "gsm8k", "question_id": "confirmation:reserved",
        "normalized_question_sha256": content_hash("reserved confirming"),
    }])
    assert len(selected) == 2
    assert {"gsm8k:train:train:4", "confirmation:reserved"}.isdisjoint(q["question_id"] for q in selected)
    assert manifest["selected"] == select_pre01(config, baseline, table, [{
        "dataset": "gsm8k", "question_id": "confirmation:reserved",
        "normalized_question_sha256": content_hash("reserved confirming"),
    }])[1]["selected"]
    assert {q["normalized_question_sha256"] for q in manifest["selected"]}.isdisjoint(
        q["normalized_question_sha256"] for q in manifest["e001_planned_exclusions"]
    )
    assert content_hash(table["gsm8k", "train/data"][0]["question"]) == content_hash("a CORE test")


class ByteTokenizer:
    pad_token_id = 151643

    def decode(self, ids, **kwargs):
        return bytes(i for i in ids if i < 256).decode("utf-8")


def test_context_uses_token_boundary_and_keeps_primary_label():
    tokenizer = ByteTokenizer()
    root = list(b"PROMPT")
    prior = list(b" " * 60 + b"\\box")
    suffix = list(b"ed{7}")
    prefix = root + prior
    objects = [{"dataset": "gsm8k", "question_id": "q", "prefix_id": pid, "prefix_token_ids": ids}
               for pid, ids in (("P0", root), ("P1", prefix))]
    row = objects[-1] | {"generated_token_ids": suffix, "generated_tokens": len(suffix), "prefix_tokens": len(prefix),
                         "response_text": "ed{7}", "run_id": "pre01-test", "batch_id": "A", "rollout_id": 2,
                         "finish_reason": "length", "verification_status": "answer_missing", "ground_truth": "7",
                         "correct": False, "gain": 92, "kl": .1, "weight": .8}
    restored = restore_assistant_context(row, context_index(objects), tokenizer)
    assert restored["chat_prompt_text"] == "PROMPT"
    assert restored["assistant_prefix_tokens"] == 64
    assert restored["assistant_suffix_tokens"] == 5
    assert restored["assistant_full_text"] == " " * 60 + r"\boxed{7}"
    assert verify_answer("gsm8k", restored["assistant_full_text"], "7").correct
    assert not verify_answer("gsm8k", row["response_text"], "7").correct
    _, cfg, _ = load_profile()
    blind, linkage = draw_calibration_sample(cfg, [objects[0] | {"question": "Public test"}],
                                             [row | {"assistant_context": restored}])
    assert set(blind[0]) == {"question", "response_text", "ground_truth", "review_id", "assistant_context"}
    assert blind[0]["assistant_context"]["assistant_full_text"].endswith(r"\boxed{7}")
    assert linkage[0]["automatic_status"] == "answer_missing"
    assert "weight" not in blind[0] and "verification_status" not in blind[0]


def test_model_load_sets_eval_gradients_off_and_uses_offline_snapshot(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    module = torch.nn.Linear(2, 2)
    module.generation_config = SimpleNamespace(eos_token_id=[151645, 151643])
    kwargs_seen = {}

    def fake_model(source, **kwargs):
        kwargs_seen.update(source=source, **kwargs)
        return module

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **ka: ByteTokenizer())
    _, cfg, _ = load_profile()
    reference = FrozenReference(cfg["model"], "cpu", verified_local_snapshot=tmp_path)
    assert not reference.model.training and not any(p.requires_grad for p in reference.model.parameters())
    assert kwargs_seen["local_files_only"] and kwargs_seen["use_safetensors"]
    assert kwargs_seen["source"] == str(tmp_path) and "revision" not in kwargs_seen


def test_ledger_budgets_resume_and_preserves_failed_requests(tmp_path):
    profile, _, _ = load_profile()
    calls = []

    def real(prefix, seed, decoding):
        calls.append(seed)
        return {"generated_token_ids": [111], "elapsed_seconds": .5}

    ledger = RequestLedger(tmp_path, profile)
    minimum = ledger.wrap("minimal", real)
    settings = {"max_new_tokens": 32}
    assert minimum([1, 2], 20, settings)["generated_token_ids"] == [111]
    with pytest.raises(ValueError, match="token limit"):
        minimum([1, 2], 21, {"max_new_tokens": 33})
    with pytest.raises(RuntimeError, match="request budget"):
        minimum([1, 2], 21, settings)
    with pytest.raises(ValueError, match="Duplicate seed"):
        minimum([2], 20, settings)
    resumed = RequestLedger(tmp_path, profile)
    assert resumed.wrap("minimal", real)([1, 2], 20, settings)["generated_token_ids"] == [111]
    assert calls == [20]
    minimal = resumed.performance()["stages"]["minimal"]
    assert (minimal["prefill_tokens"], minimal["generated_tokens"], minimal["tokens_per_second"]) == (2, 1, 2.)
    partial = tmp_path / "rollouts.jsonl.partial"
    partial.write_text("interrupted materialization")
    preserve_incomplete_materializations(tmp_path)
    assert len(list(tmp_path.glob("*.interrupted"))) == 1

    def fail(*args):
        raise RuntimeError("backend interruption")
    with pytest.raises(RuntimeError, match="backend interruption"):
        resumed.wrap("reference", fail)([1], 22, {"max_new_tokens": 65})
    with pytest.raises(RuntimeError, match="unknown consumption"):
        RequestLedger(tmp_path, profile)


class SyntheticReference:
    tokenizer = ByteTokenizer()

    def __init__(self):
        self.calls = []

    def prompt_ids(self, prompt):
        return list(prompt.encode())

    def render(self, ids):
        return self.tokenizer.decode(ids)

    def __call__(self, prefix, seed, decoding):
        cap = decoding["max_new_tokens"]
        self.calls.append(cap)
        if cap == 65:
            tokens = list((f"{seed:020d}" + " " * 65)[:65].encode())
            finish = "length"
        else:
            text = (" " * (seed % 12)) + (r"\boxed{7}" if seed % 3 else r"\boxed{8}")
            tokens = list(text.encode()) + [151645]
            finish = "eos"
        return {"generated_token_ids": tokens, "response_text": self.render(tokens),
                "finish_reason": finish, "elapsed_seconds": .005}


def synthetic_pipeline_fixture(tmp_path):
    profile, cfg, _ = load_profile()
    questions = [{"dataset": "gsm8k", "dataset_revision": "a"*40, "question_id": f"synthetic-{i}",
                  "question": f"Synthetic question {i}", "ground_truth": "7"} for i in range(6)]
    output = tmp_path / "pre01-synthetic"
    reference = SyntheticReference()
    ledger = RequestLedger(output / "request_ledger", profile)
    execute_pipeline(profile, cfg, questions, output, reference, ledger)
    count_before = len(reference.calls)
    execute_pipeline(profile, cfg, questions, output, reference, RequestLedger(output / "request_ledger", profile))
    assert len(reference.calls) == count_before
    return output, reference.calls, ledger.performance()


def test_synthetic_run_checks_single_request_before_remaining_stages(tmp_path):
    out, calls, performance = synthetic_pipeline_fixture(tmp_path)
    assert calls == [32] + [65]*24 + [512]*288
    verified = list(rows(out/"rollouts.jsonl"))
    assert len(verified) == len({r["seed"] for r in verified}) == 288
    assert all(row["experiment_id"] == "VPR-PRE01" for row in verified)
    assert performance["stages"]["rollout"]["reserved_new_tokens"] == 147456
    assert sum(performance["stages"][p]["reserved_new_tokens"] for p in ("rollout","reference")) == 149016
    assert performance["stages"]["rollout"]["generated_tokens"] == sum(row["generated_tokens"] for row in verified)
    assert all(row["assistant_context"]["assistant_prefix_tokens"] == (0 if row["prefix_id"] == "P0" else 64)
               for row in verified)
    analysis = json.loads((out/"analysis.json").read_text(encoding="utf-8"))
    assert analysis["formal_e001"] == "NOT_RUN" and len(analysis["by_question"]) == 6
    assert set(analysis["coverage_by_conditional_kl"]["0.1"]) == {"fixed_tilt", "independent_frontier"}


def test_pre01_unestimable_zero_and_one_success_retains_plan():
    _, cfg, _ = load_profile()
    prefixes = [{"dataset": "gsm8k", "question_id": "q", "prefix_id": "P0", "prefix_token_ids": [1]}]
    records = [
        {"question_id": "q", "prefix_id": "P0", "batch_id": batch, "seed": seed_shift+i, "rollout_id": i,
         "generated_tokens": 12+i, "correct": batch == "B" and i == 0, "finish_reason": "eos",
         "verification_status": "correct" if batch == "B" and i == 0 else "incorrect"}
        for batch, seed_shift in (("A", 0), ("B", 10)) for i in range(8)
    ]
    point = list(estimate(cfg, prefixes, records, require_complete=True))[0]["frontier"][2]
    assert point["fixed_tilt_B"] is point["independent_frontier_B"] is None
    assert {"A_no_success", "B_one_success"} <= set(point["quality"]["fixed_tilt"]["exclusion_reasons"])


def test_linux_math_verify_timeout_uses_real_alarm(monkeypatch):
    import signal
    import time

    if not hasattr(signal, "SIGALRM"):
        pytest.skip("Math-Verify signal alarm requires POSIX")
    import math_verify.parser

    def slow(*args, **kwargs):
        time.sleep(2.)
        return []

    monkeypatch.setattr(math_verify.parser, "extract_target_from_pred", slow)
    result = verify_answer("math", r"\boxed{7}", "7", timeout=1)
    assert result.verification_status == "verification_timeout"
