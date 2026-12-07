"""R1 deterministic sections, reuse, budget, and paired KL diagnostics."""

import pytest

from experiments.E001.nested_pairs import (ABS_DRIFT, EXCESS, OVER_BUDGET, absolute_drift_quantiles, point_values,
                                           question_bootstrap_index)
from experiments.LEN01.prepare import BASELINE, load_config
from experiments.LEN01_R1.design import build_parent, native_end, sections, select_parents
from experiments.LEN01_R1.run import load_r1_config, parent_ledger
from experiments.LEN01_R1.design import CONFIG
from vpr.io import read_config


EOS = 151645


def prefix():
    return {"dataset": "gsm8k", "question_id": "q", "prefix_id": "P0", "prefix_token_ids": [1],
            "dataset_revision": "a"*40, "ground_truth": "42"}


class FakeReference:
    tokenizer = None

    def __init__(self):
        self.tokenizer = self

    def decode(self, ids, **kwargs):
        return self.render(ids)

    def render(self, ids):
        if ids == [1]:
            return "prompt"
        return r"\boxed{42}" if ids[-1:] == [EOS] else "partial"


def response(tokens, ref):
    return {"generated_token_ids": tokens, "finish_reason": native_end(tokens, [EOS], 1024),
            "response_text": ref.render(tokens), "elapsed_seconds": 1.}


@pytest.mark.parametrize(("tokens", "expected", "termination"), [
    ([7, EOS], 2, "eos"),
    ([7]*511+[EOS], 512, "eos"),
    ([7]*512+[EOS], 512, "length"),
    ([7]*1024, 512, "length"),
])
def test_token_prefix_eos_boundaries(tokens, expected, termination):
    ref = FakeReference()
    long = response(tokens, ref)
    before = list(tokens)
    short, full = sections({"parent_id": "shared"}, prefix(), read_config(BASELINE), long, ref.render, "unit")
    assert short["generated_token_ids"] == tokens[:512] and len(short["generated_token_ids"]) == expected
    assert short["finish_reason"] == termination and full["generated_token_ids"] == before
    assert EOS not in short["generated_token_ids"] if termination == "length" else short["generated_token_ids"][-1] == EOS
    assert short["elapsed_seconds"] is None and full["elapsed_seconds"] == 1.
    assert short["parent_id"] == full["parent_id"]


def test_one_model_call_and_independent_verifier_outcomes():
    ref = FakeReference()
    calls = []
    p = prefix()
    def generate():
        calls.append(1)
        return response([7]*512 + [EOS], ref)
    result = build_parent(p | {"parent_id": "shared"}, p, read_config(BASELINE), generate, ref, [p],
                          "unit", lambda row: None)
    short, long = result["rollouts"]
    assert len(calls) == 1 and result["pairing"]["coupled"]
    assert not short["verifiers"]["V0"]["correct"] and long["verifiers"]["V0"]["correct"]
    assert not short["verifiers"]["V1"]["correct"] and long["verifiers"]["V1"]["correct"]


def test_invalid_termination_after_eos():
    with pytest.raises(ValueError, match="after native EOS"):
        native_end([3, EOS, 5], [EOS], 1024)
    with pytest.raises(ValueError, match="before its cap"):
        native_end([3, 5], [EOS], 1024)


def test_all_or_none_history_reuse_and_new_fallback_seeds():
    from experiments.LEN01.prepare import planned_pairs
    config = load_r1_config(CONFIG)
    original = load_config()
    prefixes = [prefix() | {"question_id": f"q{i}", "prefix_id": p}
                for i in range(6) for p in ("P0", "P1", "P2")]
    old = planned_pairs(original, prefixes)
    allowed = {p["pair_id"]: ({}, "dummy") for p in old[:3]}
    retained, reused, summary = select_parents(config, original, prefixes, old, lambda: allowed)
    assert retained[0]["pair_seed"] == old[0]["pair_seed"]
    assert len(reused) == 3 and summary["max_new_requests_this_plan"] == 69
    fresh, reused, summary = select_parents(config, original, prefixes, old,
                                           lambda: dict(list(allowed.items())[:2]))
    assert not reused and summary["max_new_requests_this_plan"] == 72
    assert {p["pair_seed"] for p in old}.isdisjoint(p["pair_seed"] for p in fresh)


def test_request_budget_enforces_caps_and_fallback_bound(tmp_path):
    config = load_r1_config(CONFIG)
    plan = [{"parent_source": "new_T1024"}]
    ledger = parent_ledger(tmp_path, plan, config, lambda: None)
    wrap = ledger.wrap("rollout", lambda *args: {"generated_token_ids": [EOS]})
    with pytest.raises(ValueError, match="token limit"):
        wrap([1], 1, {"max_new_tokens": 512})
    wrap([1], 1, {"max_new_tokens": 1024})
    with pytest.raises(RuntimeError, match="request budget"):
        wrap([1], 2, {"max_new_tokens": 1024})
    with pytest.raises(ValueError, match="exceeds"):
        parent_ledger(tmp_path, plan*73, config, lambda: None)


def test_cross_G_absolute_over_budget_and_paired_quantiles():
    row = {"A": {}, "B": {}, "frontier": [{"target_conditional_kl_nats": .1, "fit_A": None,
        "independent_frontier_B": None, "fixed_tilt_B": {"kl_drift_B_minus_A": -.04,
                                                         "actual_conditional_kl_B": .17}}]}
    point = point_values(row, 0)
    assert point[ABS_DRIFT] == .04 and point[EXCESS] == pytest.approx(.07)
    assert point[OVER_BUDGET] == 1.
    keys = [("a", str(i), "P0") for i in range(3)]
    qs, draws, ok = question_bootstrap_index(keys, 30, 9)
    before = dict(zip(keys, [.2, .4, None]))
    after = dict(zip(keys, [.3, .5, .9]))
    q = absolute_drift_quantiles(before, after, keys, qs, draws, ok, .95)
    assert q["shared_prefixes"] == 2
    assert q["quantiles"]["0.5"]["high_minus_low"] == pytest.approx(.1)
    assert q["quantiles"]["0.95"]["question_cluster_ci"] == pytest.approx([.1, .1])
