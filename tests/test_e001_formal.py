"""Formal E001 configuration and separately approved resource binding."""

from datetime import datetime, timezone

import pytest

from experiments.E001.formal import FORMAL, PROTOCOL, validate_design, validate_resource
from experiments.E001.run import make_request_ledger
from vpr.io import read_config, sha256


def test_frozen_budget_and_history_are_separate():
    config = read_config(FORMAL)
    budgets = validate_design(config)
    assert config["protocol_status"] == "approved"
    assert budgets["rollout_requests"] == 23040
    assert budgets["reference_requests"] == 120
    assert budgets["max_total_requests"] == 23160
    assert budgets["max_total_new_tokens"] == 23600760
    config["generation"]["rollouts_per_batch"] = 64
    smaller = validate_design(config)
    assert (smaller["max_total_requests"], smaller["max_total_new_tokens"]) == (11640, 11804280)
    config["generation"]["max_new_tokens"] = 512
    with pytest.raises(ValueError, match="reviewed"):
        validate_design(config)


def test_gpu_record_binds_exact_freeze_length_and_run():
    cfg = read_config(FORMAL)
    reference = dict(task="VPR-E001", server="model196", gpu_uuid="GPU-00000000-0000-0000-0000-000000000001",
                     mode="authorized_shared", approval_reference="test", freeze_commit="a"*40,
                     config_sha256=sha256(FORMAL), protocol_sha256=sha256(PROTOCOL),
                     run_id="e001-001", rollouts_per_batch=128, max_new_tokens=1024,
                     valid_from="2026-12-07T08:00:00+00:00", valid_until="2026-12-12T08:00:00+00:00")
    params = (cfg, reference["freeze_commit"], sha256(FORMAL), sha256(PROTOCOL), reference["run_id"])
    now = datetime(2026, 12, 7, 9, tzinfo=timezone.utc)
    assert validate_resource(reference, *params, now=now) == reference["gpu_uuid"]
    with pytest.raises(PermissionError, match="bound"):
        validate_resource(reference | {"rollouts_per_batch": 64}, *params, now=now)
    with pytest.raises(PermissionError, match="inactive"):
        validate_resource(reference, *params, now=datetime(2026, 12, 12, 8, tzinfo=timezone.utc))


def test_resource_gate_is_rechecked_before_new_request(tmp_path):
    cfg = read_config(FORMAL)
    events = []
    gate = lambda: events.append("allocation checked")
    ledger = make_request_ledger(cfg, tmp_path, gate).wrap("rollout", lambda *a: {"generated_token_ids": [1]})
    ledger([1], 7, {"max_new_tokens": 1024})
    ledger([1], 7, {"max_new_tokens": 1024})
    assert events == ["allocation checked"]
    with pytest.raises(ValueError, match="token limit"):
        ledger([1], 8, {"max_new_tokens": 512})
