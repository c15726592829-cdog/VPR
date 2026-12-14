"""Pinned public evidence only. Never open restricted files or call a model."""

from collections import Counter
import csv
import io
import itertools
import json

import numpy as np
import pytest

from scripts import recheck_s3_costs as costs
from scripts import verify_s3 as evidence


@pytest.fixture(scope="module")
def snapshot():
    with evidence.git_reader() as blob:
        return {
            name: blob(rev, path)
            for name, rev, path in (
                ("data", evidence.G32, evidence.FINAL + "/labeled_score_dataset.json"),
                ("audit", evidence.G32, evidence.FINAL + "/rollout_audit.csv"),
                ("plan", evidence.G32, evidence.BASE + "/run_plan.json"),
                ("analysis", evidence.G32, evidence.FINAL + "/formal_analysis.json"),
                ("bootstrap", evidence.CAL, evidence.DIAG + "/bootstrap_audit.json"),
                ("status", evidence.CAL, evidence.DIAG + "/execution_status.json"),
                ("inventory", evidence.CAL, evidence.DIAG + "/FROZEN_G32_INVENTORY.json"),
            )
        }


def test_pinned_archive_from_different_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with evidence.git_reader() as blob:
        report = evidence.verify(blob)
    assert (report["g32_files"], report["caldiag_files"], report["cpu_receipts"]) == (20, 46, 7)
    assert (report["paths"], report["tokens"], report["score_components"]) == (768, 277653, 49152)
    assert report["result_index_links"] == 3 * report["paths"]
    assert report["human"] == {"eligible": 65, "paired": 0, "strata": 18, "status": "HUMAN_PENDING"}
    assert report["subsample_cells"] == 94224
    assert report["original_adjusted_intervals_containing_zero"] == {k: 4 for k in evidence.VIEWS}


def test_changed_manifest_or_blob_detected():
    with evidence.git_reader() as blob:
        def corrupted(rev, path):
            original = blob(rev, path)
            if path.endswith("audit-geometry-bootstrap.py"):
                return b"!" + original[1:]
            return original

        with pytest.raises(ValueError, match="audit-geometry-bootstrap"):
            evidence.verify(corrupted)
        with pytest.raises(ValueError, match="Manifest SHA-256"):
            evidence.manifest(blob, evidence.G32, evidence.FINAL, "0" * 64, 20, True)


def test_missing_history_fails_closed():
    with evidence.git_reader() as blob, pytest.raises(ValueError, match="full Git history"):
        blob("0" * 40, "absent.json")


def test_restricted_metadata_does_not_accept_swapped_result():
    audit = [dict(device_sha256="device", route_id="row", sample_result_sha256="sample",
                  replay_result_sha256="replay", score_result_sha256="score")]
    files = [dict(artifact=f"{s}/device/row/result.json", sha256=s) for s in ("sample", "replay", "score")]
    index = dict(run_id=evidence.RUN, files=files)
    assert evidence.check_result_links(audit, index) == 3
    files[1]["sha256"] = "sample"
    with pytest.raises(ValueError, match="replay link"):
        evidence.check_result_links(audit, index)


def test_intervals_match_original_independently_of_sign(snapshot):
    analysis = json.loads(snapshot["analysis"])
    audit = json.loads(snapshot["bootstrap"])
    target = "stratified_primary_intervals"
    key = next(iter(analysis["V0_primary"][target]))
    a = analysis["V0_primary"][target][key]
    b = audit["views"]["V0_primary"]["original_intervals"][target][key]
    b["interval"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="Interval binding"):
        evidence.check_intervals(analysis, audit)
    a["interval"] = b["interval"]
    assert evidence.check_intervals(analysis, audit)["V0_primary"] == 3


@pytest.mark.parametrize("case, reason", [
    ("duplicate", "coordinate"), ("nonfinite", "score"), ("wrong_dimension", "score"),
    ("boolean_score", "score"), ("non_boolean", "Label"), ("label", "CSV/JSON"),
    ("missing_replay", "Ledger"), ("stream", "stream"), ("device", "Shard"),
    ("short_cap", "Stop"), ("fractional_index", "coordinate"),
])
def test_path_failures(snapshot, case, reason):
    data = json.loads(snapshot["data"])
    audit = list(csv.DictReader(io.StringIO(snapshot["audit"].decode())))
    devices = json.loads(snapshot["plan"])["qualified_gpu_uuid_sha256"]
    row = data[0]
    if case == "duplicate":
        data[-1] = row
    elif case == "nonfinite":
        row["score"][0] = float("nan")
    elif case == "wrong_dimension":
        row["score"].pop()
    elif case == "boolean_score":
        row["score"][1] = False
    elif case == "non_boolean":
        row["V0"] = 1
    elif case == "label":
        row["V1"] = not row["V1"]
    elif case == "missing_replay":
        audit[0]["replay_tokens"] = "0"
    elif case == "stream":
        audit[-1]["sampling_stream_sha256"] = audit[0]["sampling_stream_sha256"]
    elif case == "device":
        row["device_sha256"] = "invalid"
    elif case == "short_cap":
        row.update(stop="length", cost_tokens=30)
    elif case == "fractional_index":
        row["rollout_index"] = float(row["rollout_index"])
    with pytest.raises(ValueError, match=reason):
        evidence.audit_rows(data, audit, devices)


def test_unreceived_human_review_is_not_a_verdict(snapshot):
    status = json.loads(snapshot["status"])
    inv = json.loads(snapshot["inventory"])
    keys = ("dataset", "V0", "V1", "length_index", "stop")
    strata = Counter({tuple(s[k] for k in keys): s["denominator"] for s in inv["strata"]})
    status["human"]["third_person_disputes"] = 0
    with pytest.raises(ValueError, match="human status"):
        evidence.check_human(status, inv, strata)
    status["human"]["third_person_disputes"] = None
    inv["strata"][0]["pending"] -= 1
    with pytest.raises(ValueError, match="Blind quota"):
        evidence.check_human(status, inv, strata)


def test_composition_can_improve_without_shorter_successes():
    r = [[1, 0], [1, 0], [0, 0]]
    c = [[2, 8], [10, 9], [7, 6]]
    t = [[1, -1], [-1, 1], [0, 0]]
    result, terms = costs.components(r, c, t)
    assert terms == [0.0, 0.0, None]
    assert result["conditional_gain"] == result["changing_success_weights"] == 4
    assert result["raw_dp"] == 0


def test_within_only_and_no_failures():
    metrics, terms = costs.components([[1, 1]], [[2, 10]], [[2, 0]])
    assert terms == [4.0]
    assert metrics["changing_success_weights"] == 0
    assert metrics["centered_failure_gain"] is None
    with pytest.raises(ValueError, match="No successes"):
        costs.components([[0, 0]], [[2, 10]], [[2, 0]])


def test_conditional_derivative_by_normalized_finite_table():
    r = np.array([[1, 1, 0], [1, 0, 0]])
    c = np.array([[2, 10, 4], [6, 8, 9]])
    t = np.array([[3, 4, 1], [8, 6, 5]])
    metrics, _ = costs.components(r, c, t)

    def mean(a):
        w = np.exp(a * t)
        w /= w.sum(axis=1, keepdims=True)
        return (w * r * c).sum() / (w * r).sum()

    h = 1e-5
    assert metrics["conditional_gain"] == pytest.approx((mean(-h) - mean(h)) / (2 * h), abs=1e-8)


def test_reference_energy_by_exact_enumeration():
    z = np.array([[1., 0.], [0., 1.], [1., -1.], [2., -1.], [0., 2.], [-2., 3.]])
    r = np.ones((2, 3))
    c = np.array([[1., 3., 5.], [4., 5., 7.]])
    g = z.T @ r.ravel()
    v = np.array([g[1], -g[0]])
    t = z @ v
    f = (c.mean(axis=1, keepdims=True) - c).ravel()
    result = costs.reference_energy(z, r, c, v * (t @ f) / (t @ t))
    chi = []
    for a, b in itertools.product(*(itertools.permutations(part) for part in f.reshape(2, 3))):
        chi.append((t @ np.array(a + b)) ** 2 / ((t @ t) * (f @ f)))
    assert len(chi) == 36
    assert result["conditional_mean_chi"] == pytest.approx(np.mean(chi), abs=1e-12)


def test_reproduces_all_six_cases_and_detects_missing_support(snapshot):
    actual = list(costs.evaluate(json.loads(snapshot["data"]), json.loads(snapshot["analysis"])))
    prior = json.loads(costs.REFERENCE.read_bytes())
    assert costs.check_results(actual, prior) < costs.ATOL
    parts = prior["calculations"][0]["B_within_terms"]
    parts[parts.index(None)] = 0
    with pytest.raises(ValueError, match="Support mismatch"):
        costs.check_results(actual, prior)
