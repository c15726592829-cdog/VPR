"""Read the immutable G32 and CALDIAG01 Git objects. No server or model needed."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
G32 = "930c2aba2fa638ab4b2daf4b25e5fb5892a029c0"
CAL = "b1286b19e7866984bae87520311a77d6e1fda40e"
EXEC = "f3b5b0ca616becf4457626e619c7dceda1265d8f"
RUN = "geometry-e001-g32-001"
BASE = f"validation/RQ03_S3_GEOMETRY_E001_EXEC01/{RUN}"
FINAL = BASE + "/final"
DIAG = "validation/RQ03_S3_GEOMETRY_E001_CALDIAG01"
CODE = "research/S3_parameter_realizability/GEOMETRY_E001_CALDIAG01"
G32_HASH = "73cbb4a6df830967e67aa33475ff7a41cc3544151d82c0528cafbea4fb609dd6"
CAL_HASH = "700f686cce0dc53eba5413587cf5238689d7dd92f3f1fb46d66baa7003348244"
VIEWS = ("V0_primary", "V1_sensitivity", "V0_device_stratified")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@contextmanager
def git_reader(root=ROOT):
    """Use a single Git process. Byte counts refer to blobs, even on CRLF checkouts."""
    with subprocess.Popen(["git", "--no-replace-objects", "-C", str(root), "cat-file", "--batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def blob(revision, path):
            proc.stdin.write(f"{revision}:{path}\n".encode())
            proc.stdin.flush()
            header = proc.stdout.readline().split()
            require(len(header) == 3 and header[1] == b"blob",
                    f"Cannot read {revision}:{path}. Check repository and full Git history.")
            size = int(header[2])
            data = proc.stdout.read(size)
            require(len(data) == size and proc.stdout.read(1) == b"\n", f"Short read: {path}")
            return data

        try:
            yield blob
        finally:
            proc.stdin.close()


def manifest(blob, rev, directory, pin, count, relative):
    raw = blob(rev, directory + "/artifact_manifest.json")
    require(digest(raw) == pin, f"Manifest SHA-256 mismatch at {rev}")
    doc = json.loads(raw)
    files = doc["files"]
    require(len(files) == len({r["path"] for r in files}) == count, "Manifest coverage")
    result = {}
    for entry in files:
        path = entry["path"]
        name = directory + "/" + path if relative else path
        data = blob(rev, name)
        require(len(data) == entry["bytes"] and digest(data) == entry["sha256"], name)
        result[name] = data
    return doc, result


def audit_rows(rows, audit, devices):
    """Join by route identity. A matching count cannot rule out dropped/repeated paths."""
    expected = {(f"X{x:02}", b, i) for x, b, i in itertools.product(range(12), "AB", range(32))}
    by_id = {e["route_id"]: e for e in audit}
    require(len(by_id) == len(audit) == len(rows) == len(expected), "Route counts")
    require(len(devices) == len(set(devices)) == 2, "Fixed devices")
    streams = {e["sampling_stream_sha256"] for e in audit}
    require(len(streams) == len(rows) and all(len(s) == 64 for s in streams), "Shared or invalid stream")
    pairs, strata, stops = Counter(), Counter(), Counter()
    total = 0
    for row in rows:
        x, batch, i = row["prefix_id"], row["batch"], row["rollout_index"]
        require(type(i) is int and (x, batch, i) in expected, "Duplicate or unknown coordinate")
        expected.remove((x, batch, i))
        rid = f"{x}.{batch}.{i:03}"
        e = by_id[rid]
        n, stop, z = row["cost_tokens"], row["stop"], row["score"]
        require(type(n) is int and 1 <= n <= 1024 and
                (stop == "eos" or (stop == "length" and n == 1024)), f"Stop: {rid}")
        require(len(z) == 64 and all(type(t) in (float, int) and math.isfinite(t) for t in z),
                f"Invalid score: {rid}")
        require(all(type(row[k]) is bool for k in ("V0", "V1")) and row["human"] == "PENDING",
                f"Label type or human state: {rid}")
        require(row["device_sha256"] == devices[(int(x[1:]) + i) % 2], f"Shard: {rid}")
        require(e["termination"] == stop and all(e[k] == str(v) for k, v in row.items()
                                                  if k not in ("score", "stop")), f"CSV/JSON: {rid}")
        require(all(e[k + "_status"] == "PASS" for k in ("sample", "replay", "score", "label"))
                and all(int(e[k]) == n for k in ("sample_committed_tokens", "sample_forward_attempts",
                                                 "replay_tokens", "score_positions"))
                and e["pending_checkpoint"] == e["exhausted_draw"] == "False", f"Ledger: {rid}")
        pairs[f"{int(row['V0'])}{int(row['V1'])}"] += 1
        strata[row["dataset"], row["V0"], row["V1"], int(n > 128) + int(n > 384), stop] += 1
        stops[stop] += 1
        total += n
    counts = {p: pairs[p] for p in ("00", "01", "10", "11")}
    return dict(paths=len(rows), tokens=total, score_components=sum(len(r["score"]) for r in rows),
                label_pairs=counts, terminations=dict(stops)), strata


def check_result_links(audit, raw_index):
    """Verify links to the restricted index, not the private objects themselves."""
    files = raw_index["files"]
    indexed = {item["artifact"]: item["sha256"] for item in files}
    require(raw_index["run_id"] == RUN and len(indexed) == len(files), "Raw index identity")
    for e in audit:
        for stage in ("sample", "replay", "score"):
            key = "/".join((stage, e["device_sha256"], e["route_id"], "result.json"))
            require(indexed.get(key) == e[stage + "_result_sha256"], f"Missing or mismatched {stage} link")
    return 3 * len(audit)


def check_human(status, inventory, strata):
    recorded = inventory["strata"]
    keys = ("dataset", "V0", "V1", "length_index", "stop")
    indexed = {tuple(r[k] for k in keys): r for r in recorded}
    require(len(indexed) == len(recorded) and indexed.keys() == strata.keys(), "Blind strata")
    for key, n in strata.items():
        row = indexed[key]
        require(row["denominator"] == n and row["selected"] == row["pending"] == min(4, n)
                and row["reviewed_by_two"] == 0 and row["final_decisions"] is None, "Blind quota")
    human = status["human"]
    total = sum(min(4, n) for n in strata.values())
    require(human["original_candidates"] == total == inventory["blind_candidates"] and
            human["assigned"] == human["independent_reviews_received"] == human["completed_pairs"] == 0
            and human["status"] == inventory["human"] == "HUMAN_PENDING"
            and human["adjudication"] == "PENDING" and human["third_person_disputes"] is None,
            "Historical human status")
    return dict(eligible=total, strata=len(strata), paired=human["completed_pairs"], status=human["status"])


def check_intervals(analysis, audit):
    require(set(audit["views"]) == set(VIEWS), "Bootstrap views")
    summary = {}
    for name, view in audit["views"].items():
        original = analysis[name]
        require(view["replicates"] == sum(view["main"]["patterns"].values()) == 2000, "Replicates")
        require(view["original_estimates"] == original["estimate"] and len(original["estimate"]) == 4,
                f"Primary estimates: {name}")
        for kind in ("stratified_primary_intervals", "marginal_95_intervals"):
            intervals = original[kind]
            require(intervals == view["original_intervals"][kind] and
                    intervals.keys() == original["estimate"].keys(), f"Interval binding: {name}")
            for item in intervals.values():
                lo, hi = item["interval"]
                require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi and
                        item["valid_replicates"] == item["requested_replicates"] == view["replicates"],
                        f"Bounds or denominator: {name}")
        # Report the signs. Never require a positive, negative or null scientific result.
        summary[name] = sum(v["interval"][0] <= 0 <= v["interval"][1]
                            for v in original["stratified_primary_intervals"].values())
    return summary


def verify(blob):
    gmeta, gfiles = manifest(blob, G32, FINAL, G32_HASH, 20, True)
    cmeta, cfiles = manifest(blob, CAL, DIAG, CAL_HASH, 46, False)

    def diag(name):
        return json.loads(cfiles[f"{DIAG}/{name}.json"])

    status, inv = diag("execution_status"), diag("FROZEN_G32_INVENTORY")
    run = json.loads(gfiles[FINAL + "/execution_status.json"])
    plan_bytes = blob(G32, BASE + "/run_plan.json")
    plan = json.loads(plan_bytes)
    require(gmeta["run_id"] == run["run_id"] == inv["run"] == status["base_run"] == RUN and
            gmeta["execution_commit"] == inv["execution_commit"] == plan["execution_commit"] ==
            run["execution_commit"] == EXEC and digest(plan_bytes) == run["run_plan_sha256"] and
            inv["final_manifest_sha256"] == G32_HASH and plan["approved_G"] == 32 and
            status["base_commit"] == inv["base_commit"] == cmeta["base_commit"] == G32, "Run binding")
    stages = status["stages"]
    require(len(stages) == 7 and {s["stage"]: s["source_commit"] for s in stages} ==
            cmeta["source_commits"], "CPU stage set")
    for stage in stages:
        key, rev = stage["stage"], stage["source_commit"]
        receipt = diag(f"resource_{key}_{rev[:10]}")
        require(receipt["stage"] == key and receipt["source_commit"] == rev and
                receipt["status"] == stage["status"] == "PASS", f"Stage receipt: {key}")
        for module, field in ((key, "module_sha256"), ("common", "common_sha256")):
            require(digest(blob(rev, f"{CODE}/{module}.py")) == receipt[field], f"Stage code: {key}")
    rows = json.loads(gfiles[FINAL + "/labeled_score_dataset.json"])
    audit = list(csv.DictReader(io.StringIO(gfiles[FINAL + "/rollout_audit.csv"].decode())))
    facts, strata = audit_rows(rows, audit, plan["qualified_gpu_uuid_sha256"])
    links = check_result_links(audit, json.loads(gfiles[FINAL + "/raw_data_index.json"]))
    for stage in "QABCDS":
        receipt = run["stages"][stage]
        require(receipt["status"] == "PASS", f"Incomplete stage {stage}")
        if stage in "ABC":
            require(receipt["tokens"] == facts["tokens"] and receipt["complete_paths"] == facts["paths"],
                    f"Stage denominators: {stage}")
    require(all(inv[k] == v for k, v in facts.items() if k != "paths") and
            facts["paths"] == inv["sample_streams"] == run["totals"]["planned_paths"] and
            facts["tokens"] == run["new_generated_tokens"], "Cross-archive totals")
    human = check_human(status, inv, strata)
    analysis = json.loads(gfiles[FINAL + "/formal_analysis.json"])
    bootstrap = diag("bootstrap_audit")
    intervals = check_intervals(analysis, bootstrap)
    with gzip.open(io.BytesIO(cfiles[DIAG + "/subsample_cells.csv.gz"]), "rt", encoding="utf8") as f:
        cells = sum(1 for _ in csv.DictReader(f))
    require(cells == diag("finite_sample_summary")["cells"] == diag("numerical_results")["subsample_cells"],
            "Subsample coverage")
    return dict(g32_commit=G32, caldiag_commit=CAL, g32_files=len(gfiles), caldiag_files=len(cfiles),
                cpu_receipts=len(stages), **facts, result_index_links=links, human=human, subsample_cells=cells,
                original_adjusted_intervals_containing_zero=intervals,
                nominal_per_comparison=bootstrap["nominal_per_comparison"],
                target_family=bootstrap["target_family"],
                review_at_caldiag_snapshot=status["independent_scientific_review"])


def check_current(root=ROOT):
    """Check HEAD, index and tracked checkout separately. Project summaries may evolve."""
    for commit, path in ((G32, BASE), (CAL, DIAG)):
        for layer, args in (("HEAD", [commit, "HEAD"]), ("index", ["--cached", commit]),
                            ("checkout", [commit])):
            result = subprocess.run(["git", "--no-replace-objects", "-C", str(root), "diff",
                                     "--quiet", "--no-ext-diff", *args, "--", path])
            require(result.returncode == 0, f"{layer}: different or unavailable evidence at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-current", action="store_true",
                        help="also compare tracked evidence in the checkout with the two archives")
    args = parser.parse_args()
    with git_reader() as blob:
        result = verify(blob)
    if args.check_current:
        check_current()
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, OSError, EOFError, csv.Error) as error:
        raise SystemExit(f"S3 evidence verification failed: {error}") from error
