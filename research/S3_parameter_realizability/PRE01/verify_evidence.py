"""Verify replay acceptance directly from the text-free archived evidence."""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_bytes())


def inspect(evidence):
    gate = read(evidence/"replay_gate.json")
    execution = read(evidence/"execution.json")
    inputs = read(evidence/"inputs.json")
    plan = read(ROOT/"validation/RQ03_T001/candidate_replay_inventory.json")
    expected = []
    for dataset in ("gsm8k","math"):
        selected = [p for p in plan["selection"] if p["dataset"]==dataset][:2]
        expected += [(dataset,p["question_id_sha256"],p["prefix"],"A",i) for p in selected for i in (0,1)]
    rows = gate["sentinels"]
    observed = [(r["dataset"],r["question_sha256"],r["prefix"],r["batch"],r["rollout"]) for r in rows]
    if observed != expected or inputs["selected_paths"] != 192:
        raise AssertionError("Unexpected candidate or sentinel coverage")
    values = []
    failed_paths = failed_tokens = 0
    for row in rows:
        values += row["token_abs_error_nat"]
        T = row["generated_tokens"]
        if len(row["token_abs_error_nat"]) != T or not T:
            raise AssertionError("Replay error vector does not reflect actual continuation length")
        abs_max = max(row["token_abs_error_nat"])
        abs_total = abs(row["teacher_forced_path_logprob"]-row["cache_path_logprob"])
        limit = .05+.002*T
        for a,b in ((abs_max,row["max_token_abs_nat"]),(abs_total,row["path_abs_nat"]),(limit,row["path_limit_nat"])):
            if not math.isclose(a,b,abs_tol=1e-12,rel_tol=0):
                raise AssertionError("Path difference or threshold inconsistent")
        failed_tokens += abs_max>.02
        failed_paths += abs_total>limit
        if row["token_pass"]!=(abs_max<=.02) or row["path_pass"]!=(abs_total<=limit):
            raise AssertionError("Per-path gate status mismatch")
    if any(x<0 or not math.isfinite(x) for x in values):
        raise AssertionError("Invalid token errors")
    values.sort()
    j=.99*(len(values)-1)
    lo=int(j)
    hi=math.ceil(j)
    p99=values[lo]+(j-lo)*(values[hi]-values[lo])
    actual_pass=not failed_paths and not failed_tokens and p99<=.01
    if (not math.isclose(p99,gate["p99_token_abs_nat"],abs_tol=1e-12,rel_tol=0)
            or len(values)!=gate["token_count"] or gate["status"]!=("PASS" if actual_pass else "FAIL")):
        raise AssertionError("Aggregate replay gate mismatch")
    if execution["replay_gate"] != gate["status"] or execution["generated_requests"] or execution["training_steps"]:
        raise AssertionError("Unexpected execution sequence or prohibited work")
    if not actual_pass:
        if any((evidence/f).exists() for f in ("ad_gate.json","ad_progress.json","scores.json","scores_progress.json")):
            raise AssertionError("A downstream artifact exists after a failed replay gate")
        if execution["scores"] or execution["score_status"]!="NOT_RUN" or execution["ad_gate"]!="NOT_RUN":
            raise AssertionError("Failed gate did not stop downstream stages")
    return {"status":"VERIFIED","sentinels":len(rows),"tokens":len(values),"replay_gate":gate["status"],
            "paths_over_token_threshold":failed_tokens,"paths_over_path_threshold":failed_paths,
            "p99_token_abs_nat":p99,"max_token_abs_nat":values[-1],
            "token_errors_over_0_02":sum(x>.02 for x in values),"score_status":execution["score_status"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    args=p.parse_args()
    print(json.dumps(inspect(args.evidence),indent=2,allow_nan=False))
