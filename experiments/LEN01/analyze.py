"""Describe length effects from paired outcomes without pooling prefix frontiers."""

from collections import Counter, defaultdict
import csv
from statistics import mean

from experiments.CAL01.frontier import moments, solve
from experiments.LEN01.prepare import PAIR_FIELDS
from vpr.io import _new_file


FLIPS = ("correct_to_correct", "failed_to_correct", "correct_to_failed", "failed_to_failed")
LABELS = ("V0", "V1")
AUDIT_FIELDS = ("pair_id", *PAIR_FIELDS, "pair_seed", "cap", "record_status", "missing_reason",
                "generated_tokens", "prefill_tokens", "elapsed_seconds", "finish_reason",
                "V0_correct", "V0_status", "V1_correct", "V1_status", "token_prefix_match",
                "early_eos_full_match", "coupled", "first_difference_1_based", "mismatch_reason")


def public_rows(plan, completed, caps, status, incomplete=None):
    results = {r["pair"]["pair_id"]: r for r in completed}
    known = {p["pair_id"] for p in plan}
    if len(results) != len(completed) or len(known) != len(plan) or not results.keys() <= known:
        raise ValueError("Unexpected or duplicate pair checkpoints.")
    incomplete = incomplete or {}
    for pair in plan:
        result = results.get(pair["pair_id"])
        if result and (result["pair"] != pair or [row["cap"] for row in result["rollouts"]] != caps):
            raise ValueError("A saved pair disagrees with the original plan.")
        for i, cap in enumerate(caps):
            item = {k: pair[k] for k in ("pair_id", *PAIR_FIELDS, "pair_seed")} | {"cap": cap}
            if not result:
                yield item | {"record_status": "MISSING", "missing_reason": incomplete.get(
                    (pair["pair_id"], cap), "GPU_NOT_AUTHORIZED" if status == "NOT_RUN" else "NOT_STARTED")}
                continue
            rollout = result["rollouts"][i]
            labels = rollout["verifiers"]
            yield item | {"record_status": "OBSERVED", "missing_reason": None,
                          "generated_tokens": rollout["generated_tokens"], "prefill_tokens": rollout["prefix_tokens"],
                          "elapsed_seconds": rollout["elapsed_seconds"], "finish_reason": rollout["finish_reason"],
                          **{label+"_status": labels[label]["verification_status"] for label in LABELS},
                          **{label+"_correct": labels[label]["correct"] for label in LABELS},
                          **{k: result["pairing"][k] for k in ("token_prefix_match", "early_eos_full_match",
                             "coupled", "first_difference_1_based", "mismatch_reason")}}


def write_table(path, table):
    with _new_file(path) as file:
        writer = csv.DictWriter(file, AUDIT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def read_table(path):
    with path.open(encoding="utf-8", newline="") as file:
        for record in csv.DictReader(file):
            for key in ("pair_seed", "cap", "generated_tokens", "prefill_tokens", "first_difference_1_based"):
                record[key] = int(record[key]) if record[key] else None
            for key in ("V0_correct", "V1_correct", "token_prefix_match", "early_eos_full_match", "coupled"):
                if record[key] not in {"True", "False", ""}:
                    raise ValueError("Invalid Boolean evidence cell.")
                record[key] = record[key] == "True" if record[key] else None
            record["elapsed_seconds"] = float(record["elapsed_seconds"]) if record["elapsed_seconds"] else None
            yield record


def observed_pairs(table):
    groups = defaultdict(dict)
    seen = set()
    for row in table:
        cap, rid = row["cap"], row["pair_id"]
        if (rid, cap) in seen or cap not in {512, 1024}:
            raise ValueError("Duplicate or invalid pair-cap observation.")
        seen.add((rid, cap))
        groups[rid][cap] = row
    if any(set(group) != {512, 1024} for group in groups.values()):
        raise ValueError("The audit inventory must include both planned cap rows for every pair.")
    return [(group[512], group[1024]) for group in groups.values()
            if all(r["record_status"] == "OBSERVED" for r in group.values())]


def pairing_summary(planned_count, pairs):
    coupled = sum(a["coupled"] is True and b["coupled"] is True for a, b in pairs)
    early = [a for a, _ in pairs if a["early_eos_full_match"] is not None]
    prefix_matches = sum(a["token_prefix_match"] for a, _ in pairs)
    return {"planned_pairs": planned_count, "observed_complete_pairs": len(pairs), "accepted_pairs": coupled,
            "prefix_matches": prefix_matches, "prefix_match_fraction": prefix_matches / len(pairs) if pairs else None,
            "early_eos_pairs": len(early), "early_eos_full_matches": sum(a["early_eos_full_match"] for a in early),
            "early_eos_full_match_fraction": sum(a["early_eos_full_match"] for a in early) / len(early) if early else None,
            "mismatches": [{"pair_id": a["pair_id"], "reason": a["mismatch_reason"],
                            "first_difference_1_based": a["first_difference_1_based"]}
                           for a, _ in pairs if not a["coupled"]]}


def slices(table):
    out = defaultdict(list)
    for row in table:
        for name in ("all", "dataset/" + row["dataset"], "prefix_type/" + row["prefix_id"],
                     "question/" + row["question_id"], "prefix/" + row["question_id"] + "/" + row["prefix_id"]):
            out[name].append(row)
    return out


def labeled_stats(group, pairs, label):
    correct = label + "_correct"
    status = label + "_status"
    cap_stats, cost = {}, {}
    for cap in (512, 1024):
        rows = [r for r in group if r["cap"] == cap and r["record_status"] == "OBSERVED"]
        n = len(rows)
        statuses = dict(Counter(r[status] for r in rows))
        finishes = dict(Counter(r["finish_reason"] for r in rows))
        cap_stats[str(cap)] = {
            "planned_paths": sum(r["cap"] == cap for r in group), "observed_paths": n,
            "verification_status_counts": statuses, "termination_counts": finishes,
            "automatic_p": sum(r[correct] for r in rows) / n if n else None,
            "eos_fraction": finishes.get("eos", 0) / n if n else None,
            "cap_fraction": finishes.get("length", 0) / n if n else None,
            "missing_fraction": statuses.get("answer_missing", 0) / n if n else None,
            "unparseable_fraction": statuses.get("answer_unparseable", 0) / n if n else None,
        }
        cost[str(cap)] = {
            "all": moments([r["generated_tokens"] for r in rows]),
            "success": moments([r["generated_tokens"] for r in rows if r[correct]]),
            "failure": moments([r["generated_tokens"] for r in rows if not r[correct]]),
            "by_finish": {finish: moments([r["generated_tokens"] for r in rows if r["finish_reason"] == finish])
                          for finish in ("eos", "length")},
        }
    flips = {name: [] for name in FLIPS}
    continued = 0
    for short, long in pairs:
        old, new = short[correct], long[correct]
        label_flip = ("correct" if old else "failed") + "_to_" + ("correct" if new else "failed")
        flips[label_flip].append(long["generated_tokens"] - short["generated_tokens"])
        continued += old and long["generated_tokens"] > short["generated_tokens"]
    n = len(pairs)
    accuracy = {"by_cap": cap_stats, "coupled_pairs": n,
                "paired_flips": {k: len(v) for k, v in flips.items()},
                "paired_delta_p": (len(flips["failed_to_correct"]) - len(flips["correct_to_failed"])) / n if n else None}
    return accuracy, cost | {"paired_cost_delta_by_flip": {k: moments(v) for k, v in flips.items()}}, continued


def frontier_summary(table, budgets, label):
    group = defaultdict(lambda: defaultdict(list))
    for row in table:
        key = tuple(row[f] for f in PAIR_FIELDS)
        group[key][row["cap"]]
        if row["record_status"] == "OBSERVED" and row[label+"_correct"]:
            group[key][row["cap"]].append(row["generated_tokens"])
    entries = []
    for key, sizes in sorted(group.items()):
        histories = {str(cap): {"success": moments(values),
                               "miss_reason": "fewer_than_two_successes" if len(values) < 2 else None,
                               "points": {str(b): solve(values, b) if len(values) >= 2 else None for b in budgets}}
                     for cap, values in sorted(sizes.items())}
        entries.append(dict(zip(PAIR_FIELDS, key)) | {"caps": histories})
    aggregate = {}
    for b in budgets:
        points = [(entry["caps"]["512"]["points"][str(b)], entry["caps"]["1024"]["points"][str(b)])
                  for entry in entries]
        shared = [v["gain"] - u["gain"] for u, v in points if u is not None and v is not None]
        aggregate[str(b)] = {"planned_prefixes": len(points),
                             "estimable_512": sum(u is not None for u, _ in points),
                             "estimable_1024": sum(v is not None for _, v in points),
                             "shared_estimable": len(shared), "mean_gain_delta_on_shared": mean(shared) if shared else None}
    return {"by_budget": aggregate, "by_prefix": entries}


def analyze(table, budgets, status):
    complete_pairs = observed_pairs(table)
    pairing = pairing_summary(len(table) // 2, complete_pairs)
    by_slice = slices(table)
    results = {k: {"LEN01": status, "human_calibration": "PENDING"} for k in
               ("pairing_summary", "accuracy_comparison", "truncation_summary", "cost_summary", "frontier_summary")}
    results["pairing_summary"].update(pairing)
    for label in LABELS:
        accuracy, costs, truncation = {}, {}, {}
        for name, group in sorted(by_slice.items()):
            ids = {r["pair_id"] for r in group}
            matched = [(a, b) for a, b in complete_pairs if a["pair_id"] in ids and a["coupled"] and b["coupled"]]
            accuracy[name], costs[name], continued = labeled_stats(group, matched, label)
            truncation[name] = {"by_cap": accuracy[name]["by_cap"],
                                "recognized_correct_at_512_and_continued": continued if matched else None}
        results["accuracy_comparison"][label] = accuracy
        results["truncation_summary"][label] = truncation
        results["cost_summary"][label] = costs
        results["frontier_summary"][label] = frontier_summary(table, budgets, label)
    return results
