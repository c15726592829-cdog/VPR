"""Prepare blinded review files and compute design-weighted agreement after adjudication."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from html import escape
from math import isclose
from pathlib import Path

from vpr.io import _new_file, rows, write_json


COLUMNS = ("review_id", "reviewer_id", "human_verdict", "reason_code",
           "extracted_final_answer", "reviewer_notes")
VERDICTS = {"CORRECT", "INCORRECT", "UNCERTAIN"}
REASONS = {"equivalent", "format_only", "symbolic_equivalent", "not_equivalent", "missing_final",
           "truncated_before_final", "conflicting_finals", "ambiguous_gold", "equivalence_uncertain",
           "context_uncertain"}
ROOT = Path(__file__).resolve().parents[2]


def review_packet(queue, directory):
    with _new_file(directory / "review.html") as file:
        file.write("""<!doctype html>
<meta charset="utf-8">
<title>CAL01 blinded answer review</title>
<style>body{max-width:68rem;margin:2rem auto;padding:0 1rem;font:1rem/1.5 system-ui}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f4f6;padding:.75rem}
section{border-top:1px solid #ccd2d8;padding:1rem 0}</style>
<h1>CAL01 答案盲审</h1>
<p>逐条阅读问题、参考答案和完整 assistant 回复。判断明确终答是否在题意和单位上等价。
预填前缀与本次后缀供核对边界。先独立填写 CSV，再交协调员。请使用 UTF-8，并保留 review_id。</p>
<p>CORRECT（明确且等价）、INCORRECT（明确不等价或可判断为缺少终答）、
UNCERTAIN（冲突、金标歧义或证据不足）。说明判定依据与取出的终答。截断且已给出明确终答仍可判定。</p>
<p>原因代码：equivalent、format_only、symbolic_equivalent、not_equivalent、missing_final、
truncated_before_final、conflicting_finals、ambiguous_gold、equivalence_uncertain、context_uncertain。</p>
""")
        for item in queue:
            rid = escape(item["review_id"])
            context = item["assistant_context"]
            file.write(f"<section><h2>{rid}</h2>\n")
            for title, content in (
                ("原问题", item["question"]), ("参考答案", item["ground_truth"]),
                ("完整 assistant 回复", context["assistant_full_text"]),
                ("预填 assistant 前缀", context["assistant_prefix_text"]),
                ("本次后缀", item["response_text"]), ("Chat prompt", context["chat_prompt_text"]),
            ):
                file.write(f"<h3>{title}</h3><pre>{escape(content)}</pre>\n")
            file.write("</section>\n")
    with _new_file(directory / "annotations_template.csv") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows((item["review_id"], "", "", "", "", "") for item in queue)


def read_annotations(path, known):
    entries = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Review CSV does not match the annotation template.")
        for raw in reader:
            if None in raw or any(v is None for v in raw.values()):
                raise ValueError("Invalid annotation row width.")
            row = {k: v.strip() for k, v in raw.items()}
            rid = row["review_id"]
            if rid not in known or rid in entries:
                raise ValueError("Unknown or duplicate review ID.")
            if not row["reviewer_id"] or row["human_verdict"] not in VERDICTS or row["reason_code"] not in REASONS:
                raise ValueError("Annotator, verdict, or reason is missing or invalid.")
            if row["human_verdict"] == "CORRECT" and not row["extracted_final_answer"]:
                raise ValueError("CORRECT requires an explicit extracted answer.")
            entries[rid] = row
    people = {item["reviewer_id"] for item in entries.values()}
    if len(people) != 1:
        raise ValueError("Each submission must contain rows from exactly one reviewer.")
    return entries, people.pop()


def _fraction(num, den):
    return num / den if den else None


def _metrics(group):
    counts = Counter()
    weights = Counter()
    agreement = 0.
    initial_disagreements = 0
    for item, first, second, human, auto in group:
        prediction = "CORRECT" if auto else "INCORRECT"
        cell = f"{prediction}/{human}"
        weight = item["sampling_weight"]
        counts[cell] += 1
        weights[cell] += weight
        agreement += weight * (first == second)
        initial_disagreements += first != second
    tp, fp = weights["CORRECT/CORRECT"], weights["CORRECT/INCORRECT"]
    fn, tn = weights["INCORRECT/CORRECT"], weights["INCORRECT/INCORRECT"]
    uncertain = weights["CORRECT/UNCERTAIN"] + weights["INCORRECT/UNCERTAIN"]
    total = sum(weights.values())
    cells = [f"{auto}/{human}" for auto in ("CORRECT", "INCORRECT") for human in sorted(VERDICTS)]
    return {
        "reviewed": len(group), "weighted_population": total,
        "raw_confusion_auto_by_human": {cell: counts[cell] for cell in cells},
        "weighted_confusion_auto_by_human": {cell: weights[cell] for cell in cells},
        "auto_human_agreement_among_decided": _fraction(tp + tn, tp + fp + fn + tn),
        "inter_rater_agreement_before_adjudication": _fraction(len(group) - initial_disagreements, len(group)),
        "weighted_inter_rater_agreement_before_adjudication": _fraction(agreement, total),
        "initial_disagreements": initial_disagreements,
        "false_positive_rate": _fraction(fp, fp + tn), "false_negative_rate": _fraction(fn, fn + tp),
        "uncertain_fraction": _fraction(uncertain, total),
        "decided_weight": tp + fp + fn + tn,
    }


def summarize(linkage, first_path=None, second_path=None, adjudication_path=None, *, v1=None):
    index = {entry["review_id"]: entry for entry in linkage}
    if not index or len(index) != len(linkage):
        raise ValueError("Linkage must have unique review IDs.")
    groups = defaultdict(list)
    for item in linkage:
        groups[tuple(item["stratum"])].append(item)
    for group in groups.values():
        for item in group:
            p = len(group) / item["population_count"]
            if (not 0 < p <= 1 or item["sample_count"] != len(group)
                    or not isclose(item["inclusion_probability"], p)
                    or not isclose(item["sampling_weight"], 1 / p)
                    or item["population_count"] != group[0]["population_count"]):
                raise ValueError("Inconsistent inclusion probability or stratum population.")
    known = set(index)
    if v1 is not None and (set(v1) != known or any(type(value) is not bool for value in v1.values())):
        raise ValueError("Candidate predictions must match the blinded review IDs.")
    status = {"sample_count": len(known), "strata": len(groups),
              "weighted_population": sum(g[0]["population_count"] for g in groups.values())}
    first, a = read_annotations(first_path, known) if first_path else ({}, None)
    second, b = read_annotations(second_path, known) if second_path else ({}, None)
    if a and a == b:
        raise ValueError("The two reviewers must be distinct.")
    if set(first) != known or set(second) != known:
        if adjudication_path:
            raise ValueError("Adjudication requires two complete initial submissions.")
        return status | {"status": "PENDING", "first_records": len(first), "second_records": len(second),
                         "human_metrics": None, "blocker": "Two complete independent reviews required."}
    disagreements = {rid for rid in known if first[rid]["human_verdict"] != second[rid]["human_verdict"]}
    third, c = read_annotations(adjudication_path, disagreements) if adjudication_path else ({}, None)
    if c and c in {a, b}:
        raise ValueError("The adjudicator must be distinct from both reviewers.")
    if set(third) != disagreements:
        return status | {"status": "PENDING", "first_records": len(first), "second_records": len(second),
                         "initial_disagreements": len(disagreements), "adjudicated": len(third),
                         "human_metrics": None, "blocker": "Independent adjudication is incomplete."}

    def evaluate(predictions):
        all_rows = []
        slices = defaultdict(list)
        for rid, item in index.items():
            left, right = first[rid]["human_verdict"], second[rid]["human_verdict"]
            final = third[rid]["human_verdict"] if rid in third else left
            row = item, left, right, final, predictions[rid]
            all_rows.append(row)
            dataset, length, _, finish = item["stratum"]
            for label, value in (("dataset", dataset), ("length", length), ("finish", finish)):
                slices[label, value].append(row)
        return {"all": _metrics(all_rows), "by_stratum_margin": {
            label + "/" + value: _metrics(group) for (label, value), group in sorted(slices.items())
        }}

    return status | {"status": "COMPLETE", "first_records": len(first), "second_records": len(second),
                     "adjudicated": len(third), "human_metrics": {
                         "V0": evaluate({rid: value["automatic_correct"] for rid, value in index.items()}),
                         "V1": evaluate(v1) if v1 is not None else None,
                     },
                     "uncertainty": "Design-weighted descriptive estimates. Sparse strata and repeated questions limit inference."}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("linkage", "v1", "first", "second", "adjudication", "output"):
        parser.add_argument("--" + name, type=Path, required=name in {"linkage", "output"})
    args = parser.parse_args()
    if any(path and path.resolve().is_relative_to(ROOT) for path in vars(args).values()):
        parser.error("Keep linkage, judgments, and restricted statistics outside the repository.")
    prediction_rows = list(rows(args.v1)) if args.v1 else []
    v1 = {item["review_id"]: item["V1_correct"] for item in prediction_rows}
    if len(v1) != len(prediction_rows):
        parser.error("Duplicate V1 prediction IDs.")
    write_json(args.output, summarize(list(rows(args.linkage)), args.first, args.second,
                                      args.adjudication, v1=v1 if args.v1 else None))


if __name__ == "__main__":
    main()
