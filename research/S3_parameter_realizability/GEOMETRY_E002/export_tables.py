"""Flatten archived E002 values for review. No fitting, inference or model calls."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess


def export(folder, check):
    def table(name, rows):
        s = io.StringIO(newline="")
        writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        payload = s.getvalue().encode("utf-8")
        file = folder / (name + ".csv")
        if check:
            old = file.read_bytes()
            if old != payload:
                raise ValueError(f"Mismatch in {name}")
        else:
            with file.open("xb") as handle:
                handle.write(payload)
        print(name, len(rows), hashlib.sha256(payload).hexdigest())

    def load(name):
        return json.loads((folder / (name + ".json")).read_bytes())

    points = load("points")
    paired = load("bootstrap_summary")["paired"]
    source = load("input_checks")["g32_commit"]
    path = ("validation/RQ03_S3_GEOMETRY_E001_EXEC01/geometry-e001-g32-001/"
            "final/labeled_score_dataset.json")
    blob = subprocess.check_output(["git", "show", source + ":" + path])
    if hashlib.sha256(blob).hexdigest() != load("provenance")["input_sha256"]:
        raise ValueError("Source mismatch")
    groups = {}
    for item in json.loads(blob):
        key, name = item["prefix_id"], item["dataset"]
        if groups.setdefault(key, name) != name:
            raise ValueError("Dataset changed across rows")
    scores, detail, pairs = [], [], []
    for variant, data in points.items():
        for label, study in data.items():
            for d, cell in study["grid"].items():
                for method, entry in cell["methods"].items():
                    key = dict(variant=variant, label=label, d=d, method=method)
                    row = dict(key)
                    for field in ("status", "scale", "chi", "projected_energy", "representation_loss",
                                  "constraint_loss", "rank", "constraint_rank", "active"):
                        row[field] = entry[field]
                    for batch in ("A", "B"):
                        metrics = entry[batch]
                        for field in ("W", "J", "conditional", "equal_question", "all_cost", "failure",
                                      "dp", "centered_dp", "L", "negative", "worst", "kl"):
                            row[batch + "_" + field] = metrics[field] if metrics else None
                        if metrics:
                            for i, prefix in enumerate(metrics["prefix"]):
                                pid = f"X{i:02}"
                                if prefix["n"] != study[batch]["counts"][i]:
                                    raise ValueError("Count mismatch")
                                detail.append(dict(key, batch=batch, prefix_id=pid, dataset=groups[pid],
                                                   **prefix))
                    scores.append(row)
    for label, data in paired.items():
        for contrast, v in data.items():
            lo, hi = v["interval"] or (None, None)
            pairs.append(dict(label=label, contrast=contrast, point=v["point"], nominal=v["nominal"],
                              lo=lo, hi=hi, valid=v["valid"], planned=v["planned"], sign=v["sign"]))
    table("point_summary", scores)
    table("prefix_summary", detail)
    table("paired_intervals", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    export(args.archive, args.check)
