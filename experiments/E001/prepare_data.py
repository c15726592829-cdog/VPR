"""Read the pinned public data shards and select development questions."""

import json
from pathlib import Path

from vpr.io import rows, seed_for, sha256, write_json, write_rows
from vpr.verification import boxed_answer


def select_questions(config, tables):
    selected = []
    for dataset, spec in config["datasets"].items():
        candidates = []
        for shard in spec["files"]:
            for position, record in enumerate(tables[dataset, shard]):
                question_id = f"{dataset}:{spec['split']}:{shard.split('/')[0]}:{position}"
                candidates.append({
                    "dataset": dataset,
                    "dataset_revision": spec["revision"],
                    "question_id": question_id,
                    "question": record["question" if dataset == "gsm8k" else "problem"],
                    "ground_truth": extract_truth(dataset, record),
                    "source_shard": shard,
                    "source_row": position,
                })
        candidates.sort(key=lambda q: seed_for(config["base_seed"], "question", q["question_id"]))
        if len(candidates) < spec["count"]:
            raise ValueError(f"Insufficient questions for {dataset}.")
        selected.extend(candidates[:spec["count"]])
    return selected


def extract_truth(dataset, record):
    if dataset == "gsm8k":
        return record["answer"].rsplit("####", 1)[-1].strip() if "####" in record["answer"] else ""
    return boxed_answer(record["solution"]) or ""


def read_tables(config, source_directory=None):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    tables, checksums = {}, {}
    for dataset, spec in config["datasets"].items():
        for shard, expected_sha in spec["files"].items():
            if source_directory is None:
                path = hf_hub_download(spec["id"], shard, repo_type="dataset", revision=spec["revision"])
            else:
                path = Path(source_directory) / dataset / shard
            actual_sha = sha256(path)
            if actual_sha != expected_sha:
                raise ValueError(f"Unexpected pinned shard SHA-256 for {dataset}/{shard}.")
            tables[dataset, shard] = pq.read_table(path).to_pylist()
            checksums[f"{dataset}/{shard}"] = actual_sha
    return tables, checksums


def prepare(config, output_dir, source_directory=None):
    tables, checksums = read_tables(config, source_directory)
    questions = select_questions(config, tables)
    target = Path(output_dir) / "questions.jsonl"
    if target.exists():
        if list(rows(target)) != questions:
            raise ValueError("Existing development questions differ from pinned selection.")
    else:
        write_rows(target, questions)
    manifest_path = target.with_name("data_manifest.json")
    manifest = {
        "source_sha256": checksums,
        "selected_sha256": sha256(target),
        "questions": len(questions),
        "gold_extraction_missing": sum(not q["ground_truth"] for q in questions),
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing data manifest differs from pinned selection.")
    else:
        write_json(manifest_path, manifest)
    return target


if __name__ == "__main__":
    import argparse

    from vpr.io import read_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-source-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.output.resolve().is_relative_to(root):
        parser.error("Use an output directory outside the Git repository.")
    print(prepare(read_config(args.config), args.output, args.data_source_dir))
