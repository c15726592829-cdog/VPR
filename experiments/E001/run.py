"""Orchestrate an approved E001 run, from immutable inputs through analysis."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
from itertools import chain
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

from experiments.CAL01.design import request_budget
from experiments.E001.analyze_results import analyze
from experiments.E001.construct_prefixes import construct
from experiments.E001.estimate_frontier import estimate
from experiments.E001.generate_rollouts import generate
from experiments.E001.prepare_data import prepare
from experiments.E001.verify_dual import verifier_view, verify_with_context
from experiments.PRE01.budget import RequestLedger
from experiments.PRE01.run import preserve_incomplete_materializations, run_lock
from vpr.io import read_config, rows, sha256, write_json, write_rows
from vpr.sampling import FrozenReference

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def validate_approval(config_path, config, freeze_commit):
    import yaml

    if config["experiment_id"] != "VPR-E001" or config["protocol_status"] != "approved":
        raise SystemExit("E001 requires the protocol owner to approve and commit the configuration.")
    if config.get("primary_verifier", "V0") != "V0" or config.get("sensitivity_verifier", "CAL01-V1.0") != "CAL01-V1.0":
        raise SystemExit("E001 requires V0 as the primary verifier and CAL01-V1.0 for sensitivity.")
    if not re.fullmatch(r"[0-9a-f]{40}", freeze_commit):
        raise SystemExit("Use the full approved protocol commit SHA.")
    path = config_path.resolve().relative_to(ROOT).as_posix()
    frozen = yaml.safe_load(git("show", f"{freeze_commit}:{path}"))
    if config != frozen:
        raise SystemExit("Run configuration differs from the approved commit.")
    head = git("rev-parse", "HEAD")
    subprocess.run(["git", "merge-base", "--is-ancestor", freeze_commit, head], cwd=ROOT, check=True)
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Commit all tracked code and configuration changes before a formal run.")
    return head


def write_prefix_artifacts(config, prepared, reference, construction_path, prefix_path, reference_path):
    if not construction_path.exists():
        write_rows(construction_path, construct(config, prepared, reference))
    if not prefix_path.exists():
        write_rows(prefix_path, (row for row in rows(construction_path) if row.get("kind") != "prefix_reference"))
    if not reference_path.exists():
        write_rows(reference_path, (row for row in rows(construction_path) if row.get("kind") == "prefix_reference"))


def verify_snapshot(config, meta_path, identity):
    if meta_path.exists():
        prior = json.loads(meta_path.read_text(encoding="utf-8"))
        if prior["identity"] != identity or prior["configuration"] != config:
            raise ValueError("Existing run was created from different code, inputs, or environment.")
        return
    write_json(meta_path, {
        "identity": identity,
        "configuration": config,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    })


def run(args):
    started = time.perf_counter()
    output = args.output.resolve()
    if output.is_relative_to(ROOT) or not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise SystemExit("Use a data directory outside the Git repository and a simple run ID.")
    config = read_config(args.config)
    head = validate_approval(args.config, config, args.freeze_commit)
    if platform.system() == "Windows":
        raise SystemExit("The Math-Verify timeout used for the formal run requires a POSIX host.")
    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("Requested CUDA is unavailable.")
    packages = ["torch", "transformers", "numpy", "scipy", "pyarrow", "huggingface-hub", "math-verify", "latex2sympy2-extended"]
    device_name = torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else platform.processor()
    identity = {
        "git_commit": head, "protocol_commit": args.freeze_commit, "run_id": args.run_id,
        "command": subprocess.list2cmdline([sys.executable, "-m", "experiments.E001.run", *sys.argv[1:]]),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "device": args.device, "device_name": device_name, "torch_cuda": torch.version.cuda,
        "config_sha256": sha256(args.config),
    }
    directory = output / args.run_id
    with run_lock(directory):
        run_pipeline(args, config, identity, directory, started)


def make_request_ledger(config, directory):
    generation = config["generation"]
    prefixes = config["prefixes"]
    questions = sum(item["count"] for item in config["datasets"].values())
    limits = request_budget(generation["rollouts_per_batch"], generation["max_new_tokens"], questions,
                            3 * questions, prefixes["reference_count"], prefixes["reference_max_new_tokens"])
    return RequestLedger(directory, {
        "minimal_check_max_new_tokens": 0,
        "max_prefix_tokens": limits["reference_new_token_cap"],
        "reference_max_new_tokens": prefixes["reference_max_new_tokens"],
        "max_rollouts": limits["rollout_requests"],
        "max_new_tokens": generation["max_new_tokens"],
    })


def run_pipeline(args, config, identity, directory, started):
    from jsonschema import Draft202012Validator

    verify_snapshot(config, directory / "run_manifest.json", identity)
    preserve_incomplete_materializations(directory)
    ledger_dir = directory / "request_ledger"
    ledger = make_request_ledger(config, ledger_dir)
    questions_path = directory / "questions.jsonl"
    data_manifest = directory / "data_manifest.json"
    if not questions_path.exists() or not data_manifest.exists():
        prepare(config, directory, args.data_source_dir)
    elif sha256(questions_path) != json.loads(data_manifest.read_text(encoding="utf-8"))["selected_sha256"]:
        raise ValueError("Selected questions do not match the data manifest.")
    construction_path = directory / "prefix_construction.jsonl"
    prefix_path = directory / "prefixes.jsonl"
    reference_path = directory / "prefix_references.jsonl"
    verified_path = directory / "rollouts.jsonl"
    dual_schema = json.loads((ROOT / "results/E001/dual_verification.schema.json").read_text(encoding="utf-8"))
    dual_validator = Draft202012Validator(dual_schema)
    if not verified_path.exists():
        reference = FrozenReference(config["model"], args.device)
        write_prefix_artifacts(config, rows(questions_path), ledger.wrap("reference", reference),
                               construction_path, prefix_path, reference_path)
        parts = generate(config, args.run_id, rows(prefix_path), directory / "rollout_parts",
                         ledger.wrap("rollout", reference))
        schema = json.loads((ROOT / "results/E001/schema.json").read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)

        def verify_parts():
            records = chain.from_iterable(rows(part) for part in parts)
            for row in verify_with_context(records, rows(prefix_path), reference.tokenizer):
                validator.validate(row)
                dual_validator.validate(row)
                yield row

        write_rows(verified_path, verify_parts())
    rollouts = list(rows(verified_path))
    for row in rollouts:
        dual_validator.validate(row)
    analysis_files = []
    for label, suffix in (("V0", ""), ("V1", "_v1")):
        labeled = verifier_view(rollouts, label)
        estimate_path = directory / f"frontier{suffix}.jsonl"
        if not estimate_path.exists():
            write_rows(estimate_path, estimate(config, rows(prefix_path), labeled, require_complete=True))
        analysis_path = directory / f"analysis{suffix}.json"
        if not analysis_path.exists():
            write_json(analysis_path, analyze(config, rows(estimate_path)) | {
                "verifier": label, "verification_role": "primary" if label == "V0" else "sensitivity",
            })
        analysis_files.extend((estimate_path, analysis_path))
    performance = directory / "request_performance.json"
    if not performance.exists():
        write_json(performance, ledger.performance())
    artifact_paths = (
        directory / "run_manifest.json", questions_path, data_manifest, construction_path, prefix_path, reference_path,
        verified_path, *analysis_files,
        performance, *sorted(ledger_dir.glob("*.json")),
    )
    checksums = {path.relative_to(directory).as_posix(): sha256(path) for path in artifact_paths}
    completion_path = directory / "completion.json"
    if completion_path.exists():
        recorded = json.loads(completion_path.read_text(encoding="utf-8"))["sha256"]
        if recorded != checksums:
            raise ValueError("Completed artifact hashes differ from the completion record.")
        return
    references = list(rows(reference_path))
    write_json(completion_path, {
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "rollout_count": len(rollouts),
        "generation_tokens": sum(row["generated_tokens"] for row in rollouts),
        "rollout_prefill_tokens": sum(row["prefix_tokens"] for row in rollouts),
        "prefix_reference_count": len(references),
        "prefix_reference_generated_tokens": sum(row["token_count"] for row in references),
        "prefix_reference_prefill_tokens": sum(row["prefill_tokens"] for row in references),
        "rollout_generation_seconds": sum(row["elapsed_seconds"] for row in rollouts),
        "prefix_generation_seconds": sum(row["elapsed_seconds"] for row in references),
        "this_invocation_seconds": time.perf_counter() - started,
        "sha256": checksums,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--freeze-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-source-dir", type=Path)
    args = parser.parse_args()
    run(args)
