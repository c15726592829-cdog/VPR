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

from experiments.E001.analyze_results import analyze
from experiments.E001.construct_prefixes import construct
from experiments.E001.estimate_frontier import estimate
from experiments.E001.generate_rollouts import generate
from experiments.E001.prepare_data import prepare
from experiments.E001.verify_answers import verify_rollouts
from vpr.io import read_config, rows, sha256, write_json, write_rows
from vpr.sampling import FrozenReference

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def validate_approval(config_path, config, freeze_commit):
    import yaml

    if config["experiment_id"] != "VPR-E001" or config["protocol_status"] != "approved":
        raise SystemExit("E001 requires the protocol owner to approve and commit the configuration.")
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
    from jsonschema import Draft202012Validator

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
    verify_snapshot(config, directory / "run_manifest.json", identity)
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
    if not verified_path.exists():
        reference = FrozenReference(config["model"], args.device)
        write_prefix_artifacts(config, rows(questions_path), reference, construction_path, prefix_path, reference_path)
        parts = generate(config, args.run_id, rows(prefix_path), directory / "rollout_parts", reference)
        schema = json.loads((ROOT / "results/E001/schema.json").read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)

        def verify_parts():
            for row in verify_rollouts(chain.from_iterable(rows(part) for part in parts)):
                validator.validate(row)
                yield row

        write_rows(verified_path, verify_parts())
    estimate_path = directory / "frontier.jsonl"
    if not estimate_path.exists():
        write_rows(estimate_path, estimate(config, rows(prefix_path), rows(verified_path), require_complete=True))
    analysis_path = directory / "analysis.json"
    if not analysis_path.exists():
        write_json(analysis_path, analyze(config, rows(estimate_path)))
    artifact_paths = (
        questions_path, data_manifest, construction_path, prefix_path, reference_path,
        verified_path, estimate_path, analysis_path,
    )
    completion_path = directory / "completion.json"
    if completion_path.exists():
        recorded = json.loads(completion_path.read_text(encoding="utf-8"))["sha256"]
        if recorded != {path.name: sha256(path) for path in artifact_paths}:
            raise ValueError("Completed artifact hashes differ from the completion record.")
        return
    rollouts = list(rows(verified_path))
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
        "sha256": {path.name: sha256(path) for path in artifact_paths},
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
