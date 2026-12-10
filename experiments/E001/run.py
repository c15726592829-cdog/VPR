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
import time
from uuid import uuid4

from experiments.CAL01.design import request_budget
from experiments.E001.analyze_results import analyze
from experiments.E001.construct_prefixes import construct
from experiments.E001.estimate_frontier import estimate
from experiments.E001.generate_rollouts import generate
from experiments.E001.formal import FORMAL, PROTOCOL, TASK, persist_inputs, validate_design, validate_resource, verify_inputs
from experiments.E001.verify_dual import verifier_view, verify_with_context
from experiments.PRE01.authorization import activate_allocation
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
    if config_path.resolve() != FORMAL:
        raise SystemExit("Use the formal E001 configuration; historical configs are read-only.")
    validate_design(config)
    if not re.fullmatch(r"[0-9a-f]{40}", freeze_commit):
        raise SystemExit("Use the full approved protocol commit SHA.")
    path = config_path.resolve().relative_to(ROOT).as_posix()
    frozen = yaml.safe_load(git("show", f"{freeze_commit}:{path}"))
    if config != frozen:
        raise SystemExit("Run configuration differs from the approved commit.")
    head = git("rev-parse", "HEAD")
    if head != freeze_commit:
        raise SystemExit("Use the exact approved E001 code and protocol commit.")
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
    if platform.system() != "Linux" or args.device != "cuda:0":
        raise SystemExit("Formal E001 uses one allocated Linux GPU through cuda:0.")
    if args.authorization.resolve().is_relative_to(ROOT):
        raise SystemExit("Keep the GPU allocation record outside the Git repository.")
    config_sha = sha256(args.config)
    protocol_sha = sha256(PROTOCOL)
    allocation = json.loads(args.authorization.read_text(encoding="utf-8"))

    def before_request():
        return validate_resource(allocation, config, head, config_sha, protocol_sha, args.run_id)

    before_request()
    gpu = activate_allocation(allocation, task=TASK)
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise SystemExit("E001 requires the single allocated BF16-capable H20.")
    torch.cuda.set_per_process_memory_fraction(8 * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    questions, verification = verify_inputs(config, args.data_source_dir, args.model_dir)
    packages = ["torch", "transformers", "numpy", "scipy", "pyarrow", "huggingface-hub", "math-verify", "latex2sympy2-extended"]
    identity = {
        "git_commit": head, "protocol_commit": args.freeze_commit, "run_id": args.run_id,
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "device": args.device, "device_name": gpu["model"], "gpu_uuid": gpu["physical_gpu_uuid"],
        "torch_cuda": torch.version.cuda, "config_sha256": config_sha, "protocol_sha256": protocol_sha,
        "preflight": verification,
    }
    directory = output / args.run_id
    with run_lock(directory):
        run_pipeline(args, config, identity, directory, started, questions, before_request)


def make_request_ledger(config, directory, before_request=lambda: None):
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
    }, before_request)


def run_pipeline(args, config, identity, directory, started, questions, before_request):
    from jsonschema import Draft202012Validator

    verify_snapshot(config, directory / "run_manifest.json", identity)
    preserve_incomplete_materializations(directory)
    ledger_dir = directory / "request_ledger"
    ledger = make_request_ledger(config, ledger_dir, before_request)
    questions_path = directory / "questions.jsonl"
    data_manifest = directory / "data_manifest.json"
    persist_inputs(directory, questions, identity["preflight"])
    construction_path = directory / "prefix_construction.jsonl"
    prefix_path = directory / "prefixes.jsonl"
    reference_path = directory / "prefix_references.jsonl"
    verified_path = directory / "rollouts.jsonl"
    dual_schema = json.loads((ROOT / "results/E001/dual_verification.schema.json").read_text(encoding="utf-8"))
    dual_validator = Draft202012Validator(dual_schema)
    if not verified_path.exists():
        before_request()
        import torch

        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        reference = FrozenReference(config["model"], args.device, verified_local_snapshot=args.model_dir)
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - begin
        if reference.model.training or any(p.requires_grad for p in reference.model.parameters()):
            raise ValueError("E001 reference weights must remain frozen.")
        largest_input = max(len(reference.prompt_ids(config["prefixes"]["prompt"].format(question=q["question"])))
                            for q in questions)
        if (largest_input + config["prefixes"]["cut_tokens"] + config["generation"]["max_new_tokens"]
                > reference.model.config.max_position_embeddings):
            raise ValueError("The frozen prompts and continuation budget exceed model context.")
        write_prefix_artifacts(config, rows(questions_path), ledger.wrap("reference", reference),
                               construction_path, prefix_path, reference_path)
        parts = generate(config, args.run_id, rows(prefix_path), directory / "rollout_parts",
                         ledger.wrap("rollout", reference))
        schema = json.loads((ROOT / "results/E001/schema.json").read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)

        def verify_parts():
            def batches():
                for number, part in enumerate(parts, 1):
                    print(f"E001 completed batch checkpoints: {number}; reserved rollouts: {ledger.counts['rollout']}.",
                          flush=True)
                    yield rows(part)

            records = chain.from_iterable(batches())
            for row in verify_with_context(records, rows(prefix_path), reference.tokenizer):
                validator.validate(row)
                dual_validator.validate(row)
                yield row

        anomaly = None
        try:
            write_rows(verified_path, verify_parts())
        except BaseException as error:
            anomaly = type(error).__name__
            raise
        finally:
            write_json(directory / "invocations" / (uuid4().hex + ".json"), {
                "allocation_file_sha256": sha256(args.authorization), "model_load_seconds": load_seconds,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "sampling_phase_seconds": time.perf_counter() - begin, "anomaly": anomaly,
            })
            del reference
            torch.cuda.empty_cache()
    rollouts = list(rows(verified_path))
    for row in rollouts:
        dual_validator.validate(row)
    prefix_rows = list(rows(prefix_path))
    ref_count = len(questions) * config["prefixes"]["reference_count"]
    rollout_count = sum(row["prefix_token_ids"] is not None for row in prefix_rows) * 2 * config["generation"]["rollouts_per_batch"]
    if (len(prefix_rows) != len(questions) * 3 or len(rollouts) != rollout_count
            or ledger.counts["rollout"] != rollout_count or ledger.counts["reference"] != ref_count):
        raise ValueError("E001 ledger, planned prefixes and verified rollout counts do not reconcile.")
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
        performance, *sorted(ledger_dir.glob("*.json")), *sorted((directory / "invocations").glob("*.json")),
        *sorted((directory / "rollout_parts").glob("*.jsonl")),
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
    parser.add_argument("--data-source-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args()
    run(args)
