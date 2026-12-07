"""Prepare PRE01 assets or run the separately authorized, capped engineering pilot."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.metadata
from itertools import chain
import json
import os
from pathlib import Path
import platform
import re
import subprocess
from time import perf_counter

from jsonschema import Draft202012Validator

from experiments.E001.calibrate_verifier import draw_calibration_sample
from experiments.E001.construct_prefixes import construct
from experiments.E001.estimate_frontier import estimate
from experiments.E001.generate_rollouts import generate
from experiments.E001.verify_answers import verify_rollouts
from experiments.PRE01.assets import prepare_data, save_checkpoint, verify_model
from experiments.PRE01.authorization import activate_allocation, checked_window
from experiments.PRE01.budget import RequestLedger
from experiments.PRE01.config import PRE01, ROOT, load_profile
from experiments.PRE01.reporting import audit_rollouts, summarize
from vpr.assistant_context import context_index, restore_assistant_context
from vpr.io import rows, seed_for, sha256, write_json, write_rows
from vpr.sampling import FrozenReference
from vpr.verification import verify_answer


def schema(name):
    source = ROOT / f"results/E001/{name}"
    document = json.loads(source.read_text(encoding="utf-8"))
    if name == "schema.json":
        document["properties"]["experiment_id"] = {"const": "VPR-PRE01"}
    return Draft202012Validator(document)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "active.lock"
    with path.open("x", encoding="utf-8") as file:
        file.write(f"{os.getpid()}\n")
    try:
        yield
    finally:
        path.unlink()


def preserve_incomplete_materializations(output):
    """Under the run lock, archive derived files interrupted between writes."""
    for path in output.rglob("*.partial"):
        if path.parent.name == "request_ledger":
            raise RuntimeError("A ledger write was interrupted. Verify the reserved request before any continuation.")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path.rename(path.with_name(f"{path.name}.{stamp}.interrupted"))


def ensure_rows(path, content):
    if not path.exists():
        write_rows(path, content)


def execute_pipeline(profile, config, questions, output, reference, ledger, *, timeout=5):
    """Materialize durable checkpoints. A minimal request must pass before other generation."""
    generation_started = perf_counter()
    minimum = output / "minimal_check.json"
    validator = schema("schema.json")
    dec = config["generation"] | {"max_new_tokens": profile["minimal_check_max_new_tokens"]}
    if not minimum.exists():
        q = questions[0]
        input_ids = list(reference.prompt_ids(config["prefixes"]["prompt"].format(question=q["question"])))
        min_seed = seed_for(config["base_seed"], "minimal", q["question_id"])
        response = ledger.wrap("minimal", reference)(input_ids, min_seed, dec)
        tokens = response["generated_token_ids"]
        eos = tokens[-1] in config["model"]["eos_token_ids"]
        if (eos != (response["finish_reason"] == "eos")
                or (not eos and len(tokens) != dec["max_new_tokens"])
                or response["response_text"] != reference.render(tokens)):
            raise RuntimeError("Minimal rollout EOS, suffix decode or length validation failed.")
        verified = next(verify_rollouts(iter([response | {
            "dataset": q["dataset"], "ground_truth": q["ground_truth"],
        }]), timeout=timeout))
        if verified["verification_status"] in {"gold_unparseable", "verification_error", "verification_timeout"}:
            raise RuntimeError("Minimal verifier check did not complete successfully.")
        tmp = output / "minimal_check.jsonl"
        ensure_rows(tmp, [verified | {"input_tokens": len(input_ids), "new_tokens": len(tokens)}])
        if list(rows(tmp))[0]["generated_token_ids"] != tokens:
            raise RuntimeError("Minimal JSONL round trip failed.")
        write_json(minimum, {"status": "PASS", "seed": min_seed, "prefill": len(input_ids), "new_tokens": len(tokens)})

    staged = output / "prefix_construction.jsonl"
    ensure_rows(staged, construct(config, questions, ledger.wrap("reference", reference)))
    prefix_path = output / "prefixes.jsonl"
    ensure_rows(prefix_path, (r for r in rows(staged) if "prefix_id" in r))
    ensure_rows(output / "prefix_references.jsonl", (r for r in rows(staged) if r.get("kind") == "prefix_reference"))
    prefixes = list(rows(prefix_path))
    if len(prefixes) != profile["planned_prefixes"]:
        raise RuntimeError("PRE01 planned-prefix inventory differs from its profile.")
    index = context_index(prefixes)
    verifier_seconds = 0.
    all_verified = output / "rollouts.jsonl"
    if not all_verified.exists():
        verified_parts = []
        for part in generate(config, output.name, prefixes, output / "rollout_parts", ledger.wrap("rollout", reference)):
            destination = output / "verified_parts" / part.name
            if not destination.exists():
                start = perf_counter()
                verified = list(verify_rollouts(rows(part), timeout=timeout))
                if any(r["verification_status"] == "gold_unparseable" for r in verified) or all(
                    r["verification_status"] in {"verification_error", "verification_timeout"} for r in verified
                ):
                    raise RuntimeError("Systematic verifier exception or invalid gold in this batch.")
                for row in verified:
                    validator.validate(row)
                    row["assistant_context"] = restore_assistant_context(row, index, reference.tokenizer)
                    secondary = verify_answer(row["dataset"], row["assistant_context"]["assistant_full_text"],
                                              row["ground_truth"], timeout=timeout)
                    row["full_answer_diagnostic"] = {
                        "correct": secondary.correct, "verification_status": secondary.verification_status,
                        "extracted_answer": secondary.extracted_answer,
                        "differs_from_primary": (secondary.correct != row["correct"]
                                                 or secondary.extracted_answer != row["extracted_answer"]),
                    }
                verifier_seconds += perf_counter() - start
                ensure_rows(destination, verified)
            verified_parts.append(destination)
        ensure_rows(all_verified, chain.from_iterable(rows(part) for part in verified_parts))
    analysis_started = perf_counter()
    verified = list(rows(all_verified))
    front = output / "frontier.jsonl"
    ensure_rows(front, estimate(config, prefixes, verified, require_complete=True))
    analysis = summarize(config, questions, list(rows(front)), verified)
    save_checkpoint(output / "analysis.json", analysis)
    queue, linkage = draw_calibration_sample(config, questions, verified)
    blinded = schema("calibration_review_item.schema.json")
    for row in queue:
        blinded.validate(row)
    ensure_rows(output / "calibration/blinded/review_queue.jsonl", queue)
    ensure_rows(output / "calibration/restricted/review_linkage.jsonl", linkage)
    samples, categories = audit_rollouts(config, verified)
    ensure_rows(output / "audit_rollout_sample.jsonl", samples)
    save_checkpoint(output / "calibration/summary.json", {
        "annotation_status": "PENDING", "blinded_reviews": len(queue), "all_rollouts": len(verified),
        "full_answer_primary_disagreements": sum(r["full_answer_diagnostic"]["differs_from_primary"] for r in verified),
        "audit_sample_categories": categories,
    })
    return {
        "verification_seconds_this_invocation": verifier_seconds,
        "analysis_seconds_this_invocation": perf_counter() - analysis_started,
        "pipeline_seconds_this_invocation": perf_counter() - generation_started,
    }


def finish(output, performance):
    completion = output / "completion.json"
    if completion.exists():
        manifest = json.loads(completion.read_text(encoding="utf-8"))
        if any(sha256(output / path) != value["sha256"] for path, value in manifest["files"].items()):
            raise ValueError("Completed PRE01 data hash mismatch.")
        return
    artifacts = [file for file in output.rglob("*") if file.is_file() and file.name != "active.lock"]
    performance["artifact_bytes_before_reports"] = sum(file.stat().st_size for file in artifacts)
    if not (output / "performance.json").exists():
        save_checkpoint(output / "performance.json", performance)
    artifacts.append(output / "performance.json")
    save_checkpoint(completion, {
        "status": "ENGINEERING_EXECUTED_PENDING_REVIEW", "formal_e001": "NOT_RUN",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "files": {file.relative_to(output).as_posix(): {"bytes": file.stat().st_size, "sha256": sha256(file)}
                  for file in sorted(artifacts)},
    })


def main(args):
    started = perf_counter()
    profile, config, baseline = load_profile(args.config)
    if args.output.resolve().is_relative_to(ROOT) or not re.fullmatch(r"pre01-[a-zA-Z0-9_-]+", args.run_id):
        raise ValueError("Use a PRE01 run ID and a data root outside the repository.")
    if args.execute and not args.authorization:
        raise PermissionError("A specific current GPU allocation is required before real inference.")
    output = args.output.resolve() / args.run_id
    if not args.execute:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        questions, data = prepare_data(config, baseline, args.datasets, output, args.confirmation_exclusions)
        model = verify_model(args.model, config["model"], require_weights=False)
        evidence = {"experiment_id": config["experiment_id"], "tested_commit": git("rev-parse", "HEAD"),
                    "config_sha256": sha256(args.config), "formal_e001": "NOT_RUN", "pre01_real_inference": "NOT_RUN",
                    "question_count": len(questions), "data": data, "model": model}
        save_checkpoint(output / "asset_preparation.json", evidence)
        print(json.dumps(evidence, ensure_ascii=False))
        return

    if args.authorization.resolve().is_relative_to(ROOT):
        raise PermissionError("A GPU allocation record belongs outside the Git repository.")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Run tracked, committed PRE01 code and configuration.")
    allocation = json.loads(args.authorization.read_text(encoding="utf-8"))
    gpu = activate_allocation(allocation)
    with run_lock(output):
        preserve_incomplete_materializations(output)
        questions, data = prepare_data(config, baseline, args.datasets, output, args.confirmation_exclusions)
        model = verify_model(args.model, config["model"])
        identity = {
            "experiment_id": config["experiment_id"], "commit": git("rev-parse", "HEAD"),
            "profile": profile, "config_sha256": sha256(args.config), "model_files": model,
            "dataset_revisions": data["dataset_revisions"], "question_sha256": data["questions_sha256"],
            "device": gpu["physical_gpu_uuid"], "allocation_reference": allocation["approval_reference"],
        }
        save_checkpoint(output / "run_manifest.json", identity)
        ledger = RequestLedger(output / "request_ledger", profile, lambda: checked_window(allocation))
        if (output / "completion.json").exists():
            finish(output, {})
            return

        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("PRE01 requires one assigned CUDA device with BF16 support.")
        checked_window(allocation)
        allocator_limit = 8 * 2**30
        device_memory = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(allocator_limit / device_memory, device=0)
        torch.cuda.reset_peak_memory_stats()
        if (torch.arange(4, device="cuda:0") * 2).sum().item() != 12:
            raise RuntimeError("CUDA arithmetic check failed.")
        pre_model = torch.cuda.memory_allocated()
        start = perf_counter()
        reference = FrozenReference(config["model"], "cuda:0", verified_local_snapshot=args.model)
        torch.cuda.synchronize()
        load_seconds = perf_counter() - start
        weight_allocation = torch.cuda.memory_allocated() - pre_model
        if reference.model.training or any(p.requires_grad for p in reference.model.parameters()):
            raise RuntimeError("PRE01 reference model is not frozen.")
        for question in questions:
            gold = question["ground_truth"]
            if not verify_answer(question["dataset"], r"\boxed{" + gold + "}", gold).correct:
                raise RuntimeError("Gold self-verification failed on the server.")
        save_checkpoint(output / "environment.json", {
            "platform": platform.system(), "python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "math-verify")},
            "torch_cuda": torch.version.cuda, "gpu": {k: v for k, v in gpu.items() if k != "preload_used_mib"},
        })
        intervals = execute_pipeline(profile, config, questions, output, reference, ledger)
        ledger_performance = ledger.performance()
        performance = ledger_performance | intervals | {
            "device": gpu, "model_load_seconds_this_invocation": load_seconds,
            "parameter_bytes": sum(p.numel() * p.element_size() for p in reference.model.parameters()),
            "pytorch_allocator_limit_bytes": allocator_limit,
            "weight_memory_allocated_delta_bytes": weight_allocation,
            "peak_allocated_bytes_this_invocation": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes_this_invocation": torch.cuda.max_memory_reserved(),
            "end_to_end_seconds_this_invocation": perf_counter() - started,
            "abnormal_or_incomplete_requests": sum(
                phase["requests"] - phase["completed"] for phase in ledger_performance["stages"].values()),
        }
        rollout_rate = performance["stages"]["rollout"]["tokens_per_second"]
        performance["e001_decode_ceiling_projection_seconds"] = 2949120 / rollout_rate if rollout_rate else None
        performance["e001_projection_note"] = "Extrapolation from PRE01 serial decode; excludes prefill changes and overhead."
        finish(output, performance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PRE01)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--confirmation-exclusions", type=Path)
    parser.add_argument("--execute", action="store_true", help="Run the bounded GPU pilot with a current allocation.")
    parser.add_argument("--authorization", type=Path)
    main(parser.parse_args())
