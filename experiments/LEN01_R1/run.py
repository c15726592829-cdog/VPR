"""Run the approved R1 one-request-per-parent pilot on one allocated GPU."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import importlib.metadata
from pathlib import Path
import re
from time import perf_counter
from uuid import uuid4

from jsonschema import Draft202012Validator

from experiments.CAL01.provenance import read_json
from experiments.LEN01.prepare import (PAIR_FIELDS, ROOT, e001_reserved_seeds, load_config as original_config,
                                       preflight)
from experiments.LEN01.run import completion_index
from experiments.LEN01_R1.design import (CAPS, CONFIG, HISTORY, TASK, build_parent, decoding_config,
                                         select_parents, verify_history)
from experiments.PRE01.assets import save_checkpoint
from experiments.PRE01.authorization import activate_allocation, checked_window
from experiments.PRE01.budget import RequestLedger
from experiments.PRE01.run import git, preserve_incomplete_materializations, run_lock
from vpr.io import read_config, sha256, write_json
from vpr.sampling import FrozenReference


def load_r1_config(path):
    config = read_config(path)
    fixed = {"task": TASK, "experiment_id": "VPR-LEN01-R1", "generation_cap": 1024, "slice_cap": 512,
             "paths": 72, "historical_candidates": 3, "max_new_requests": 72, "max_new_tokens": 73728,
             "fallback_seed_namespace": "VPR-RQ01-LEN01-R1-fallback", "conditional_kl_nats": [.01, .05, .1, .2]}
    if config != fixed:
        raise ValueError("Unexpected R1 design or resource bounds.")
    return config


def audit_sampling(reference, baseline, prefixes):
    """Inspect the installed processor and stopping stacks without a model forward."""
    from transformers.generation.logits_process import LogitsProcessorList
    from transformers.generation.stopping_criteria import StoppingCriteriaList

    model = reference.model
    lengths = sorted({len(p["prefix_token_ids"]) for p in prefixes})
    context = model.config.max_position_embeddings
    if max(lengths) + CAPS[1] > context:
        raise ValueError("R1 would exceed the frozen model context.")
    options = {}
    for cap in CAPS:
        by_length = {}
        for tokens in lengths:
            config = reference.generation_config(decoding_config(baseline, cap))
            config.max_length = tokens + cap  # GenerationMixin._prepare_generated_length.
            model._prepare_special_tokens(config, kwargs_has_attention_mask=True, device=reference.device)
            processors = model._get_logits_processor(generation_config=config, input_ids_seq_length=tokens,
                                                      logits_processor=LogitsProcessorList(), device=reference.device)
            stops = model._get_stopping_criteria(config, StoppingCriteriaList(), tokenizer=reference.tokenizer)
            by_length[str(tokens)] = {"processors": [type(p).__name__ for p in processors],
                                     "stops": [type(s).__name__ for s in stops],
                                     "max_length": config.max_length, "forced_eos": config.forced_eos_token_id,
                                     "min_length": config.min_length, "native_eos": config.eos_token_id,
                                     "pad_token": config.pad_token_id}
        options[str(cap)] = by_length
    approved_processors = {"TemperatureLogitsWarper", "TopPLogitsWarper", "TopKLogitsWarper",
                           "RepetitionPenaltyLogitsProcessor"}
    cap_independent_processors = all(
        not short["forced_eos"] and not long["forced_eos"] and short["min_length"] == long["min_length"] == 0
        and short["processors"] == long["processors"] and set(short["processors"]) <= approved_processors
        and set(short["stops"]) == set(long["stops"]) == {"MaxLengthCriteria", "EosTokenCriteria"}
        for short, long in zip(options["512"].values(), options["1024"].values(), strict=True)
    )
    return {"by_cap_and_prompt_tokens": options, "max_context_tokens": context,
            "cap_independent_configured_processors": cap_independent_processors,
            "scope": "Installed processor and stopping stacks only; numerical kernel invariance is unproven."}


def parent_ledger(output, plan, config, check_window):
    new_paths = len(plan) - sum(p["parent_source"] == "historical_T1024" for p in plan)
    cap = config["generation_cap"]
    if new_paths > config["max_new_requests"] or new_paths * cap > config["max_new_tokens"]:
        raise ValueError("R1 plan exceeds the approved request or token cap.")
    return RequestLedger(output / "request_ledger", {
        "minimal_check_max_new_tokens": 0, "max_prefix_tokens": 0, "reference_max_new_tokens": 1,
        "max_rollouts": new_paths, "max_new_tokens": cap,
    }, check_window)


def execute(args, config, identity, prefixes, plan, reused, baseline, output, allocation):
    gpu = activate_allocation(allocation, task=TASK)
    assert_window = lambda: checked_window(allocation, task=TASK)
    with run_lock(output):
        start = perf_counter()
        save_checkpoint(output / "run_manifest.json", identity | {"gpu_uuid": gpu["physical_gpu_uuid"]})
        save_checkpoint(output / "plan.json", {"parents": plan, "caps": list(CAPS)})
        complete = output / "completion.json"
        if complete.exists():
            if completion_index(output) != read_json(complete)["files"]:
                raise ValueError("Completed R1 artifact checksum mismatch.")
            print("R1 already completed; no new generation.")
            return
        preserve_incomplete_materializations(output)
        ledger = parent_ledger(output, plan, config, assert_window)
        assert_window()
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("R1 requires one allocated CUDA GPU with BF16 support.")
        limit = 8 * 2**30
        torch.cuda.set_per_process_memory_fraction(limit / torch.cuda.get_device_properties(0).total_memory, 0)
        torch.cuda.reset_peak_memory_stats()
        load_start = perf_counter()
        ref = FrozenReference(baseline["model"], "cuda:0", verified_local_snapshot=args.model)
        torch.cuda.synchronize()
        load_seconds = perf_counter() - load_start
        if ref.model.training or any(p.requires_grad for p in ref.model.parameters()):
            raise RuntimeError("The reference model must remain frozen.")
        sampling = audit_sampling(ref, baseline, prefixes)
        save_checkpoint(output / "sampling_audit.json", sampling)
        print(f"R1 plan: {len(plan)} parents, {len(reused)} reused, up to {len(plan)-len(reused)} new requests.",
              flush=True)

        validator = Draft202012Validator(read_json(ROOT / "results/E001/dual_verification.schema.json"))
        decode = decoding_config(baseline, CAPS[1])
        index = {tuple(p[field] for field in PAIR_FIELDS): p for p in prefixes}
        wrapped = ledger.wrap("rollout", ref)
        error = None
        try:
            for i, parent in enumerate(plan, start=1):
                path = output / "pairs" / (parent["pair_id"] + ".json")
                prefix = index[tuple(parent[field] for field in PAIR_FIELDS)]
                if path.exists():
                    if read_json(path)["pair"] != parent:
                        raise ValueError("Saved R1 checkpoint identity differs.")
                    continue
                if parent["pair_id"] in reused:
                    response, predecessor = reused[parent["pair_id"]]
                    get_parent = lambda: response
                else:
                    get_parent = lambda: wrapped(prefix["prefix_token_ids"], parent["pair_seed"], decode)
                    predecessor = None
                item = build_parent(parent, prefix, baseline, get_parent, ref, prefixes, output.name, validator.validate)
                write_json(path, item | {"historical_source_path": predecessor})
                if i % 12 == 0 or i == len(plan):
                    print(f"Section pairs: {i}/{len(plan)}; new GPU requests: {ledger.counts['rollout']}.", flush=True)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            write_json(output / "invocations" / (uuid4().hex + ".json"), {
                "allocation_sha256": sha256(args.authorization), "device": gpu,
                "model_load_seconds": load_seconds, "elapsed_seconds": perf_counter() - start,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "torch_cuda": torch.version.cuda,
                "allocator_limit_bytes": limit, "error": error,
            })

        stage = ledger.performance()["stages"]["rollout"]
        if stage["requests"] != stage["completed"] or stage["requests"] != len(plan) - len(reused):
            raise ValueError("Request ledger differs from the planned number of new parents.")
        save_checkpoint(output / "performance.json", {"new_GPU_requests": stage, "reused_parents": len(reused),
                                                      "automatic_retries": 0})
        write_json(complete, {"status": "EXECUTED_PENDING_REVIEW", "E001": "NOT_RUN",
                              "completed_utc": datetime.now(timezone.utc).isoformat(),
                              "files": completion_index(output)})


def main(args):
    config = load_r1_config(args.config)
    if not re.fullmatch(r"len01-r1-[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("A dedicated R1 run ID is required.")
    output = args.output.resolve() / args.run_id
    for path in (ROOT, args.pre01, args.history, args.model, args.datasets):
        if path and (output.is_relative_to(path.resolve()) or path.resolve().is_relative_to(output)):
            raise ValueError("R1 outputs must stay separate from source files and historical runs.")
    if not args.authorization or args.authorization.resolve().is_relative_to(ROOT):
        raise PermissionError("Provide the approved R1 single-GPU allocation record outside Git.")
    allocation = read_json(args.authorization)
    checked_window(allocation, task=TASK)
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use a committed R1 checkout.")
    source_config = original_config()
    readiness, prefixes, old_plan, baseline, verification = preflight(source_config, args.pre01, args.datasets, args.model)
    archived = read_json(HISTORY)
    data = read_json(args.pre01 / "data_manifest.json")
    forbidden = set(e001_reserved_seeds(baseline, {"E001_preselected_order": data["e001_planned_exclusions"]}))
    forbidden.update(int(p.name.split(".")[0]) for p in (args.pre01 / "request_ledger").glob("*.request.json"))
    def check_history():
        return verify_history(args.history, archived, prefixes, old_plan, baseline, readiness["model"],
                              readiness["PRE01"]["dataset_revisions"])

    plan, reused, reuse_summary = select_parents(config, source_config, prefixes, old_plan, check_history, forbidden)
    identity = {"run_id": args.run_id, "experiment_id": config["experiment_id"], "profile": config,
                "commit": git("rev-parse", "HEAD"), "config_sha256": sha256(args.config),
                "historical_index_sha256": sha256(HISTORY), "reuse": reuse_summary,
                "PRE01": readiness["PRE01"], "prefix_count": len(prefixes),
                "PRE01_verifier_replay": verification,
                "packages": {k: importlib.metadata.version(k) for k in
                             ("torch", "transformers", "math-verify", "numpy", "scipy", "pyarrow")}}
    execute(args, config, identity, prefixes, plan, reused, baseline, output, allocation)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    for arg in ("pre01", "history", "model", "datasets", "output", "authorization"):
        parser.add_argument("--" + arg, type=Path, required=arg != "history")
    parser.add_argument("--run-id", required=True)
    main(parser.parse_args())
