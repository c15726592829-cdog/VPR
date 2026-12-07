"""Prepare LEN01 on CPU, or run the bounded serial pilot on an allocated H20."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import platform
import re
from time import perf_counter
from uuid import uuid4

from jsonschema import Draft202012Validator

from experiments.CAL01.provenance import read_json
from experiments.E001.verify_dual import verify_with_context
from experiments.LEN01.prepare import CONFIG, PAIR_FIELDS, ROOT, load_config, preflight
from experiments.PRE01.assets import save_checkpoint
from experiments.PRE01.authorization import activate_allocation, checked_window
from experiments.PRE01.budget import RequestLedger
from experiments.PRE01.run import git, preserve_incomplete_materializations, run_lock
from vpr.io import sha256, write_json, write_rows
from vpr.sampling import FrozenReference


def check_pair(short, long):
    left, right = short["generated_token_ids"], long["generated_token_ids"]
    if not left or not right:
        raise ValueError("Cannot compare empty generated trajectories.")
    common = 0
    for a, b in zip(left, right):
        if a != b:
            break
        common += 1
    prefix = common == len(left)
    early = short["finish_reason"] == "eos" and len(left) < 512
    full_early = prefix and left == right and long["finish_reason"] == "eos" if early else None
    matches = prefix and (not early or full_early)
    return {
        "token_prefix_match": prefix, "matched_token_count": common, "short_tokens": len(left),
        "early_eos": early, "early_eos_full_match": full_early, "coupled": matches,
        "first_difference_1_based": (common + 1 if not prefix else
                                    len(left) + 1 if early and len(left) != len(right) else None),
        "mismatch_reason": (None if matches else "divergent_token" if common < min(len(left), len(right)) else
                            "long_ended_earlier" if len(right) < len(left) else "early_eos_termination_mismatch"),
    }


def rollouts_for_pair(pair, prefix, config, baseline, generate, run_id):
    model = baseline["model"]
    for cap in config["caps"]:
        decoding = {k: v for k, v in baseline["generation"].items() if k != "rollouts_per_batch"} | {
            "max_new_tokens": cap, "repetition_penalty": 1.0,
            "eos_token_ids": model["eos_token_ids"], "pad_token_id": model["pad_token_id"],
        }
        response = generate[cap](prefix["prefix_token_ids"], pair["pair_seed"], decoding)
        ids = response["generated_token_ids"]
        eos = bool(ids and ids[-1] in model["eos_token_ids"])
        if (not 0 < len(ids) <= cap or (not eos and len(ids) != cap)
                or response["finish_reason"] != ("eos" if eos else "length")):
            raise ValueError("Generation violates approved native EOS or cap semantics.")
        yield response | pair | {"cap": cap, "dataset_revision": prefix["dataset_revision"],
                                  "ground_truth": prefix["ground_truth"], "experiment_id": config["experiment_id"],
                                  "run_id": run_id, "model_revision": model["revision"],
                                  "prefix_token_ids": prefix["prefix_token_ids"], "generated_tokens": len(ids),
                                  "prefix_tokens": len(prefix["prefix_token_ids"]), "decoding_config": decoding}


def make_ledgers(config, output, before_request):
    root = output / "request_ledger"
    if list(root.glob("**/*.partial")):
        raise RuntimeError("A ledger write was interrupted. Review its reservation before any continuation.")
    return {cap: RequestLedger(root / str(cap), {
        "minimal_check_max_new_tokens": 0, "max_prefix_tokens": 0, "reference_max_new_tokens": 1,
        "max_rollouts": config["max_requests"] // len(config["caps"]), "max_new_tokens": cap,
    }, before_request) for cap in config["caps"]}


def execute_pairs(config, baseline, output, prefixes, pairs, reference, ledgers):
    index = {tuple(p[key] for key in PAIR_FIELDS): p for p in prefixes}
    generate = {cap: ledger.wrap("rollout", reference) for cap, ledger in ledgers.items()}
    schema = read_json(ROOT / "results/E001/dual_verification.schema.json")
    validator = Draft202012Validator(schema)
    completed = []
    for pair in pairs:
        path = output / "pairs" / f"{pair['pair_id']}.json"
        if path.exists():
            result = read_json(path)
            if result["pair"] != pair:
                raise ValueError("Existing LEN01 pair checkpoint identity differs.")
            for row in result["rollouts"]:
                validator.validate(row)
            if check_pair(*result["rollouts"]) != result["pairing"]:
                raise ValueError("Existing LEN01 pair checkpoint pairing differs.")
        else:
            prefix = index[tuple(pair[key] for key in PAIR_FIELDS)]
            generated = rollouts_for_pair(pair, prefix, config, baseline, generate, output.name)
            verified = list(verify_with_context(generated, prefixes, reference.tokenizer))
            for row in verified:
                validator.validate(row)
            result = {"pair": pair, "pairing": check_pair(*verified), "rollouts": verified}
            write_json(path, result)
        if not result["pairing"]["coupled"]:
            raise RuntimeError(f"Pair {pair['pair_id']} failed token or early-EOS coupling. "
                               "Preserve both reservations and stop for sampling review.")
        completed.append(result)
    return completed


def completion_index(output):
    return {file.relative_to(output).as_posix(): {"bytes": file.stat().st_size, "sha256": sha256(file)}
            for file in sorted(output.rglob("*"))
            if file.is_file() and file.name not in {"active.lock", "completion.json"}}


def execute(args, config, identity, prefixes, pairs, baseline, output, allocation):
    gpu = activate_allocation(allocation, task=config["task"])
    before_request = lambda: checked_window(allocation, task=config["task"])
    with run_lock(output):
        started = perf_counter()
        save_checkpoint(output / "run_manifest.json", identity | {"gpu_uuid": gpu["physical_gpu_uuid"]})
        save_checkpoint(output / "plan.json", {"pairs": pairs, "caps": config["caps"]})
        if (output / "completion.json").exists():
            if completion_index(output) != read_json(output / "completion.json")["files"]:
                raise ValueError("Completed LEN01 artifacts differ from the archived checksums.")
            print("LEN01 outputs already complete and match their checksums.")
            return
        ledgers = make_ledgers(config, output, before_request)
        preserve_incomplete_materializations(output)
        before_request()
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("LEN01 requires the single allocated BF16-capable device.")
        limit = 8 * 2**30
        torch.cuda.set_per_process_memory_fraction(limit / torch.cuda.get_device_properties(0).total_memory, 0)
        ledger_event = output / "invocations" / f"{uuid4().hex}.json"
        start = perf_counter()
        base_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        reference = FrozenReference(baseline["model"], "cuda:0", verified_local_snapshot=args.model)
        torch.cuda.synchronize()
        load_seconds = perf_counter() - start
        if reference.model.training or any(p.requires_grad for p in reference.model.parameters()):
            raise RuntimeError("The reference model is not frozen.")
        loaded_bytes = torch.cuda.memory_allocated() - base_allocated
        anomaly = None
        try:
            complete = execute_pairs(config, baseline, output, prefixes, pairs, reference, ledgers)
        except (RuntimeError, ValueError, OSError, KeyboardInterrupt) as error:
            anomaly = type(error).__name__
            raise
        finally:
            write_json(ledger_event, {
                "allocation_reference": allocation["approval_reference"], "device": gpu,
                "allocation_sha256": sha256(args.authorization),
                "settings": {"allocated_memory_limit_bytes": limit, "package_torch": torch.__version__,
                             "torch_cuda": torch.version.cuda},
                "model_load_seconds": load_seconds, "weights_allocated_bytes": loaded_bytes,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "elapsed_seconds": perf_counter() - started, "anomaly": anomaly,
            })
        if not (output / "rollouts.jsonl").exists():
            write_rows(output / "rollouts.jsonl", (row for pair in complete for row in pair["rollouts"]))
        if not (output / "pairing.jsonl").exists():
            write_rows(output / "pairing.jsonl", (pair["pair"] | pair["pairing"] for pair in complete))
        performance = {str(cap): ledger.performance()["stages"]["rollout"] for cap, ledger in ledgers.items()}
        if any(stage["requests"] != len(pairs) or stage["completed"] != len(pairs) for stage in performance.values()):
            raise ValueError("The per-cap ledgers must cover exactly the completed planned pairs.")
        save_checkpoint(output / "performance.json", {"by_cap": performance, "automatic_retries": 0,
                                                      "reference_requests": 0})
        write_json(output / "completion.json", {"status": "EXECUTED_PENDING_REVIEW", "E001": "NOT_RUN",
                                                "completed_utc": datetime.now(timezone.utc).isoformat(),
                                                "files": completion_index(output)})
        print(f"LEN01 completed {len(complete)} paired paths. E001 remains NOT_RUN.")


def main(args):
    config = load_config(args.config)
    root = args.output.resolve()
    raw = args.pre01_raw.resolve()
    if (root.is_relative_to(ROOT) or root.is_relative_to(raw) or raw.is_relative_to(root)
            or not re.fullmatch(r"len01-[A-Za-z0-9_-]+", args.run_id)):
        raise ValueError("Use an isolated LEN01 run directory and run ID.")
    allocation = None
    if args.execute:
        if not args.authorization or args.authorization.resolve().is_relative_to(ROOT):
            raise PermissionError("A current LEN01 GPU allocation record outside Git is required.")
        allocation = read_json(args.authorization)
        checked_window(allocation, task=config["task"])
        if git("status", "--porcelain", "--untracked-files=no"):
            raise ValueError("Run committed LEN01 code and configuration.")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    readiness, prefixes, pairs, baseline, integration = preflight(config, raw, args.datasets, args.model)
    output = root / args.run_id
    identity = {"experiment_id": config["experiment_id"], "run_id": args.run_id,
                "commit": git("rev-parse", "HEAD"), "config_sha256": sha256(args.config),
                "profile": config, "readiness": readiness, "verification": integration,
                "baseline_sha256": sha256(ROOT / "experiments/E001/config.yaml"),
                "python": platform.python_version(), "platform": platform.system(),
                "packages": {name: importlib.metadata.version(name) for name in
                             ("numpy", "scipy", "pytest", "torch", "transformers", "math-verify", "pyarrow")}}
    if args.execute:
        execute(args, config, identity, prefixes, pairs, baseline, output, allocation)
    else:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
        write_json(output / "cpu_preflight.json", identity | {"LEN01": "NOT_RUN", "E001": "NOT_RUN",
                                                            "allocation": "PENDING", "gpu_calls": 0})
        write_json(output / "plan.json", {"pairs": pairs, "caps": config["caps"]})
        print("LEN01 CPU preflight PASS. PRE01 replay PASS. LEN01 GPU and E001 NOT_RUN.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    for option in ("pre01-raw", "datasets", "model", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--authorization", type=Path)
    main(parser.parse_args())
