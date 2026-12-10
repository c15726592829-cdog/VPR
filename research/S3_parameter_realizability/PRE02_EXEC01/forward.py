"""Execute exactly one independent Task 3 repeat on the approved H20."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from .inputs import BASELINE, DESIGN, asset_checks, check, read, validate_routes, write
from .kernels import replay_path, shape_path
from .runtime import Budget, ResourceStop, fingerprint, load_reference


DESIGN_SHA = "8ce5a2a9b16eaf9a67f70f4435c50455e3588d03b2988fd312f03c525189c0e8"
PATH_SHA = "a05d5cdd581f0d83440058d5e3f63624ad49e3e37d5f4562d941c667144c09ac"


def load_design():
    check(hashlib.sha256(DESIGN.read_bytes()).hexdigest() == DESIGN_SHA, "PRE02 design changed")
    return read(DESIGN)


def preflight(source, snapshot):
    spec = load_design()
    assets = asset_checks(source, snapshot, spec)
    records, paths_digest = validate_routes(source, spec)
    check(paths_digest == PATH_SHA, "PRE02 selected paths changed")
    assets.update(path_manifest_sha256=paths_digest, planned_paths=len(records),
                  planned_tokens=sum(len(r["suffix"]) for r in records),
                  source_verifier_labels_unchanged=True)
    return spec, assets, records


def perf_io():
    stat = {}
    for row in Path("/proc/self/io").read_text().splitlines():
        key, _, value = row.partition(":")
        if key in ("rchar", "wchar", "read_bytes", "write_bytes"):
            stat[key] = int(value)
    return stat


def experiment(args):
    out = args.output
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    state = {"baseline_commit": BASELINE, "execution_commit": args.execution_commit,
             "round": args.round, "phase": "PREFLIGHT", "completed_routes": [],
             "new_generation_requests": 0, "training_steps": 0, "persistent_parameter_updates": 0,
             "gradient_extractions": 0, "temporary_perturbations": 0}
    budget = None
    try:
        design, assets, records = preflight(args.source, args.snapshot)
        write(out / "validated_inputs.json", assets)
        authorization = read(args.authorization)
        check(authorization["stage"] == "FORWARD" and authorization["gpu_count"] == 1,
              "No single-GPU forward authorization")
        state["phase"] = "LOAD_REFERENCE"
        budget = Budget(authorization, args.deadline)
        parameter = design["score_validation"]["parameter"]
        model, weights = load_reference(args.snapshot, design["reference"], parameter, budget)
        check(all(len(row["prompt"]) + len(row["suffix"]) - 1 <= model.config.max_position_embeddings
                  for row in records), "Frozen route exceeds model context")
        write(out / "reference_weight_manifest.json", weights)
        raw_dir = out.parent / "restricted_shape_logits"
        if args.round == 1:
            raw_dir.mkdir(exist_ok=False)
        with torch.inference_mode():
            for row in records:
                def emit(mode, count, total):
                    print(f"round={args.round} path={row['path_id']} mode={mode} step={count}/{total}", flush=True)

                state.update(phase="REPLAY", active_route=row["path_id"])
                replay, captures = replay_path(model, row, budget.device, budget, emit)
                write(out / (row["path_id"] + ".json"), replay)
                if args.round == 1:
                    state["phase"] = "SHAPES"
                    print(f"round=1 path={row['path_id']} shapes", flush=True)
                    raw = {}

                    def capture(name, values):
                        raw[name] = values

                    shapes = shape_path(model, row, budget.device, captures, design["reference"],
                                        design["kernel_validation"]["shape"], budget, capture)
                    np.savez(raw_dir / (row["path_id"] + ".npz"), **raw)
                    write(out / (row["path_id"] + ".shapes.json"), shapes)
                state["completed_routes"].append(row["path_id"])
                write(out / "progress.json", state)
                del captures
        state["phase"] = "CHECK_FINAL_WEIGHTS"
        weights["device_fp32_after"] = fingerprint(model, parameter)
        write(out / "reference_weight_manifest.json", weights)
        state["weights_unchanged"] = weights["device_fp32_before"] == weights["device_fp32_after"]
        state["status"] = "COMPLETE" if state["weights_unchanged"] else "INTEGRITY_GATE_FAILED"
    except ResourceStop as error:
        state.update(status="RESOURCE_BLOCKED", reason=str(error))
    except torch.cuda.OutOfMemoryError:
        state.update(status="RESOURCE_BLOCKED", reason="ALLOCATOR_OOM")
    except Exception as error:
        state.update(status="BLOCKED", error_type=type(error).__name__)
        raise
    finally:
        state["elapsed_seconds"] = time.monotonic() - started
        state["io"] = perf_io()
        if budget:
            state["resource"] = budget.snapshot()
        write(out / "execution_status.json", state)
        print(f"round={args.round} status={state['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for var in ("source", "snapshot", "output", "authorization"):
        parser.add_argument("--" + var, type=Path, required=True)
    parser.add_argument("--round", type=int, choices=(1, 2), required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--execution-commit", required=True)
    experiment(parser.parse_args())


if __name__ == "__main__":
    main()
