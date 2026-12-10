"""DIAG01 fixed-path, no-gradient H20 replay."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, DynamicCache

from research.S3_parameter_realizability.PRE01.inputs import prepare
from research.S3_parameter_realizability.PRE01.run import (
    cached_logp, forward_kwargs, full_logp, ids, write,
)
from .probes import probe_path
from .statistics import repeat_summary


GIB = 1024 ** 3
DESIGN = Path(__file__).with_name("design.json")


class BudgetStop(RuntimeError):
    pass


class ResourceGuard:
    def __init__(self, started, device, resource):
        self.started = started
        self.device = device
        self.resource = resource

    def __call__(self):
        if time.monotonic() - self.started >= self.resource["total_gpu_seconds"] - 5:
            raise BudgetStop("TIME_LIMIT")
        available, _ = torch.cuda.mem_get_info(self.device)
        if available < self.resource["stop_below_free_gib"] * GIB:
            raise BudgetStop("SHARED_FREE_MEMORY_LIMIT")
        if torch.cuda.max_memory_reserved(self.device) > self.resource["pytorch_allocator_gib"] * GIB:
            raise BudgetStop("ALLOCATOR_LIMIT")


class GuardedForward:
    def __init__(self, model, guard):
        self.model = model
        self.config = model.config
        self.guard = guard
        self.calls = 0

    def __call__(self, inputs, **kwargs):
        if self.calls % 16 == 0:
            self.guard()
        self.calls += 1
        return self.model(inputs, **kwargs)


def load_model(snapshot, spec, device, guard):
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation=spec["attention"],
    ).eval().requires_grad_(False)
    if spec["dtype"] == "float32":
        model.float()
    guard()
    model.to(device)
    if (model.dtype != getattr(torch, spec["dtype"]) or
            model.config._attn_implementation != spec["attention"] or model.config.use_sliding_window):
        raise ValueError("Unexpected registered diagnostic model configuration")
    return model


def snapshot(logp):
    return logp.double().tolist(), float(logp.sum(dtype=torch.float32))


def repetition(model, sentinels, guard, output):
    complete = []
    for attempt in range(2):
        items = []
        for n, item in enumerate(sentinels, 1):
            guard()
            x = ids(item, guard.device)
            T = len(item["suffix_ids"])
            wrapped = GuardedForward(model, guard)
            tf = snapshot(full_logp(wrapped, x, T))
            kv = snapshot(cached_logp(wrapped, x, T))
            items.append((tf, kv))
            # Preserve anonymized deltas for every completed path on interruption.
            write(output, "replay_progress.json", {"completed_repeats": complete, "current": {
                "repeat": attempt + 1, **repeat_summary(items, "TF_KV", include_vectors=True),
            }})
            print(f"repeat={attempt+1} sentinel={n}/8 T={T}", flush=True)
        summary = {"repeat": attempt + 1, **repeat_summary(items, "TF_KV", include_vectors=True)}
        complete.append(summary)
        if attempt == 0:
            first = items
    summaries = {
        "tf_vs_kv": complete,
        "tf_vs_tf": repeat_summary([(a[0], b[0]) for a, b in zip(first, items)], "TF_TF"),
        "kv_vs_kv": repeat_summary([(a[1], b[1]) for a, b in zip(first, items)], "KV_KV"),
    }
    write(output, "replay.json", summaries)
    (output / "replay_progress.json").unlink()
    return summaries


def profile_kernels(model, first, guard):
    x = ids(first, guard.device)
    P = len(first["prompt_ids"])
    prompt = x[:, :P]
    T = len(first["suffix_ids"])
    cache = DynamicCache(config=model.config)
    events = {}
    for phase in ("TF", "KV_PREFILL", "KV_DECODE"):
        guard()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profiler:
            if phase == "TF":
                inp = x[:, :-1]
                model(inp, **forward_kwargs(inp), use_cache=False, logits_to_keep=T)
            elif phase == "KV_PREFILL":
                model(prompt, **forward_kwargs(prompt), past_key_values=cache,
                      use_cache=True, logits_to_keep=1)
            else:
                coords = torch.tensor([P], device=x.device)
                model(x[:, P:P+1], attention_mask=torch.ones_like(x[:, :P+1]),
                      position_ids=coords[None, :], cache_position=coords,
                      past_key_values=cache, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize(guard.device)
        all_events = profiler.events()
        aten = Counter(event.name for event in all_events
                       if event.name.startswith("aten::") and
                       any(x in event.name for x in ("attention", "_softmax", "bmm")))
        kernels = Counter(event.name for event in all_events if event.device_type.name == "CUDA")
        events[phase] = {"status": "COMPLETE" if kernels else "BLOCKED_KERNEL_TRACE_EMPTY",
                         "attention_aten": dict(aten), "cuda_kernels": dict(kernels)}
    return events


def base_row(spec):
    return dict(spec, status="NOT_RUN", replay="NOT_RUN", layerwise="NOT_RUN", kernels="NOT_RUN")


def set_record(output, record, device, started, free):
    torch.cuda.synchronize(device)
    record.update(
        elapsed_seconds=time.monotonic() - started, free_start_bytes=free,
        free_end_bytes=torch.cuda.mem_get_info(device)[0],
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
    )
    write(output, "config.json", record)


def run_condition(opts, spec, sentinels, guard, design):
    device = guard.device
    out = opts.output / spec["id"]
    out.mkdir()
    record = base_row(spec)
    started = time.monotonic()
    free, _ = torch.cuda.mem_get_info(device)
    torch.cuda.reset_peak_memory_stats(device)
    model = None
    try:
        model = load_model(opts.snapshot, spec, device, guard)
        with torch.inference_mode():
            repetition(model, sentinels, guard, out)
            record["replay"] = "COMPLETE"
            write(out, "config.json", record)
            probes = []
            for ordinal in design["layerwise_ordinals"]:
                item = sentinels[ordinal - 1]
                T = len(item["suffix_ids"])
                probes.append({
                    "ordinal": ordinal,
                    "target_positions": probe_path(model, ids(item, device), T,
                                                   [0, (T - 1) // 2, T - 1], guard),
                })
                write(out, "layerwise.json", probes)
            record["layerwise"] = "COMPLETE"
            try:
                events = profile_kernels(model, sentinels[0], guard)
                write(out, "kernels.json", events)
                record["kernels"] = (
                    "COMPLETE" if all(x["status"] == "COMPLETE" for x in events.values()) else "BLOCKED"
                )
            except BudgetStop:
                raise
            except (RuntimeError, AttributeError) as error:
                record["kernels"] = "BLOCKED"
                record["kernel_error_type"] = type(error).__name__
        record["status"] = "COMPLETE" if record["kernels"] == "COMPLETE" else "PARTIAL"
    except (torch.cuda.OutOfMemoryError, BudgetStop) as error:
        record.update(status="BLOCKED", error_type=type(error).__name__)
        if isinstance(error, BudgetStop):
            record["budget_stop_reason"] = str(error)
    except (RuntimeError, ValueError, TypeError, AttributeError, AssertionError, NotImplementedError) as error:
        record.update(status="BLOCKED", error_type=type(error).__name__)
        import traceback
        record["error_code_sites"] = [
            {"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
            for frame in traceback.extract_tb(error.__traceback__)[-6:]
        ]
    finally:
        set_record(out, record, device, started, free)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "snapshot", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--execution-commit", required=True)
    parser.add_argument("--protocol-commit", required=True)
    opts = parser.parse_args()
    started = time.monotonic()
    design = json.loads(DESIGN.read_bytes())
    resource = design["resource"]
    opts.output.mkdir(exist_ok=False)
    state = {
        "execution_commit": opts.execution_commit, "protocol_commit": opts.protocol_commit,
        "design_sha256": hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
        "generated_requests": 0, "training_steps": 0, "parameter_perturbations": 0,
        "gradient_extractions": 0, "score": "NOT_RUN", "fisher": "NOT_RUN", "conditions": [],
    }
    try:
        _, _, sentinels, _, metadata = prepare(opts.source, opts.snapshot)
        write(opts.output, "inputs.json", metadata)
        if torch.cuda.device_count() != 1:
            raise BudgetStop("REQUIRES_ONE_VISIBLE_DEVICE")
        device = torch.device("cuda:0")
        free, total = torch.cuda.mem_get_info(device)
        name = torch.cuda.get_device_name(device)
        if "H20" not in name or free < resource["min_start_free_gib"] * GIB:
            raise BudgetStop("START_FREE_MEMORY_OR_GPU_TYPE")
        torch.cuda.set_per_process_memory_fraction(resource["pytorch_allocator_gib"] * GIB / total, device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(False)
        guard = ResourceGuard(started, device, resource)
        write(opts.output, "runtime.json", {
            "gpu": name, "physical_gpu_index": os.environ["CUDA_VISIBLE_DEVICES"],
            "initial_free_bytes": free, "total_bytes": total,
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "sdp_enabled": {n: getattr(torch.backends.cuda, f"{n}_sdp_enabled")()
                            for n in ("flash", "mem_efficient", "math", "cudnn")},
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        })
        for spec in design["configurations"]:
            guard()
            print(f"Starting {spec['id']}", flush=True)
            condition = run_condition(opts, spec, sentinels, guard, design)
            state["conditions"].append(condition)
            print(f"{spec['id']} status={condition['status']}", flush=True)
            write(opts.output, "execution.json", state)
            if "budget_stop_reason" in condition:
                raise BudgetStop(condition["budget_stop_reason"])
        state["status"] = "COMPLETE" if all(x["status"] == "COMPLETE" for x in state["conditions"]) else "PARTIAL"
    except BudgetStop as error:
        state.update(status="RESOURCE_BLOCKED", stop_reason=str(error))
    finally:
        attempted = {c["id"] for c in state["conditions"]}
        state["conditions"].extend(base_row(spec) for spec in design["configurations"]
                                   if spec["id"] not in attempted)
        state["elapsed_seconds"] = time.monotonic() - started
        write(opts.output, "execution.json", state)


if __name__ == "__main__":
    main()
