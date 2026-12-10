"""Frozen reference construction and the per-job approved GPU envelope."""
from collections import Counter
import hashlib
import os
import resource
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .inputs import check, sha_bytes


GIB = 1024 ** 3


class ResourceStop(RuntimeError):
    pass


class Budget:
    def __init__(self, limit, deadline):
        self.limit = limit
        self.deadline = deadline
        check(torch.cuda.device_count() == 1, "Each job must see exactly one approved GPU")
        self.device = torch.device("cuda:0")
        free, total = torch.cuda.mem_get_info(self.device)
        if "H20" not in torch.cuda.get_device_name(self.device) or free < limit["initial_free_gib"] * GIB:
            raise ResourceStop("START_DEVICE_OR_FREE_MEMORY")
        self.initial_free = free
        self.total = total
        self.least_free = free
        torch.cuda.set_per_process_memory_fraction(limit["allocator_gib"] * GIB / total, self.device)
        self()

    def __call__(self):
        if time.monotonic() >= self.deadline - 4:
            raise ResourceStop("APPROVED_TIME_LIMIT")
        free, _ = torch.cuda.mem_get_info(self.device)
        self.least_free = min(self.least_free, free)
        if free < self.limit["stop_free_gib"] * GIB:
            raise ResourceStop("SHARED_FREE_MEMORY_LIMIT")
        if torch.cuda.max_memory_reserved(self.device) > self.limit["allocator_gib"] * GIB:
            raise ResourceStop("ALLOCATOR_LIMIT")

    def snapshot(self):
        return {"gpu": torch.cuda.get_device_name(self.device),
                "physical_index": int(os.environ["CUDA_VISIBLE_DEVICES"]),
                "driver": os.environ["EXEC01_DRIVER"],
                "initial_free_bytes": self.initial_free, "minimum_checked_free_bytes": self.least_free,
                "total_bytes": self.total, "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
                "host_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def numeric_controls(reference):
    stack = reference["canonical_runtime_candidate"]
    check(str(torch.__version__) == stack["torch"] and torch.version.cuda == stack["cuda"]
          and transformers.__version__ == stack["transformers"], "Frozen numeric stack mismatch")
    check(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == reference["cublas_workspace_config"],
          "Frozen cuBLAS workspace mismatch")
    torch.set_float32_matmul_precision(stack["float32_matmul_precision"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    seed = 20261210
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    check(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
          and torch.get_float32_matmul_precision() == "highest", "TF32 or precision control mismatch")
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "deterministic": torch.are_deterministic_algorithms_enabled(),
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"], "seed": seed}


def tensor_sha(param):
    raw = param.detach().cpu().contiguous().view(torch.uint8).numpy()
    return sha_bytes(memoryview(raw).cast("B"))


def fingerprint(model, parameter):
    digest = hashlib.sha256()
    dtypes = Counter()
    elements = 0
    entries = 0
    target = None
    for name, param in sorted(model.named_parameters()):
        item_hash = tensor_sha(param)
        dtype = str(param.dtype).removeprefix("torch.")
        dtypes[dtype] += param.numel()
        elements += param.numel()
        entries += 1
        digest.update(f"{name}|{dtype}|{tuple(param.shape)}|{item_hash}\n".encode())
        if name == parameter:
            target = item_hash
    check(target is not None, "Frozen target parameter missing")
    return {"sha256": digest.hexdigest(), "target_sha256": target,
            "elements": elements, "parameter_tensors": entries, "elements_by_dtype": dict(dtypes),
            "format": "sorted unique named parameters; name|dtype|shape|sha256(little-endian tensor bytes)"}


def load_reference(snapshot, reference, parameter, budget):
    controls = numeric_controls(reference)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, use_safetensors=True, attn_implementation=reference["attention"],
    ).eval().requires_grad_(False)
    check(list(model.generation_config.eos_token_id) == reference["eos_ids"] and
          tokenizer.pad_token_id == reference["pad_id"] and
          model.generation_config.forced_eos_token_id is None, "Frozen EOS/config mismatch")
    check(model.config._attn_implementation == "eager" and not model.config.use_sliding_window and
          not model.training and tuple(model.get_parameter(parameter).shape) == (1536, 1536),
          "Reference model structure mismatch")
    start = fingerprint(model, parameter)
    check(start["elements_by_dtype"] == {"bfloat16": start["elements"]}, "Wrong BF16 reference values")
    model.float()
    promoted = fingerprint(model, parameter)
    check(promoted["elements_by_dtype"] == {"float32": start["elements"]}, "Incomplete FP32 promotion")
    budget()
    model.to(budget.device)
    active = fingerprint(model, parameter)
    check(active == promoted, "GPU FP32 weights differ from promoted reference")
    return model, {"bf16_source": start, "promoted_fp32": promoted, "device_fp32_before": active,
                   "compute_dtype": "float32", "attention": model.config._attn_implementation,
                   "eos": reference["eos_ids"], "autocast": False, "controls": controls}
