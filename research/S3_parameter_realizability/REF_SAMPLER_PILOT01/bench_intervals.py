"""Reproduce the full-width CPU-only synthetic certificate benchmark."""
import argparse
import json
from pathlib import Path
import struct
import time

from .certified_cdf import VOCAB_LIMIT, enclose_fast_cpu, enclose_fraction
from .pilot import check_same_envelope


def benchmark():
    data = struct.pack(f"<{VOCAB_LIMIT}f", *[-i/4096 for i in range(VOCAB_LIMIT)])
    start = time.perf_counter()
    fast = enclose_fast_cpu(data)
    fast_elapsed = time.perf_counter() - start
    cells = 256
    decided = sum(fast.witness(((2*i+1)*(1 << 24))//(2*cells),24) is not None for i in range(cells))
    start = time.perf_counter()
    fine = enclose_fraction(data, 96)
    fine_elapsed = time.perf_counter() - start
    check_same_envelope(fast, fine)
    if not (1 << 30) <= fast.lower[-1] <= fast.upper[-1] <= (1 << 30) * VOCAB_LIMIT:
        raise AssertionError("Synthetic normalizer exceeded the proof's word range")
    return {
        "scope": "CPU_SYNTHETIC_ONLY", "synthetic_vocabulary": VOCAB_LIMIT,
        "cpu_q30_seconds": fast_elapsed, "cpu_fraction_full_width": VOCAB_LIMIT,
        "cpu_fraction_full_seconds": fine_elapsed, "cpu_full_vocabulary_weight_envelopes_checked": VOCAB_LIMIT,
        "cdf_deterministic_cells": cells, "fast_certified": decided, "fast_unresolved": cells - decided,
        "weights_and_word_width_valid": (1<<30) <= fast.lower[-1] <= fast.upper[-1] <= (1<<30)*VOCAB_LIMIT,
        "full_vocabulary_containment": "PASS", "high_precision_bits": 96,
        "real_gpu_calls": 0, "real_model_calls": 0, "model_generation_calls": 0, "derivative_calls": 0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = benchmark()
    args.output.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print("Synthetic full-vocabulary containment PASS", result["cpu_full_vocabulary_weight_envelopes_checked"],
          "certified cells", result["fast_certified"], "unresolved", result["fast_unresolved"])


if __name__ == "__main__":
    main()
