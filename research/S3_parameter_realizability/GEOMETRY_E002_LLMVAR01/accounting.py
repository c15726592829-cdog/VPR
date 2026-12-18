"""Descriptive resource and label accounting. Requires only sanitized metadata."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from common import check, obj, save


def summarize(path):
    root = path / "export"
    private = obj(root / "restricted_audit.json")
    hashed = {x["logical_id"]: x["sha256"] for x in private["private_index"]}
    check(hashed["questions"] == obj(root / "preflight.json")["private_sha256"], "question file")
    report = {"phases": {}, "private_files": len(hashed),
              "private_bytes": sum(x["bytes"] for x in private["private_index"])}
    for phase in ("fit", "test"):
        devices = obj(root / f"{phase}_devices.json")
        monitor = obj(root / f"{phase}_resources.json")
        labels = obj(root / f"{phase}_labels.json")
        rows = obj(root / (phase + ".json"))
        batch = [obj(p) for p in sorted(root.glob(phase + "-*.json"))]
        for meta in batch:
            check(hashed[meta["key"]] == meta["sha256"], "private ledger hash")
        stage = dict(utc_start=devices["utc"], utc_end=monitor["utc"], gpu_seconds=2*monitor["wall_s"],
                     wall_s=monitor["wall_s"], label_s=labels["seconds"], n=len(rows),
                     input=sum(r["input"] for r in rows), out=sum(r["out"] for r in rows),
                     length=sum(r["stop"] == "length" for r in rows),
                     v0_v1=Counter(f"{r['v0']}{r['v1']}" for r in rows), devices=[])
        for i, identity in enumerate(devices["chosen"]):
            work = [meta for meta in batch if meta["rep"] == i]
            worker = obj(root / f"{phase}_worker{i}.json")
            check(worker["gpu"] == identity["fingerprint"], "device")
            obs = [sample[i+1] for sample in monitor["observations"]]
            sec = sum(m["seconds"] for m in work)
            tokens = sum(m["out"] for m in work)
            stage["devices"].append(dict(index=identity["index"], n=sum(m["n"] for m in work),
                useful_output=tokens, forward_slots=sum(m["n"]*m["steps"] for m in work),
                input_slots=sum(m["n"]*m["padded_input_width"] for m in work),
                batch_seconds=sec, useful_output_tokens_per_batch_second=tokens / sec,
                batch_p50_p95_s=np.percentile([m["seconds"] for m in work], [50,95]).tolist(),
                peak_reserved_gib=worker["reserved"]/2**30, peak_allocated_gib=worker["allocated"]/2**30,
                min_free_mib=min(x[0] for x in obs), mean_device_util_percent=float(np.mean([x[1] for x in obs]))))
        report["phases"][phase] = stage
    report["billed_upper_H20_h"] = sum(p["gpu_seconds"] for p in report["phases"].values()) / 3600
    # Post-hoc descriptive decomposition, never refits or selects a strategy.
    router = obj(root / "policies.json")
    test = obj(root / "test.json")
    diagnostics = {}
    for name in router["math"]["weights"]:
        weight = np.array([router[r["ds"]]["weights"][name][r["a"]] for r in test])/768
        check(abs(weight.sum()-1)<1e-12, "policy normalization")
        d = {}
        for col in ("v0_status", "v1_status", "stop"):
            d[col] = {k: float(sum(w for row, w in zip(test, weight) if row[col] == k))
                      for k in sorted(set(r[col] for r in test))}
        d["v0_v1"] = {f"{a}{b}": float(sum(w for r, w in zip(test, weight) if (r["v0"],r["v1"]) == (a,b)))
                      for a in range(2) for b in range(2)}
        diagnostics[name] = d
    save(path / "compute.json", report)
    save(path / "label_diagnostics_posthoc.json", diagnostics)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
