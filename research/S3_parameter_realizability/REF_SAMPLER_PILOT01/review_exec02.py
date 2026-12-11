"""Recompute the EXEC02 R1 archival claims without loading model weights."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[3]
BASE = "babddd8a3ba38814a392bdcf6c1f34e72d8c3df2"
EVIDENCE = "validation/RQ03_S3_PRE02_EXEC02"
ORIGINAL = "research/S3_parameter_realizability/PRE02/design.json"


def blob(path):
    return subprocess.check_output(("git", "cat-file", "blob", f"{BASE}:{path}"), cwd=ROOT)


def load(path):
    return json.loads(blob(path))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def longest_window(entries, vjp, cap):
    length = longest = 0
    previous = None
    for row in entries:
        if not row["valid"] or abs(row["center_slope"] - vjp) > cap:
            previous = None
            length = 0
            continue
        length = length + 1 if previous is not None and abs(row["center_slope"] - previous) <= cap else 1
        longest = max(longest, length)
        previous = row["center_slope"]
    return longest


def review():
    config = load(ORIGINAL)["score_validation"]
    archive = load(f"{EVIDENCE}/artifact_manifest.json")
    scores = load(f"{EVIDENCE}/numerical_results.json")["score"]["items"]
    weights = load(f"{EVIDENCE}/gpu/reference_weight_manifest.json")
    restored = weights["promoted_fp32"]["target_sha256"]
    require(weights["device_fp32_before"] == weights["device_fp32_after"] == weights["promoted_fp32"],
            "Archived executed parameter fingerprints differ")
    stored_checksums = {row["path"]: row for row in archive["files"]}
    seen, perturbations = set(), {}
    counts = Counter()
    summary = {}
    for path in config["path_ids"]:
        ad = load(f"{EVIDENCE}/gpu/{path}.ad.json")
        for direction in config["directions_one_based"]:
            name = f"{path}:D{direction}"
            row = scores[name]
            vjp = row["vjp"]
            bound = config["fd_atol"] + config["fd_rtol"] * abs(vjp)
            require(bound == row["fd_tol"], name)
            require(len(row["fd"]) == len(config["fd_step_sizes"]), name)
            for k, (h, summary_row) in enumerate(zip(config["fd_step_sizes"], row["fd"], strict=True), 3):
                file = f"{EVIDENCE}/gpu/{path}.D{direction}.h{k}.fd.json"
                original = blob(file)
                digest = hashlib.sha256(original).hexdigest()
                require(digest == stored_checksums[file]["sha256"] and
                        len(original) == stored_checksums[file]["bytes"], file)
                seen.add(file)
                fd = json.loads(original)
                require(fd["h"] == h == summary_row["h"] and
                        fd["calls"] == 2 * len(ad["positions"]), file)
                slope = float((Fraction(fd["plus_logp"]) - Fraction(fd["minus_logp"])) /
                              (2 * Fraction(h)))
                require(slope == fd["center_slope"] == summary_row["center_slope"], file)
                require(fd["restored_parameter_sha256"] == restored, file)
                pair = fd["plus_sha256"], fd["minus_sha256"]
                require(perturbations.setdefault((direction, h), pair) == pair, file)
                valid = (min(fd["positive_changed"], fd["negative_changed"]) > 0 and
                         fd["center_relative_error"] <= config["fd_center_relative_direction_error_max"])
                require(summary_row["valid"] == valid, file)
                counts["forward_calls"] += fd["calls"]
                counts["distinguishable"] += valid
                counts["within_single_step_tolerance"] += abs(slope - vjp) <= bound
                counts["restored_hashes_matching"] += 1
            length = longest_window(row["fd"], vjp, bound)
            require(length == max(map(len, row["valid_windows"]), default=0), name)
            summary[name] = length
    require(seen == {name for name in stored_checksums if name.endswith(".fd.json")},
            "Unaccounted FD work package")
    require(len(seen) == 144 and counts["forward_calls"] == 44928 and len(perturbations) == 36 and
            counts["distinguishable"] == counts["restored_hashes_matching"] == 144 and
            counts["within_single_step_tolerance"] == 88 and len(summary) == 16 and min(summary.values()) >= 3,
            "Unexpected fixed-baseline coverage")
    return {"reviewed_commit": BASE, "fd_packages": len(seen), **counts,
            "outside_single_step_tolerance": len(seen) - counts["within_single_step_tolerance"],
            "contiguous_windows_pass": len(summary), "longest_windows": summary,
            "unique_direction_step_pairs": len(perturbations), "max_center_delta_vs_record": 0.0,
            "max_center_delta_vs_summary": 0.0, "inconsistencies": 0,
            "scope": "archival numerical recomputation and recorded fingerprints only",
            "restricted_weight_or_assets_recomputed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review()
    args.output.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print("R1 archival closure verified: 144 FD bundles; 44,928 forward records; 16 windows; 0 discrepancies")


if __name__ == "__main__":
    main()
