"""Capture CPU review evidence and generate an SHA-256 manifest."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from validation.RQ01_REV01.numerical_checks import binomial_checks, derivative_checks
from vpr.io import read_config, sha256


ROOT = Path(__file__).resolve().parents[2]
BASELINE = "c8366150de416894770a2b8528c3de0b4ce892a3"


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def sanitize(log):
    for path in (ROOT, Path.home()):
        for form in {str(path), path.as_posix()}:
            replacement = "<VPR_ROOT>" if path == ROOT else "<USER_HOME>"
            log = re.sub(re.escape(form), replacement, log, flags=re.IGNORECASE)
    return log


def run_cpu(args):
    env = os.environ | {"PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"}
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=False,
                          capture_output=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="backslashreplace")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()


def archive_log(path, completed, args, commit):
    header = f"source_commit={commit}\ncommand=python {' '.join(args)}\n"
    path.write_text(sanitize(header + completed.stdout + f"\nexit_code={completed.returncode}\n"),
                    encoding="utf-8", newline="\n")


def pytest_residuals(log):
    number = r"([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)"
    specs = {
        "normalization": (r"normalization residual=" + number, 1e-14),
        "conditional_cost_derivative": (r"cost derivative residual=" + number, 1e-7),
        "direct_primal": (r"direct primal residual=" + number, 1e-8),
        "scalar_dual": (r"scalar dual residual=" + number, 1e-8),
        "small_kl_remainder_over_budget": (r"max small-KL remainder divided by delta=" + number, 2.),
        "full_path_kl_chain_rule": (r"full-path KL chain residual=" + number, 1e-14),
    }
    residuals = {}
    for label, (pattern, tolerance) in specs.items():
        observations = list(map(float, re.findall(pattern, log)))
        if not observations:
            raise ValueError(f"Missing numeric pytest evidence for {label}.")
        residuals[label] = {"observations": observations, "absolute_tolerance": tolerance}
    return residuals


def capture(args):
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Commit tracked research changes before capturing reproducible evidence.")
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    baseline = args.baseline_log.read_text(encoding="utf-8")
    if BASELINE not in baseline or "32 passed" not in baseline or not baseline.rstrip().endswith("exit_code=0"):
        raise ValueError("Missing successful baseline output and baseline commit marker.")
    (directory / "baseline_pytest.log").write_text(sanitize(baseline), encoding="utf-8", newline="\n")

    tests = ["-m", "pytest", "-v", "-rA", "--color=no"]
    original_math = ["validation/CFVO_v4.1_math_check.py"]
    pytest = run_cpu(tests)
    cfvo = run_cpu(original_math)
    archive_log(directory / "pytest.log", pytest, tests, commit)
    archive_log(directory / "math_check.log", cfvo, original_math, commit)
    if pytest.returncode or cfvo.returncode:
        raise SystemExit("A verification process failed. Failure logs were saved.")
    original = {}
    for line in cfvo.stdout.splitlines():
        label, value = line.split()
        tolerance = 1e-6 if label == "amplitude_derivative" or label.startswith("finite_difference") else 1e-8
        original[label] = {"absolute_error": float(value), "absolute_tolerance": tolerance}
    options = read_config(ROOT / "experiments/E001/config.yaml")["analysis"]
    save_json(directory / "numerical_results.json", {
        "tested_commit": commit, "formal_experiment": "NOT_RUN",
        "cfvo_original": {
            "source": "validation/CFVO_v4.1_math_check.py", "synthetic_repetitions": 1000,
            "derivative_sign_upper_tolerance": 1e-9, "residuals": original,
        },
        "regression_residuals_from_pytest_stdout": pytest_residuals(pytest.stdout),
        "rev01_marginal_gain_and_curvature": derivative_checks(),
        "rev01_dual_batch_binomial": binomial_checks(options),
    })

    sample = directory / "synthetic_sample.json"
    smoke = run_cpu(["-m", "experiments.E001.run_smoke_test", "--evidence-sample", str(sample)])
    if smoke.returncode:
        print(sanitize(smoke.stdout), file=sys.stderr)
        raise SystemExit(smoke.returncode)
    structured = json.loads(smoke.stdout)
    save_json(directory / "synthetic_test_summary.json", {"tested_commit": commit} | structured)
    packages = sorted(
        {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions() if dist.metadata["Name"]}.items()
    )
    server = json.loads(args.server_probe.read_text(encoding="utf-8"))
    if server["probe_kind"] != "read_only_metadata_and_HTTP_HEAD":
        raise ValueError("Unexpected server evidence source.")
    save_json(directory / "environment.json", {
        "tested_commit": commit, "baseline_commit": BASELINE,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "local": {"system": platform.system(), "os_release": platform.release(), "architecture": platform.machine(),
                  "python": platform.python_version(), "packages": dict(packages), "test_device": "CPU"},
        "server": server, "formal_experiment": "NOT_RUN", "human_calibration": "PENDING",
    })
    print(re.findall(r"^=+ (.+passed.+) =+$", pytest.stdout, re.MULTILINE)[-1])
    print(f"wrote reproducible evidence from {commit}")


def manifest(directory):
    directory = directory.resolve()
    env = json.loads((directory / "environment.json").read_text(encoding="utf-8"))
    tested_commit = env["tested_commit"]
    files = {}
    for file in sorted(directory.iterdir()):
        if file.is_file() and file.name != "artifact_manifest.json":
            files[file.name] = {"sha256": sha256(file), "bytes": file.stat().st_size}
    save_json(directory / "artifact_manifest.json", {
        "tested_commit": tested_commit,
        "tested_git_tree": git("rev-parse", f"{tested_commit}^{{tree}}"),
        "baseline_commit": env["baseline_commit"],
        "formal_experiment": "NOT_RUN", "human_calibration": "PENDING",
        "scope": "Directory files with SHA-256 over UTF-8/LF bytes; the manifest cannot list its own hash.",
        "sources": {
            "pytest.log": "pytest -v -rA --color=no on tested_commit; stdout and stderr",
            "baseline_pytest.log": "same invocation before editing, on baseline_commit",
            "math_check.log": "original CFVO script on tested_commit; stdout and stderr",
            "numerical_results.json": "original CFVO stdout, regression test stdout, independent synthetic numerical checks",
            "synthetic_test_summary.json": "E001 CPU synthetic pipeline and missingness stress diagnostic",
            "synthetic_sample.json": "small synthetic-only records selected by the same smoke entry point",
            "environment.json": "allowlisted local version metadata and read-only model196 probe",
        },
        "artifacts": files,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("capture")
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--baseline-log", type=Path, required=True)
    execute.add_argument("--server-probe", type=Path, required=True)
    index = commands.add_parser("manifest")
    index.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args)
    else:
        manifest(args.directory)
