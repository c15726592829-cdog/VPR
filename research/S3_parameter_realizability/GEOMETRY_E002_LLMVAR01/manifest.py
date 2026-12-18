"""Build from a staged index or verify a committed tree. Ignore working-tree EOL conversions."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_LLMVAR01"
VAL = "validation/RQ03_S3_GEOMETRY_E002_LLMVAR01"
F = VAL + "/artifact_manifest.json"
REFS = dict(protocol="fcb1f8716accfb4dd91e25aa8e925568841f9c81",
            execution="793392d84f556d21c879598cdce24628b9717f41",
            commitment_and_analysis="a4ca4939f5a4650f9d5aaf87f680b178579a071b",
            numerical_archive="b035754505b1636889d222de66e62bdb98cee6b2")
ROUTES = [SRC, VAL, "tests/test_e002_llmvar.py", "PROJECT_STATUS.md", "CHANGELOG.md",
          "research/S3_parameter_realizability/README.md", ".gitattributes",
          "experiments/E001/formal.yaml", "experiments/E001/prepare_data.py",
          "experiments/CAL01/verifier.py", "src/vpr/verification.py",
          "validation/RQ01_PRE01/asset_preparation.json", "validation/RQ01_E001/rollout_audit.csv"]


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT)


def index(tree):
    lines = git("ls-tree", "-r", tree, "--", *ROUTES).decode().splitlines()
    files = {}
    for line in lines:
        head, path = line.split("\t", 1)
        if path == F:
            continue
        oid = head.split()[-1]
        data = git("cat-file", "blob", oid)
        files[path] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), git_blob=oid)
    for rev in REFS.values():
        git("cat-file", "-e", rev+"^{commit}")
    return dict(run_id="llmvar01-001", commits=REFS, files=files,
                scope="Committed Git blobs, excluding this manifest. Includes frozen upstream inputs.")


if __name__ == "__main__":
    if sys.argv[1] == "--stage":
        output = index(git("write-tree").decode().strip())
        with (ROOT/F).open("x", encoding="utf8", newline="\n") as f:
            json.dump(output, f, sort_keys=True, indent=2)
            f.write("\n")
    else:
        rev = sys.argv[1]
        output = json.loads(git("show", rev+":"+F))
        if index(rev) != output:
            raise SystemExit("manifest mismatch")
    print("verified entries", len(output["files"]))
