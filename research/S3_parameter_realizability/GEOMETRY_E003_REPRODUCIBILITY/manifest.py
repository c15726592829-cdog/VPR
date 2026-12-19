"""Build from a staged index or verify a committed tree. Ignore working-tree EOL conversions."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
SRC = "research/S3_parameter_realizability/GEOMETRY_E003_REPRODUCIBILITY"
VAL = "validation/RQ03_S3_GEOMETRY_E003_REPRODUCIBILITY"
F = VAL + "/artifact_manifest.json"
REFS = dict(discovery="936ceb785fe4f50500037e64d0b748d989629181",
            manuscript="c532c415a03cf5eeebb82246b91220be52febd64",
            protocol="7e83ab12c952b36d5ee77d8e51124b0c48fe407c",
            execution="d149a5fc48f75475001652561767cc0916a77be2",
            analysis="8185e9aa58aaebf81c885c16891966a89e229ae7",
            ab_seal="0e752751ce500fb5b2b865d33227c81fc940083e",
            ab_logs="ded08c2ad5a826ae976b0484b029c3bbfea7b65f")
ROUTES = [SRC, VAL, "papers/VPR_trajectory_transfer", "papers/VPR_E003_replication",
          "papers/README.md", "research/README.md", "roadmap/README.md",
          "research/S3_parameter_realizability/PUBLICATION_REVIEW.md",
          "research/S3_parameter_realizability/GEOMETRY_E002_LLMVAR01", "src/vpr",
          "validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/export/roster.json",
          "validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/export/policies.json",
          "tests/test_e003_reproducibility.py", "PROJECT_STATUS.md", "CHANGELOG.md",
          "research/S3_parameter_realizability/README.md", ".gitattributes",
          "experiments/E001/formal.yaml", "experiments/E001/prepare_data.py",
          "experiments/CAL01/verifier.py", "src/vpr/verification.py",
          "validation/RQ01_PRE01/asset_preparation.json", "validation/RQ01_E001/rollout_audit.csv"]


def git(*args, input_bytes=None):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT, input=input_bytes)


def index(tree):
    lines = git("ls-tree", "-r", tree, "--", *ROUTES).decode().splitlines()
    files = {}
    oids = [line.split("\t", 1)[0].split()[-1] for line in lines]
    data_stream = git("cat-file", "--batch", input_bytes=("\n".join(oids)+"\n").encode())
    offset = 0
    for line in lines:
        head, path = line.split("\t", 1)
        oid = head.split()[-1]
        end = data_stream.index(b"\n", offset)
        identity, kind, size = data_stream[offset:end].split()
        if identity.decode() != oid or kind != b"blob":
            raise ValueError("manifest object type")
        offset = end+1+int(size)
        data = data_stream[end+1:offset]
        offset += 1
        if path == F:
            continue
        files[path] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), git_blob=oid)
    for rev in REFS.values():
        git("cat-file", "-e", rev+"^{commit}")
    return dict(run_id="e003-reproducibility-001", commits=REFS, files=files,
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
