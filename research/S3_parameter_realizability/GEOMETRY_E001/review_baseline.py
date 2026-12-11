"""Recompute the published PILOT01 archive denominators at the reviewed commit."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

from .access import DESIGN, ROOT


PILOT = "validation/RQ03_S3_REF_SAMPLER_PILOT01_EXEC01"


def review():
    baseline=json.loads(DESIGN.read_bytes())["baseline"]
    sha=baseline["archive"]

    def blob(name):
        return subprocess.check_output(("git","cat-file","blob",f"{sha}:{name}"),cwd=ROOT)

    manifest=json.loads(blob(PILOT+"/artifact_manifest.json"))
    for entry in manifest["files"]:
        data=blob(entry["path"])
        if len(data)!=entry["bytes"] or hashlib.sha256(data).hexdigest()!=entry["sha256"]:
            raise ValueError("ARCHIVED_PILOT_HASH_MISMATCH")
    f=json.loads(blob(PILOT+"/numerical_results.json"))
    c1,c2,c4=f["c1_certification"],f["c2_c3_paths"],f["c4_score"]
    stages=f["stage_records"]
    if not (f["execution_commit"]==baseline["execution"] and c1["independent_cpu_positions"]==18 and c1["unresolved_cells"]==3
            and c2["committed_tokens"]==c2["replayed_positions"]==854
            and len(c4["paths"])==4 and all(len(r["score"])==64 and all(map(math.isfinite,r["score"]))
                                            for r in c4["paths"].values())
            and len(c4["jvp_checks"])==16 and all(r["abs_error"]<=r["tolerance"] for r in c4["jvp_checks"])
            and all(r["status"]=="PASS" and r["receipt_verified"]
                    and r["weights"]["device_fp32_before"]==r["weights"]["device_fp32_after"] for r in stages.values())
            and len({r["gpu_uuid_sha256"] for r in stages.values()})==1):
        raise ValueError("ARCHIVED_PILOT_SCOPE_OR_DENOMINATOR_MISMATCH")
    return {"archive_sha":sha,"execution_sha":f["execution_commit"],"artifact_entries_rehashed":len(manifest["files"]),
            "anchor_rows":18,"c1_unresolved_preserved":3,"new_tokens":854,"replayed_positions":854,"paths":4,
            "directions_each":64,"jvp_checks":16,"gpu_calls":0,"raw_model_weight_recomputation":False}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    a.output.write_bytes((json.dumps(review(),indent=2)+"\n").encode())
