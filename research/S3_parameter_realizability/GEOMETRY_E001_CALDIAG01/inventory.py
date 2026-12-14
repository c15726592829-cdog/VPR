"""Seal the Git archive and, when available, all restricted G32 objects."""
import csv
from collections import Counter
import itertools
import subprocess
import numpy as np
from common import (BASE_DIR, FINAL, FINAL_MANIFEST, BASE, EXEC, PRE, SRC, GEO, RUN_ID,
                    Path, read, save, require, digest, base_data, uid, blind_inventory, os)


def verify():
    rows, analysis = base_data()
    manifest = read(FINAL/"artifact_manifest.json")
    require(manifest["execution_commit"] == EXEC and manifest["pre_sampling_archive_commit"] == PRE
            and manifest["run_id"] == RUN_ID and len(manifest["files"]) == 20, "BASELINE")
    for f in read(BASE_DIR/"artifact_manifest.json")["files"]:
        require(digest(BASE_DIR/f["path"]) == f["sha256"], "PRE_COMMITMENT")
    plan = read(BASE_DIR/"run_plan.json")
    require(plan["execution_commit"] == EXEC and plan["approved_G"] == 32 and
            plan["design_sha256"] == digest(GEO/"design.json") and
            plan["seed_commitment_sha256"] == digest(BASE_DIR/"seed_commitment.json"), "PLAN")
    devices = plan["qualified_gpu_uuid_sha256"]
    require(len(set(devices)) == 2, "DEVICE_COUNT")
    audit = list(csv.DictReader((FINAL/"rollout_audit.csv").open(encoding="utf8")))
    idx = {e["route_id"]:e for e in audit}
    require(len(rows) == len(audit) == len(idx) == 768, "DENOMINATOR")
    require({uid(r) for r in rows} == set(idx) ==
            {f"X{x:02}.{b}.{i:03}" for x,b,i in itertools.product(range(12),"AB",range(32))}, "GRID")
    require(len({a["sampling_stream_sha256"] for a in audit}) == len(rows), "RANDOM_STREAMS")
    for r in rows:
        e = idx[uid(r)]
        require(all(e[k] == str(v) for k,v in r.items() if k != "score" and k!="stop")
                and e["termination"] == r["stop"], "AUDIT_LABEL")
        require(r["device_sha256"] == devices[(int(r["prefix_id"][1:])+r["rollout_index"])%2],
                "PARTITION")
        require(all(e[k+"_status"] == "PASS" for k in ["sample","replay","score","label"])
                and all(int(e[k]) == r["cost_tokens"] for k in ["sample_committed_tokens",
                "sample_forward_attempts","replay_tokens","score_positions"]), "PATH_STATUS")
        require(e["pending_checkpoint"] == e["exhausted_draw"] == "False" and r["human"]=="PENDING"
                and 1 <= r["cost_tokens"] <= 1024 and (r["stop"] == "eos" or
                (r["stop"] == "length" and r["cost_tokens"] == 1024)), "PATH_STOP")
    z = np.array([r["score"] for r in rows])
    require(z.shape == (768,64) and np.isfinite(z).all(), "SCORE")
    joint = Counter(str(int(r["V0"]))+str(int(r["V1"])) for r in rows)
    reasons = Counter(r["V1_status"] for r in rows if r["V0"] != r["V1"])
    tokens = sum(r["cost_tokens"] for r in rows)
    require(tokens == 277653 and joint == {"11":298, "00":335, "10":135} and
            reasons == {"answer_missing":121,"answer_unparseable":14}, "FROZEN_COUNTS")
    blind, table = blind_inventory(rows)
    require(len(blind)==65 and sum(t["denominator"] for t in table)==768, "BLIND_SAMPLE")
    raw = read(FINAL/"raw_data_index.json")["files"]
    files = {r["artifact"]:r for r in raw}
    require(len(files)==len(raw)==9456, "ORIGINAL_INDEX")
    for r in rows:
        for stage in ("sample","replay","score"):
            key = "/".join((stage,r["device_sha256"],uid(r),"result.json"))
            require(idx[uid(r)][stage+"_result_sha256"] == files[key]["sha256"], "RAW_LINK")
    evidence = {"status":"METADATA_ONLY", "count":len(files)}
    if "RUN" in os.environ:
        run = Path(os.environ["RUN"]).resolve()
        git = lambda *args: subprocess.check_output(["git","--no-optional-locks","-C",str(SRC),*args])
        require(git("rev-parse","HEAD").decode().strip()==EXEC and
                not git("status","--porcelain","--untracked-files=no"), "ORIGINAL_SOURCE")
        for n,(name,meta) in enumerate(files.items()):
            f = (run/name).resolve()
            require(f.is_relative_to(run) and f.stat().st_size == meta["bytes"]
                    and digest(f) == meta["sha256"], "ORIGINAL_HASH_AT_INDEX_"+str(n))
        require(read(run/"labels/blind_admin_index.json")==blind, "BLIND_ADMIN")
        require(read(run/"labels/labeled_score_dataset.json")==rows and
                digest(run/"formal_analysis.json")==digest(FINAL/"formal_analysis.json") and
                digest(run/"run_plan.json")==digest(BASE_DIR/"run_plan.json"), "SERVER_BINDING")
        for r in rows:
            z = read(run/"score"/r["device_sha256"]/uid(r)/"result.json")
            require(z["score"]==r["score"] and z["positions_verified"]==r["cost_tokens"], "RAW_SCORE")
        evidence.update(status="PASS",bytes=sum(f["bytes"] for f in raw),
                        score_vectors_compared=len(rows), admin_matches=len(blind))
    return dict(status="PASS", base_commit=BASE, execution_commit=EXEC, pre_sampling_commit=PRE,
                run=RUN_ID, final_manifest_sha256=FINAL_MANIFEST, final_files=21, raw=evidence,
                sample_streams=len(rows), tokens=tokens, score_components=768*64, prefixes=12,
                label_pairs={k:joint[k] for k in ["00","01","10","11"]}, reasons=reasons,
                positives={k:sum(r[k] for r in rows) for k in ["V0","V1"]},
                batches=Counter(r["batch"] for r in rows), terminations=Counter(r["stop"] for r in rows),
                device_by_batch=Counter(str(devices.index(r["device_sha256"]))+r["batch"] for r in rows),
                blind_candidates=len(blind), strata=table, human="HUMAN_PENDING",
                frozen_estimates={k:analysis[k]["estimate"] for k in
                                  ["V0_primary","V1_sensitivity","V0_device_stratified"]})


if __name__=="__main__":
    save("FROZEN_G32_INVENTORY.json", verify())
