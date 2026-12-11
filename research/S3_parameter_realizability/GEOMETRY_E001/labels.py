"""Approved dual automatic labeling and private blind-review packet preparation."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

from research.S3_parameter_realizability.PRE01.inputs import jsonl
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import digest_file,read,require,write
from .access import DESIGN,ROOT,permit
from .coordinates import fixed_shards
from .prefixes import load_frozen
from .production import declared_result,passing,study_plan


def choose_blind(rows, rules):
    bins=defaultdict(list)
    for row in rows:
        length=row["cost_tokens"]
        group=(row["dataset"],row["V0"],row["V1"],sum(length>b for b in rules["length_breaks"]),row["stop"])
        identity=(row["prefix_id"],row["batch"],row["rollout_index"])
        hashed=hashlib.sha256(repr(("VPR_S3_E001_BLIND_V1",identity)).encode()).hexdigest()
        bins[group].append((hashed,row))
    selected=[]
    for group,items in sorted(bins.items()):
        for digest,r in sorted(items,key=lambda z:z[0])[:rules["draws_per_nonempty_stratum"]]:
            selected.append({"review_id":digest,"row":r,
                             "stratum":{"dataset":group[0],"V0":group[1],"V1":group[2],
                                        "length_index":group[3],"stop":group[4],"denominator":len(items)}})
    return selected


def prepare(args):
    approval,_=permit(args.approval,"DUAL_LABELS_AND_HUMAN_REVIEW",args.execution_commit)
    plan,plan_sha=study_plan(args.run)
    require(args.execution_commit==plan["execution_commit"] and approval["run_plan_sha256"]==plan_sha
            and approval["approved_G"]==32,"LABEL_APPROVAL_NOT_BOUND_TO_DATASET")
    sample=passing(args.run,"sample",plan,plan_sha)
    score=passing(args.run,"score",plan,plan_sha)
    config=read(DESIGN)
    require(all(hashlib.sha256((ROOT/file).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==sha
                for file,sha in config["labels"]["verifier_files"].items()),
            "VERIFIER_CODE_IDENTITY_MISMATCH")

    from experiments.E001.verify_dual import verify_with_context
    from transformers import AutoTokenizer

    previous=read(ROOT/"validation/RQ03_S3_PRE01_DIAG01/gpu_evidence/inputs.json")
    asset_names=("tokenizer.json","tokenizer_config.json","vocab.json","merges.txt")
    locked=previous["model_asset_sha256"]
    require(all(digest_file(args.snapshot/name)==locked[name] for name in asset_names if name in locked)
            and all(name in locked for name in ("tokenizer.json","tokenizer_config.json")),"LABEL_TOKENIZER_IDENTITY")
    tokenizer=AutoTokenizer.from_pretrained(args.snapshot,trust_remote_code=False,local_files_only=True)
    _,items=load_frozen(args.e001_source)
    raw={i:row for i,_,row in items}
    aids=[]
    release=[]
    path_roots=list(jsonl(args.e001_source/"prefixes.jsonl"))
    for dev,coords in fixed_shards(32,plan["qualified_gpu_uuid_sha256"]).items():
        for c in coords:
            s=declared_result(args.run,"sample",dev,c.uid,sample["paths"][c.uid])
            original=raw[c.prefix]
            require(s["prompt"]==original["prefix_token_ids"],"LABEL_ASSISTANT_PREFIX_MISMATCH")
            ids=s["continuation"]
            aids.append({"dataset":original["dataset"],"question_id":original["question_id"],"prefix_id":original["prefix_id"],
                         "ground_truth":original["ground_truth"],"prefix_token_ids":s["prompt"],"prefix_tokens":len(s["prompt"]),
                         "generated_token_ids":ids,"generated_tokens":len(ids),
                         "response_text":tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                         "question":original["question"],"coordinate":c,"device":dev,"stop":s["termination"]})
    private=[]
    for r in verify_with_context(aids,path_roots,tokenizer,timeout=5):
        c=r["coordinate"]
        v0,v1=r["verifiers"]["V0"],r["verifiers"]["V1"]
        require(v0["version"]=="V0" and v1["version"]=="CAL01-V1.0"
                and type(v0["correct"]) is bool and type(v1["correct"]) is bool,"MISSING_REQUIRED_AUTOMATIC_LABEL")
        row={"prefix_id":c.prefix,"batch":c.batch,"rollout_index":c.index,"dataset":r["dataset"],
             "cost_tokens":r["generated_tokens"],"stop":r["stop"],"V0":v0["correct"],"V1":v1["correct"],
             "V0_status":v0["verification_status"],"V1_status":v1["verification_status"],
             "V0_version":v0["version"],"V1_version":v1["version"],"human":"PENDING"}
        private.append(row|{"question":r["question"],"assistant_text":r["assistant_context"]["assistant_full_text"]})
        z=declared_result(args.run,"score",r["device"],c.uid,score["paths"][c.uid])
        require(z["positions_verified"]==row["cost_tokens"] and len(z["score"])==64,"LABEL_SCORE_PATH_LENGTH")
        release.append(row|{"score":z["score"],"device_sha256":r["device"],
                            "gold_identity_sha256":hashlib.sha256(
                                (r["question_id"]+"\0"+r["ground_truth"]).encode()).hexdigest()})
    require(len(release)==768,"INVALID_COMPLETE_LABEL_DENOMINATOR")
    args.output.mkdir(mode=0o700)
    selected=choose_blind(private,config["labels"]["human_stratification"])
    write(args.output/"blind_packets.json",[{"review_id":r["review_id"],"question":r["row"]["question"],
          "full_assistant_answer":r["row"]["assistant_text"]} for r in selected],durable=True)
    write(args.output/"blind_admin_index.json",[{"review_id":r["review_id"],"stratum":r["stratum"],"path":(
          r["row"]["prefix_id"],r["row"]["batch"],r["row"]["rollout_index"]),"human":"PENDING"} for r in selected],durable=True)
    file=args.output/"labeled_score_dataset.json"
    write(file,release,durable=True)
    write(args.output/"COMPLETE.json",{"status":"PASS","stage":"DUAL_LABELS","execution_commit":args.execution_commit,
          "approved_G":32,"run_plan_sha256":plan_sha,"qualification_sha256":plan["qualification_sha256"],
          "qualified_gpu_uuid_sha256":plan["qualified_gpu_uuid_sha256"],
          "score_receipt_sha256":digest_file(args.run/"score_COMPLETE.json"),
          "labeled_dataset_sha256":digest_file(file),"paths":768,"human_status":"PENDING",
          "blind_candidates":len(selected)},durable=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("approval","run","e001-source","snapshot","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--execution-commit",required=True)
    prepare(p.parse_args())
