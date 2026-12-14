"""Only on the authorized host. Never export private/, object-level answers or identities."""
import os
import secrets
from collections import Counter, defaultdict
from common import (Path, SRC, GEO, FINAL, OUT, read, save, require, base_data, digest,
                    blind_inventory, sha, identity, uid)
from experiments.E001.verify_dual import verify_with_context
from experiments.E001.prepare_data import extract_truth
from experiments.CAL01.verifier import (BOX, CUE, DECORATION, _box_answer, _unescaped,
                                          _compare, verify_candidate, extract_final)
from vpr.verification import verify_answer
from research.S3_parameter_realizability.GEOMETRY_E001.prefixes import load_frozen
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import history_sha256
from research.S3_parameter_realizability.PRE01.inputs import jsonl


def relation(dataset, left, right):
    if not left or not right:
        return "NO_PAIR"
    if left == right:
        return "EXACT"
    a, b = _compare(dataset,left,right,5), _compare(dataset,right,left,5)
    if a.correct and b.correct:
        return "EQUIVALENT"
    if a.verification_status == b.verification_status == "incorrect":
        return "DISAGREE"
    return "UNRESOLVED"


def syntax(dataset, text, v0_answer):
    boxes = [_box_answer(text,m.end()) for m in BOX.finditer(text) if _unescaped(text,m.start())]
    complete = [(value,end) for value,end in boxes if value]
    candidates = extract_final(text)
    prior = [relation(dataset,value,complete[-1][0]) for value,_ in complete[:-1]]
    return dict(complete_boxes=len(complete), incomplete_or_empty=len(boxes)-len(complete),
                has_cue=bool(CUE.search(text)), terminal_box=bool(complete and
                DECORATION.fullmatch(text[complete[-1][1]:])), strict_candidates=len(candidates),
                null_candidate=None in candidates,
                last_strict_vs_V0=relation(dataset,candidates[-1] if candidates else None,v0_answer),
                earlier_vs_last=("DISAGREE" if "DISAGREE" in prior else "UNRESOLVED" if
                    "UNRESOLVED" in prior else "AGREE" if prior else "NO_PAIR"))


def secure_queues(packets, destination):
    """Break publicly reconstructible hashes and sorted strata. No verdict is prefilled."""
    by_id = {p["review_id"]:p for p in packets}
    require(len(by_id) == len(packets) == 65, "PACKET_COUNT")
    receipt = {}
    for role in ["reader_1","reader_2"]:
        binding = {secrets.token_hex(16):i for i in by_id}
        queue = [{"blind_id":key, "question":by_id[i]["question"],
                  "full_assistant_answer":by_id[i]["full_assistant_answer"]} for key,i in binding.items()]
        secrets.SystemRandom().shuffle(queue)
        require(len(binding)==65 and set(binding.values())==set(by_id), "BIJECTION_REQUIRED")
        save(role+"_admin.json",binding,folder=destination)
        save(role+".json",queue,folder=destination)
        receipt[role] = dict(count=len(queue), identity_remapped=True, dispatched=False)
    return receipt


def verify_origin(root, run, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    from transformers import AutoTokenizer
    historical = root/"results/E001/e001-g128-001"
    snapshot = root/"models/qwen2.5-1.5b-989aa798"
    lock = read(SRC/"validation/RQ03_S3_PRE01_DIAG01/gpu_evidence/inputs.json")["model_asset_sha256"]
    for f in ("tokenizer.json","tokenizer_config.json","vocab.json","merges.txt"):
        require(digest(snapshot/f)==lock[f],"TOKENIZER")
    for f,h in read(GEO/"design.json")["labels"]["verifier_files"].items():
        require(digest(SRC/f)==h,"VERIFIER_SHA")
    tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    config, items = load_frozen(historical)
    roots = list(jsonl(historical/"prefixes.jsonl"))
    prompt = {(r["dataset"],r["question_id"]):r["prefix_token_ids"] for r in roots if r["prefix_id"]=="P0"}
    manifest = read(SRC/"validation/RQ03_S3_GEOMETRY_E001/prefix_manifest.json")
    by_x = {r["prefix_id"]:r for r in manifest["prefixes"]}
    raw, tables = {}, {}
    for x,_,r in items:
        package = by_x[x]
        dataset, shard, pos = r["dataset"],r["source_shard"],r["source_row"]
        path = root/"datasets"/dataset/shard
        if path not in tables:
            require(digest(path)==package["source_shard_sha256"]==config["datasets"][dataset]["files"][shard],
                    "DATASET_SHA")
            tables[path] = pq.ParquetFile(path).read(use_threads=False)
        record = tables[path].slice(pos,1).to_pylist()[0]
        question = record["question" if dataset=="gsm8k" else "problem"]
        require(extract_truth(dataset,record)==r["ground_truth"] and r["question"]==question
                and sha(question)==package["question_text_sha256"] and
                sha(r["question_id"])==package["question_id_sha256"] and
                r["dataset_revision"]==package["dataset_revision"] and
                history_sha256(r["prefix_token_ids"])==package["prompt_history_sha256"], "PINNED_SOURCE")
        raw[x] = r
    audit_rows = {r["artifact"]:r["sha256"] for r in read(FINAL/"raw_data_index.json")["files"]}
    def checked(name):
        require(digest(run/name)==audit_rows[name],"RESTRICTED_OBJECT")
        return read(run/name)
    index, _ = blind_inventory(rows)
    require(index==checked("labels/blind_admin_index.json"),"SELECTION")
    packets=checked("labels/blind_packets.json")
    require([p["review_id"] for p in packets]==[v["review_id"] for v in index],"IDENTITIES")
    selected={tuple(i["path"]):p for i,p in zip(index,packets,strict=True)}

    def decode(ids):
        return tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    def records():
        for row in rows:
            original = raw[row["prefix_id"]]
            sample = checked("sample/"+row["device_sha256"]+"/"+uid(row)+"/result.json")
            pre,ids = sample["prompt"],sample["continuation"]
            p0 = prompt[original["dataset"],original["question_id"]]
            require(pre==original["prefix_token_ids"] and pre[:len(p0)]==p0 and
                    row["dataset"]==original["dataset"] and
                    sha(original["question_id"]+"\0"+original["ground_truth"])==row["gold_identity_sha256"],
                    "CONTEXT_OR_GOLD")
            eos={151645,151643}
            require(len(ids)==row["cost_tokens"] and sample["termination"]==row["stop"] and
                    (ids[-1] in eos)==(row["stop"]=="eos") and not eos.intersection(ids[:-1]), "STOP")
            yield dict(dataset=original["dataset"],question_id=original["question_id"],
                       prefix_id=original["prefix_id"],ground_truth=original["ground_truth"],
                       prefix_token_ids=pre,prefix_tokens=len(pre),generated_token_ids=ids,
                       generated_tokens=len(ids),response_text=decode(ids),prior=pre[len(p0):],
                       row=row,question=original["question"])
    cache, flags, tab = [], [], defaultdict(Counter)
    special=set(tokenizer.all_special_ids)
    for item in verify_with_context(records(),roots,tokenizer,timeout=5):
        r=item["row"]
        prior,ids = item["prior"],item["generated_token_ids"]
        v0,v1=item["verifiers"]["V0"],item["verifiers"]["V1"]
        short,full=item["response_text"],item["assistant_context"]["assistant_full_text"]
        require(decode(prior+ids)==full and len(prior)==(0 if item["prefix_id"]=="P0" else 64),
                "ASSISTANT_BOUNDARY")
        for k,v in [("V0",v0),("V1",v1)]:
            require((r[k],r[k+"_version"],r[k+"_status"])==
                    (v["correct"],v["version"],v["verification_status"]), "AUTOMATIC_LABEL_REPLAY")
        if identity(r) in selected:
            pack=selected[identity(r)]
            require(pack==dict(review_id=pack["review_id"],question=item["question"],
                               full_assistant_answer=full),"PACKET_CONTENT")
        dataset,gold=r["dataset"],item["ground_truth"]
        v0_full=verify_answer(dataset,full,gold,timeout=5)
        v1_short=verify_candidate(dataset,short,gold,timeout=5)
        details = dict(V0_context_change=(v0_full.correct!=r["V0"]),
                       V1_context_change=(v1_short.correct!=r["V1"]),
                       V0_extraction_change=v0_full.extracted_answer!=v0["extracted_answer"],
                       V1_extraction_change=v1_short.extracted_answer!=v1["extracted_answer"],
                       V0_full=v0_full.correct,V1_suffix=v1_short.correct,
                       extra_special=bool(special.intersection(ids[:-1] if r["stop"]=="eos" else ids)),
                       joint_differs_from_concat=full!=decode(prior)+short)
        cache.append(dict(coordinate=identity(r), suffix=short, full=full, gold=gold,
                          verifiers=item["verifiers"], candidates=extract_final(full),
                          V0_full=vars(v0_full),V1_suffix=vars(v1_short)))
        discordant = r["V0"]!=r["V1"]
        groups = ["all", dataset, "batch_"+r["batch"],dataset+"_"+r["batch"],
                  item["prefix_id"], r["stop"],r["prefix_id"]]
        for group in groups:
            tab[group].update(dict(n=1, V0=r["V0"],V1=r["V1"], discordant=discordant, **details))
            if discordant:
                tab[group][r["V1_status"]]+=1
        if discordant:
            flags.append(dict(**details,**syntax(dataset,full,v0["extracted_answer"]),
                              V1_status=r["V1_status"],dataset=dataset,stop=r["stop"],
                              original_prompt_shape=item["prefix_id"],
                              V0_full_status=v0_full.verification_status,
                              V1_suffix_status=v1_short.verification_status))
    require(len(cache)==768 and len(flags)==135,"COUNT")
    private=OUT/"private"
    save("reconstructed_inputs_and_answers.json",cache,folder=private)
    queues=secure_queues(packets,private)
    hist={}
    for key in ["all","answer_missing","answer_unparseable","gsm8k","math","length","eos"]:
        subset=[r for r in flags if key=="all" or key in [r["dataset"],r["V1_status"],r["stop"]]]
        hist[key]=dict(n=len(subset), attributes={k:Counter(str(r[k]) for r in subset) for k in flags[0]})
    return dict(status="PASS",human="HUMAN_PENDING",post_hoc=True, reviewed_by_two=0,
                private_queues=queues,original_packet_matches=len(selected),verified_gold_sources=len(raw),
                pinned_shards=len(tables),verified_pairs=len(cache),by_group=tab,
                disagreement_syntax=hist, confirmed_human_error_attributions=None)


if __name__=="__main__":
    run=Path(os.environ["RUN"]).resolve()
    require((run/"source").resolve()==SRC and not OUT.is_relative_to(run), "READ_ONLY_RUN")
    save("verifier_audit.json",verify_origin(run.parents[2],run,base_data()[0]))
