"""Single-path sampling, independent replay and Score adapters."""
import math
import struct
import time

from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import certified_draw
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import bindings, proof_row, require, stop_kind
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import (
    VerifiedPath,calculate_scores,fp64_bits,history_sha256,sha256,
)
from .ledger import EOS, MAX_TOKENS
from .replay_queue import ReplayWord,replay_ordered


def sample_path(book, forward, cdf, budget, maximum_forward_attempts, preserve_pending):
    initial=book.audit()
    require(initial["pending"] is None or not initial["pending"][3],"UNRESOLVED_DRAW_NO_REDRAW")
    cursor=initial["cursor"]
    history=initial["history"]
    records=list(initial["rows"])
    if not initial["stopped"]:
        for offset in range(len(records),MAX_TOKENS):
            budget()
            book.reserve_forward(offset,maximum_forward_attempts)
            raw,probs=forward(history)
            book.bind_primal(offset,raw)
            try:
                proof=certified_draw(raw,book.stream,cursor,cdf,budget,
                                     checkpoint=lambda cell:book.checkpoint(offset,cell))
            except BaseException:
                preserve_pending(offset,raw)
                raise
            if "token_id" not in proof:
                preserve_pending(offset,raw)
                book.exhaust(offset)
                raise ValueError("UNRESOLVED_DRAW_NO_REDRAW")
            token=proof["token_id"]
            item=proof_row(offset,history,token,raw,float(probs[token]),proof)
            book.commit(offset,item)
            records.append(item)
            history+=(token,)
            cursor=proof["bit_end"]
            if token in EOS:
                break
    suffix=history[len(book.prompt):]
    term=stop_kind(suffix)
    require(term in ("eos","length") and len(suffix)==len(records),"PARTIAL_PATH_NO_COMPLETE_RECEIPT")
    return {"prompt":book.prompt,"continuation":suffix,"positions":records,"termination":term,
            "path_logp":math.fsum(decode_logp(r) for r in records),
            "forward_attempts":book.db.execute("SELECT count(*) FROM requests").fetchone()[0]}


def decode_logp(row):
    return struct.unpack("<d",bytes.fromhex(row["logp_bits"]))[0]


def independent_replay(route,binding,sample,seed,forward,budget,capture,*,workers=2,limit=4):
    prompt,ids=tuple(sample["prompt"]),sample["continuation"]
    require(history_sha256(prompt)==binding["prefix_sha256"],"REPLAY_WRONG_PROMPT")
    require(stop_kind(ids)==sample["termination"] in ("eos","length"),"REPLAY_WRONG_STOP")
    verified=[]
    current={}
    timing={"gpu_forward_and_value_wall_seconds":0.}
    def producer():
        cursor=0
        for i,(target,row) in enumerate(zip(ids,sample["positions"],strict=True)):
            history=prompt+tuple(ids[:i])
            require(row["offset"]==i and row["target"]==target and row["history_sha256"]==history_sha256(history)
                    and row["certificate"]["bit_start"]==cursor,"REPLAY_WRONG_HISTORY_OR_CURSOR")
            start=time.perf_counter()
            raw,probs=forward(history)
            bits=fp64_bits(float(probs[target]))
            timing["gpu_forward_and_value_wall_seconds"]+=time.perf_counter()-start
            if sha256(raw)!=row["logits_sha256"] or bits!=row["logp_bits"]:
                capture(i,raw,True)
                raise ValueError("REPLAY_RAW_OR_PROBABILITY_MISMATCH")
            current[i]=bits,sha256(raw)
            capture(i,raw,False)
            yield ReplayWord((route,i),raw,row["logits_sha256"],bits,row["logp_bits"],seed,
                             binding["namespace"],binding["prefix_sha256"],binding["batch"],binding["index"],
                             cursor,row["certificate"],binding["index"] in (0,31) and i in (0,len(ids)-1))
            cursor=row["certificate"]["bit_end"]
    def accept(key):
        _,offset=key
        bits,digest=current.pop(offset)
        row=sample["positions"][offset]
        verified.append({"offset":offset,"history_sha256":row["history_sha256"],"target":row["target"],
                         "logits_sha256":digest,"logp_bits":bits})
    replay_ordered(producer(),accept,budget,workers=workers,limit=limit,timing=timing)
    total=math.fsum(decode_logp(r) for r in verified)
    require(len(verified)==len(ids) and fp64_bits(total)==fp64_bits(sample["path_logp"]),"REPLAY_PATH_SUM_MISMATCH")
    return {"positions":verified,"termination":sample["termination"],"path_logp":total,"timing":timing}


def validated_score(route,sample,replay,prepare):
    v=VerifiedPath(route,tuple(sample["prompt"]),tuple(sample["continuation"]),
                   bindings(sample["positions"]),bindings(replay["positions"]))
    require(replay["termination"]==sample["termination"],"SCORE_WRONG_STOP")
    return calculate_scores((v,),(route,),prepare)[route]
