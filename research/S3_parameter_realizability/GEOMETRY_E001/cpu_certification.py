"""Compare vector and scalar certificates on every retained PILOT01 row."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from pathlib import Path, PurePosixPath
import statistics
import struct
import sys
import time

import numpy as np

from research.S3_parameter_realizability.PRE02_EXEC02.certified_sampler import RandomBits
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import (
    VOCAB_LIMIT, certified_draw, enclose_fast_cpu, enclose_fraction,
)
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import check_same_envelope, read, write
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import history_sha256
from .q30 import enclose_vector
from .replay_queue import ReplayWord, replay_ordered


NAMESPACE = "VPR-S3-REF-SAMPLER-PILOT01"


def equal_bounds(raw):
    start = time.perf_counter()
    scalar = enclose_fast_cpu(raw)
    scalar_seconds = time.perf_counter()-start
    start = time.perf_counter()
    vector = enclose_vector(raw)
    vector_seconds = time.perf_counter()-start
    if scalar.lower != vector.lower or scalar.upper != vector.upper:
        raise ValueError("Q30_INTERVAL_ARRAY_MISMATCH")
    cells = {(2*i+1)*(1<<24)//128 for i in range(64)}
    width = len(scalar.upper)-1
    for i in range(1,width, max(1, width//16)):
        for x,t in ((scalar.lower[i],scalar.upper[-1]),(scalar.upper[i],scalar.lower[-1])):
            edge = (x<<24)//t
            cells.update(n for n in (edge-1,edge,edge+1) if 0 <= n < 1<<24)
    solved = 0
    for n in cells:
        before, after = scalar.witness(n,24),vector.witness(n,24)
        if before != after:
            raise ValueError("Q30_WITNESS_OR_TOKEN_MISMATCH")
        solved += before is not None
    return scalar,{"scalar_seconds":scalar_seconds,"vector_seconds":vector_seconds,
                   "weights":width,"certified_cells":solved,"unresolved_cells":len(cells)-solved}


class ToyBits:
    identity="frozen-rational-test"
    def __init__(self, point):
        self.point=point
    def bit(self,index):
        return int(self.point*(1 << (index+1))) & 1


def artificial():
    pack = lambda values: struct.pack("<"+"f"*len(values),*values)
    cases = {
        "frozen_binary32_tail_and_subnormal":pack([0.,-1.,-32.,-31.9999961853,-7.,-0.,-1.401298464e-45]),
        "frozen_maximal_binary32":pack([3.402823466e38,-3.402823466e38,0.,-1.]),
        "frozen_deep_tail":pack([0.,-0.03125,-17.5,-1000.]),
        "uniform_full_vocab":struct.pack("<f",0.)*VOCAB_LIMIT,
        "frozen_full_vocab_pattern":pack([-i/4096 for i in range(VOCAB_LIMIT)]),
    }
    rows=[]
    for name,raw in cases.items():
        coarse,pos=equal_bounds(raw)
        if len(raw)<128:
            check_same_envelope(coarse,enclose_fraction(raw,96))
        rows.append({"case":name,**pos})
    flat=pack([0.,0.,0.])
    draw=[]
    for point,stat in ((Fraction(1,3)+Fraction(1,2**32),"FRACTION"),(Fraction(1,3),"UNRESOLVED")):
        stream=ToyBits(point)
        ref=certified_draw(flat,stream,0,enclose_fast_cpu)
        test=certified_draw(flat,stream,0,enclose_vector)
        if ref != test or ref.get("method",ref.get("status")) != stat:
            raise ValueError("FRACTION_FALLBACK_OR_UNRESOLVED_MISMATCH")
        draw.append({"case":stat,"bits":ref["uniform_bits"],"token_certified":"token_id" in ref})
    return {"cdf_cases":rows,"fallback_cases":draw}


def audit(pilot,index):
    files=[row for row in read(index)["files"] if row["artifact"].endswith(".f32")]
    scope=Counter(r["artifact"].split("/")[1] for r in files)
    if scope != {"certify":18,"sample":8,"replay":12}:
        raise ValueError("PILOT_RETAINED_ROW_COVERAGE")
    seed=(pilot/"seed.bin").read_bytes()
    if hashlib.sha256(seed).hexdigest()!=read(pilot/"authority.json")["seed_sha256"]:
        raise ValueError("PILOT_SEED_DIGEST_MISMATCH")
    result, jobs = [], []
    for item in files:
        relative=PurePosixPath(item["artifact"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("ABSOLUTE_OR_UNSAFE_RAW_INDEX")
        raw=(pilot/relative).read_bytes()
        if len(raw) != item["bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"] or len(raw) != 4*VOCAB_LIMIT:
            raise ValueError("ARCHIVED_REAL_ROW_BYTES_MISMATCH")
        _, row=equal_bounds(raw)
        stage=relative.parts[1]
        path, offset = relative.stem.rsplit(".",1)
        offset=int(offset)
        if stage != "certify":
            sample=read(pilot/"stages/sample"/f"{path}.json")
            replay=read(pilot/"stages/replay"/f"{path}.json")
            word=sample["positions"][offset]
            proof=word["certificate"]
            if word != replay["positions"][offset] or word["logits_sha256"] != item["sha256"]:
                raise ValueError("PILOT_RAW_ROW_PRIMAL_MISMATCH")
            which=path.split(".")[1]
            prompt_hash=history_sha256(sample["prompt"])
            rng=RandomBits(seed,NAMESPACE,prompt_hash,which[0],int(which[1:]))
            left=certified_draw(raw,rng,proof["bit_start"],enclose_fast_cpu)
            right=certified_draw(raw,rng,proof["bit_start"],enclose_vector)
            if left != right or right != proof:
                raise ValueError("PILOT_SELECTED_TOKEN_WITNESS_MISMATCH")
            row["observed_token_and_witness_match"]=True
            jobs.append(ReplayWord((stage+"."+path,offset),raw,item["sha256"],word["logp_bits"],
                                   replay["positions"][offset]["logp_bits"],seed,NAMESPACE,prompt_hash,
                                   which[0],int(which[1:]),proof["bit_start"],proof))
        result.append({"row":item["artifact"],"sha256":item["sha256"],"stage":stage,**row})
    got=[]
    start=time.perf_counter()
    replay_ordered(jobs,got.append,lambda: None,workers=2,limit=4)
    elapsed=time.perf_counter()-start
    if got != [x.coordinate for x in jobs]:
        raise ValueError("CPU_WORKER_COVERAGE_MISMATCH")
    if any(m in sys.modules for m in ("torch","transformers")):
        raise RuntimeError("Model runtimes imported during CPU verification")
    return {"status":"CPU_EXACT_CANDIDATE_PASS","numpy":np.__version__,"rows_by_stage":dict(scope),
            "retained_rows":len(result),"unique_row_sha256":len({r["sha256"] for r in result}),
            "word_terms":sum(r["weights"] for r in result),"real_anchor_rows":scope["certify"],
            "real_committed_witnesses":len(jobs),"scalar_total_seconds":sum(r["scalar_seconds"] for r in result),
            "vector_total_seconds":sum(r["vector_seconds"] for r in result),
            "scalar_median_seconds":statistics.median(r["scalar_seconds"] for r in result),
            "vector_median_seconds":statistics.median(r["vector_seconds"] for r in result),
            "bounded_cpu_pipeline":{"workers":2,"limit":4,"accepted":len(got),"wall_seconds_including_spawn":elapsed,
                                    "gpu_pipeline_status":"NOT_RUN_AWAITING_APPROVAL"},
            "artificial":artificial(),"rows":result,"real_model_calls":0,"gpu_calls":0,"new_tokens":0}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("pilot","index","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    write(a.output,audit(a.pilot,a.index))
