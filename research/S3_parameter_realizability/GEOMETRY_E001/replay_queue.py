"""Budgeted, independent CPU certificate workers for ordered canonical replay."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from dataclasses import dataclass
from multiprocessing import get_context
import time

from research.S3_parameter_realizability.PRE02_EXEC02.certified_sampler import RandomBits
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.certified_cdf import certified_draw,enclose_fast_cpu
from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.primal_gate import sha256

from .q30 import enclose_vector


@dataclass(frozen=True)
class ReplayWord:
    coordinate: tuple[str, int]
    raw: bytes
    reference_sha256: str
    probability_bits: str
    reference_probability_bits: str
    seed: bytes
    namespace: str
    prefix_sha256: str
    batch: str
    index: int
    cursor: int
    witness: dict
    scalar_baseline: bool = False


def independently_verify(word):
    if sha256(word.raw) != word.reference_sha256 or word.probability_bits != word.reference_probability_bits:
        raise ValueError("REPLAY_RAW_OR_PROBABILITY_MISMATCH")
    stream = RandomBits(word.seed, word.namespace, word.prefix_sha256, word.batch, word.index)
    proof = certified_draw(word.raw, stream, word.cursor, enclose_vector)
    if "token_id" not in proof or proof != word.witness:
        raise ValueError("REPLAY_CERTIFICATE_MISMATCH")
    if word.scalar_baseline and certified_draw(word.raw,stream,word.cursor,enclose_fast_cpu)!=proof:
        raise ValueError("REPLAY_SCALAR_BASELINE_MISMATCH")
    return word.coordinate


def timed_verify(word):
    start=time.perf_counter()
    return independently_verify(word),time.perf_counter()-start,word.witness["method"],word.scalar_baseline


def replay_ordered(items, accept, budget, *, workers=2, limit=4, timing=None):
    """Consume fixed histories from a GPU producer, with at most limit CPU work packages."""
    if type(workers) is not int or type(limit) is not int or not 1 <= workers <= limit <= 32:
        raise ValueError("Invalid replay queue configuration")
    pending = deque()
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
    start=time.perf_counter()
    if timing is not None:
        timing.update(submitted=0,accepted=0,max_inflight=0,cpu_worker_service_seconds=0.,
                      queue_wait_seconds=0.,scalar_baseline_checks=0,certificate_methods={})

    def drain_one():
        position, result = pending.popleft()
        while True:
            budget()
            wait_started=time.perf_counter()
            try:
                result_value=result.result(timeout=0.25)
            except TimeoutError:
                continue
            finally:
                if timing is not None:
                    timing["queue_wait_seconds"]+=time.perf_counter()-wait_started
            if timing is None:
                verified=result_value
            else:
                verified,elapsed,kind,scalar=result_value
                timing["cpu_worker_service_seconds"]+=elapsed
                timing["accepted"]+=1
                timing["scalar_baseline_checks"]+=scalar
                methods=timing["certificate_methods"]
                methods[kind]=methods.get(kind,0)+1
            if verified != position:
                raise ValueError("REPLAY_RESULT_ORDER_MISMATCH")
            accept(verified)
            return
    try:
        for item in items:
            budget()
            # A completed earlier error stops new submissions immediately.
            while pending and pending[0][1].done():
                drain_one()
            pending.append((item.coordinate, pool.submit(timed_verify if timing is not None else independently_verify,item)))
            if timing is not None:
                timing["submitted"]+=1
                timing["max_inflight"]=max(timing["max_inflight"],len(pending))
            if len(pending) == limit:
                drain_one()
        while pending:
            drain_one()
    finally:
        for _, future in pending:
            future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        if timing is not None:
            timing["pipeline_wall_seconds"]=time.perf_counter()-start
