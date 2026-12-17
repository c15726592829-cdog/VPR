"""Run from the clean execution commit with the pre-registered design as its parent."""
import os
import time
START = time.perf_counter()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np

from ..GEOMETRY_E002_POLICY01.actor import require
from ..GEOMETRY_E002_POLICY01.run import dump, git, table
from ..GEOMETRY_E002_POLICY01.train import fingerprint
from .learner import grid, fit, frozen_policy
from .value import learn, predict
from .evaluate import evaluate
from .statistics import by_repeat, comparisons, calibration, risks

FREEZE = "891e295e6fcdb88462839f81f968c2be63710e5d"
SOURCE = "research/S3_parameter_realizability/GEOMETRY_E002_EXPLORATION01/"
BASE = "31c9f53d1da727745428190b697b7baa6f416bce"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seal(theta, models):
    buf = b"".join(w.astype("<f8").tobytes() for nodes, w in models.values())
    return fingerprint(theta), digest(buf)


def dimension_check(tables):
    sizes = {name: len(data) for name, data in tables.items()}
    require(sizes == {"training.csv.gz": 49152, "receipts.csv": 96, "interventions.csv.gz": 14400,
                      "policies.csv.gz": 67200, "deployments.csv.gz": 19200,
                      "decisions.csv.gz": 24000, "effects.csv.gz": 9600, "replicates.csv": 384,
                      "summary.csv": 12, "contrasts.csv": 14, "calibration.csv": 36, "risk.csv": 360},
            ("counts", sizes))
    return sizes


def run(out):
    exec_sha = git("rev-parse", "HEAD").decode().strip()
    require(git("rev-parse", "HEAD^").decode().strip() == FREEZE and not git("status", "--porcelain"),
            "use the clean execution commit")
    require(git("rev-parse", FREEZE + "^").decode().strip() == BASE, "base")
    require(not git("diff", "--name-only", BASE, exec_sha, "--", "validation", "research/S3_parameter_realizability/GEOMETRY_E002_POLICY01"),
            "history")
    paths = [SOURCE + name for name in ("PROTOCOL.md", "design.json")]
    require(not git("diff", "--name-only", FREEZE, exec_sha, "--", *paths), "protocol")
    cfg = json.loads(git("show", FREEZE + ":" + paths[1]))
    require(cfg["base"] == BASE and cfg["task"] == "VPR-S3-E002-EXPLORATION01", "design")
    dump(out / "provenance.json", dict(execution=exec_sha, protocol=FREEZE, config=cfg,
         sha256={p: digest(git("show", FREEZE + ":" + p)) for p in paths},
         python=platform.python_version(), numpy=np.__version__, system=platform.system(),
         arch=platform.machine(), cpu=platform.processor(), numeric_threads=1))

    clocks = {}
    def mark(name):
        elapsed = time.perf_counter() - START
        cpu = time.process_time()
        size = sum(f.stat().st_size for f in out.iterdir())
        require(cpu < 3600 and size < 2**30, "resource limit")
        clocks[name] = dict(cpu=cpu, wall=elapsed, bytes=size)
        print(name, f"{cpu:.4f}", f"{elapsed:.4f}", size, flush=True)

    source = grid(cfg)
    traces, receipts, mc, frozen = [], [], [], []
    for arm in cfg["arms"]:
        for rep in range(32):
            tag = dict(arm=arm, rep=rep)
            theta, log, identity = fit(arm, rep, source)
            traces.extend(log)
            models, counts, hashes = learn(rep, source, frozen_policy(theta, source))
            mc.extend(dict(**tag, **r) for r in counts)
            locked = seal(theta, models)
            require(locked[0] == identity["final"], "actor drift")
            receipts.append(dict(**identity, **hashes, value_sha=locked[1]))
            frozen.append((tag, locked, theta, models))
            if (rep + 1) % 8 == 0:
                mark(f"{arm}-{rep+1}")
    samples = sum(r["n"] for r in traces)
    extra = sum(r["stop_n"] + r["ask_n"] for r in mc)
    require(samples == 35389440 and extra == 8847360 and len(frozen) == 96, "training totals")
    table(out / "receipts.csv", receipts)
    table(out / "interventions.csv.gz", mc)
    table(out / "training.csv.gz", traces)
    mark("locked")
    held_out = grid(cfg, True)
    require(not {c[0] for c in source} & {c[0] for c in held_out}, "test overlap")
    trees, outcomes, decisions, effects, times = [], [], [], [], []
    for tag, locked, theta, models in frozen:
        start = time.perf_counter_ns()
        policy = frozen_policy(theta, held_out)
        mid = time.perf_counter_ns()
        estimates = predict(models, held_out)
        end = time.perf_counter_ns()
        times.append(dict(**tag, policy_table_ns=mid-start, value_table_ns=end-mid))
        require(seal(theta, models) == locked, "inference changed parameters")
        trees.extend(dict(**tag, i=i, l=l, b=b, t=t, h=h, z_seen=z, ask=q, stop_left=p)
                     for (i, l, b, t, h, z), (q, p) in policy.items())
        new, hist, change = evaluate(held_out, policy, estimates)
        for dest, additions in ((outcomes, new), (decisions, hist), (effects, change)):
            dest.extend(dict(**tag, **r) for r in additions)
    mark("enumerated")
    repeats, summary, arrays = by_repeat(outcomes)
    comparison = comparisons(arrays)
    tables = {"training.csv.gz": traces, "receipts.csv": receipts, "interventions.csv.gz": mc,
              "policies.csv.gz": trees, "deployments.csv.gz": outcomes, "decisions.csv.gz": decisions,
              "effects.csv.gz": effects, "replicates.csv": repeats, "summary.csv": summary,
              "contrasts.csv": comparison, "calibration.csv": calibration(decisions), "risk.csv": risks(effects)}
    sizes = dimension_check(tables)
    for name, rows in tables.items():
        if name not in ("training.csv.gz", "receipts.csv", "interventions.csv.gz"):
            table(out / name, rows)
    table(out / "timing.csv", times)
    mark("exported")
    primary, = [r for r in comparison if r["primary"]]
    dump(out / "execution_receipt.json", dict(run=cfg["run"], status="EXECUTED_PENDING_VERIFICATION",
         execution=exec_sha, freeze=FREEZE, samples=samples, valuation=extra, rows=sizes,
         synthetic_queries=sum(int(r["voluntary"] + r["forced"] + r["second"]) for r in traces),
         valuation_queries=sum(int(r["cost_units"]) // r["l"] for r in mc),
         clocks=clocks, primary=primary["verdict"], hardware_gpu_jobs=0, llm_requests=0,
         human_calibration="NOT_PLANNED"))
    print("primary", primary["verdict"], flush=True)


if __name__ == "__main__":
    destination = Path(sys.argv[1]).resolve()
    require(not destination.is_relative_to(Path.cwd().resolve()), "output outside checkout")
    destination.mkdir(exist_ok=False, parents=True)
    run(destination)
