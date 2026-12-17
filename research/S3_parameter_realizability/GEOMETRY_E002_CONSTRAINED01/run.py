"""One frozen, CPU-only run. Write output to a fresh external directory."""
from collections import defaultdict
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys
import time

START = time.perf_counter()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from ..GEOMETRY_E002_POLICY01.actor import require
from ..GEOMETRY_E002_POLICY01.train import fingerprint
from ..GEOMETRY_E002_POLICY01.run import git, dump, table
from ..GEOMETRY_E002_EXPLORATION01.learner import fit, frozen_policy
from .allocation import auto, draw_counts, learn, select

FREEZE = "098fcf30b98b1aafd0772746ed2cd1b874a7beee"
BASE = "b5460bfaea9bb19477cfb6aeb0a044f45f81ce57"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_CONSTRAINED01/"
COUNTS = {"training.csv.gz": 32768, "locks.csv": 64, "routes.csv.gz": 143360,
          "frequencies.csv.gz": 7680, "candidates.csv.gz": 8320, "predictions.csv.gz": 12800,
          "test.csv.gz": 89600, "replicates.csv": 896, "summary.csv": 14, "contrasts.csv": 20,
          "risk.csv": 240, "strata.csv": 91, "account.csv": 128}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lock(theta, values, choices):
    return sha((fingerprint(theta) + fingerprint([values.coef, values.mass])
                + json.dumps(choices, sort_keys=True)).encode())


def log_policy(records, rep, split, policy):
    records["routes.csv.gz"].extend(dict(rep=rep, split=split, i=i, l=l, b=b, t=t,
        h=h, observed=z, ask=p, left_if_stop=a) for (i, l, b, t, h, z), (p, a) in policy.items())


def prove(out):
    execution = git("rev-parse", "HEAD").decode().strip()
    require(git("rev-parse", "HEAD^").decode().strip() == FREEZE and not git("status", "--porcelain"),
            "use the clean execution commit")
    require(git("rev-parse", FREEZE+"^").decode().strip() == BASE, "protocol parent")
    specs = [SRC+name for name in ("PROTOCOL.md", "design.json")]
    require(not git("diff", "--name-only", FREEZE, execution, "--", *specs), "frozen design changed")
    changes = git("diff", "--name-only", BASE, execution).decode().splitlines()
    require(all(p.startswith(SRC) or p in (".gitattributes", "tests/test_e002_constrained.py")
                for p in changes), "ancestry")
    cfg = json.loads(git("show", FREEZE+":"+specs[1]))
    require(cfg["base"] == BASE and cfg["task"] == "VPR-S3-E002-CONSTRAINED01", "study")
    require(len(set(cfg["source"]+cfg["calibration"]+cfg["target"])) == 40
            and len(set(cfg["prices"]+cfg["unseen_prices"])) == 5, "split leakage")
    dump(out/"provenance.json", dict(execution=execution, protocol=FREEZE, config=cfg,
         sha256={p: sha(git("show", FREEZE+":"+p)) for p in specs},
         python=platform.python_version(), numpy=np.__version__, system=platform.system(),
         arch=platform.machine(), cpu=platform.processor(), numeric_threads=1))
    return cfg, execution


def run(out):
    cfg, execution = prove(out)
    records, fitted, clocks = defaultdict(list), [], {}

    def mark(name):
        size = sum(p.stat().st_size for p in out.iterdir())
        cpu, wall = time.process_time(), time.perf_counter()-START
        require(cpu < 3600 and size < 2**29, "resource stop")
        clocks[name] = dict(cpu=cpu, wall=wall, bytes=size)
        print(name, round(cpu, 4), round(wall, 4), size, flush=True)

    source, cal = [list(product(cfg[k], cfg["prices"], cfg["budgets"])) for k in ("source", "calibration")]
    for r in range(cfg["repeats"]):
        theta, trace, identity = fit("EARLY", 1000+r, source)
        require(identity["rep"] == r+1000 and identity["final"] == fingerprint(theta), "actor identity")
        for block in theta:
            block.flags.writeable = False
        for row in trace:
            records["training.csv.gz"].append(dict(row, rep=r))
        parts, hashes = [], {}
        for split, cells, k in (("fit", source, 4), ("cal", cal, 5)):
            pol = frozen_policy(theta, cells)
            log_policy(records, r, split, pol)
            hist, digest = draw_counts(cells, pol, r, k)
            hashes[split+"_draw"] = digest
            for x, counts in zip(cells, hist, strict=True):
                records["frequencies.csv.gz"].append(dict(rep=r, split=split, i=x[0], l=x[1], b=x[2],
                    **{f"n{j}": n for j, n in enumerate(counts.ravel())}))
            parts.append((hist, pol))
        model = learn(source, parts[0][0])
        choices, candidates = select(cal, parts[1][0], auto(cal, parts[1][1]), model)
        records["candidates.csv.gz"].extend(dict(rep=r, **row) for row in candidates)
        seal = lock(theta, model, choices)
        records["locks.csv"].append(dict(identity, rep=r, actor_id=2000+r, **hashes, **choices, seal=seal))
        fitted.append((theta, model, choices, seal))
        if (r+1) % 8 == 0:
            mark(f"trained-{r+1}")
    require(len({item[3] for item in fitted}) == 64, "locks")
    actor_n = sum(a["n"] for a in records["training.csv.gz"])
    require(actor_n == 23592960, "training count")
    for name in ("training.csv.gz", "locks.csv", "frequencies.csv.gz", "candidates.csv.gz"):
        table(out/name, records[name])
    mark("locked")

    from .evaluate import emit, MODES
    from .analysis import analyse
    require(list(MODES) == cfg["modes"], "modes")
    test = list(product(cfg["target"], cfg["prices"]+cfg["unseen_prices"], cfg["budgets"]))
    scores, truth = [], []
    for r, (theta, model, choices, seal) in enumerate(fitted):
        require(seal == lock(theta, model, choices), "lock before")
        pol = frozen_policy(theta, test)
        log_policy(records, r, "test", pol)
        measures, expected = emit(r, test, pol, model, choices, records)
        scores.append(measures)
        truth.append(expected)
        require(seal == lock(theta, model, choices), "lock after")
    mark("enumerated")
    primary = analyse(cfg, test, np.stack(scores), np.stack(truth), [a[2] for a in fitted], records)
    sizes = {k: len(v) for k, v in records.items()}
    require(sizes == COUNTS, ("denominator", sizes))
    for name, data in records.items():
        if not (out/name).exists():
            table(out/name, data)
    mark("exported")
    worlds = len(records["frequencies.csv.gz"])*1024
    trials = 1024*sum(1+x["b"] for x in records["frequencies.csv.gz"])
    require(worlds == 7864320 and trials == 19660800, "depth count")
    dump(out/"execution_receipt.json", dict(run=cfg["run"], execution=execution, freeze=FREEZE,
         status="EXECUTED_PENDING_VERIFICATION", rows=sizes, primary=primary, actor_trials=actor_n,
         actor_queries=sum(a["voluntary"]+a["forced"]+a["second"] for a in records["training.csv.gz"]),
         actor_training_fee_units=sum(a["cost_units"] for a in records["training.csv.gz"]),
         paired_worlds=worlds, paired_terminal_feedback=trials,
         paired_queries=1024*sum(1 if x["b"] == 1 else 3 for x in records["frequencies.csv.gz"]),
         paired_fee_units=1024*sum(x["l"]*(1 if x["b"] == 1 else 3) for x in records["frequencies.csv.gz"]),
         hardware_gpu_jobs=0, llm_requests=0, human_calibration="NOT_PLANNED", clocks=clocks))
    print("primary", primary["verdict"], flush=True)


if __name__ == "__main__":
    directory = Path(sys.argv[1]).resolve()
    require(not directory.is_relative_to(Path.cwd().resolve()), "outside checkout")
    directory.mkdir(exist_ok=False, parents=True)
    try:
        run(directory)
    except Exception as error:
        dump(directory/"STOP.json", dict(status="STOPPED", reason=type(error).__name__))
        raise
