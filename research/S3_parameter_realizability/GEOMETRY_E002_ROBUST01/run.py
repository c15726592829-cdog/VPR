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
from .estimation import draw_counts, train
from .control import proposals, select, deploy, MODES

FREEZE = "715fda3848ea8626abb383d72e86bdb66297e216"
BASE = "3a4f324f342cc21b38b45b376be64c28e032c94e"
SRC = "research/S3_parameter_realizability/GEOMETRY_E002_ROBUST01/"
COUNTS = {"training.csv.gz": 32768, "locks.csv": 64, "routes.csv.gz": 232960,
          "frequencies.csv.gz": 15360, "candidates.csv.gz": 16832, "local.csv.gz": 58880,
          "test.csv.gz": 153600, "replicates.csv": 768, "summary.csv": 12,
          "risk.csv": 2880, "strata.csv": 78, "intervals.csv": 520}
LOCAL = ("index", "optimum", "gain", "gain_a", "gain_b", "saving", "saving_a", "saving_b",
         "first", "neg", "empty", "pos", "full", "both")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def lock(theta, models, choices):
    kernels, routes = models
    arrays = [x.coef for x in kernels]+[x.weights for x in routes]+[x.mass for x in kernels]
    return sha((fingerprint(theta)+fingerprint(arrays)+json.dumps(choices, sort_keys=True)).encode())


def log_local(records, rep, split, cells, info):
    for label, trial in zip(("kernel", "route"), info, strict=True):
        for (i, l, b), fields in zip(cells, trial, strict=True):
            records["local.csv.gz"].append(dict(rep=rep, split=split, estimator=label, i=i, l=l, b=b,
                                                **dict(zip(LOCAL, fields, strict=True))))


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
    require(all(p.startswith(SRC) or p in (".gitattributes", "tests/test_e002_robust.py")
                for p in changes), "ancestry")
    cfg = json.loads(git("show", FREEZE+":"+specs[1]))
    require(cfg["base"] == BASE and cfg["task"] == "VPR-S3-E002-ROBUST01", "study")
    require(len(set(cfg["source"]+cfg["calibration"]+cfg["target"])) == 60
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
        actor_rep = cfg["actor"]["previous_fit_offset"]+r
        require(actor_rep+1000 == cfg["actor"]["actor_id_start"]+r == 3000+r, "seed coordinate")
        theta, trace, identity = fit("EARLY", actor_rep, source)
        require(identity["rep"] == actor_rep and identity["final"] == fingerprint(theta), "actor identity")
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
            for half, block in enumerate(hist):
                for x, counts in zip(cells, block, strict=True):
                    records["frequencies.csv.gz"].append(dict(rep=r, split=split, half=half,
                        i=x[0], l=x[1], b=x[2], **{f"n{j}": n for j, n in enumerate(counts.ravel())}))
            parts.append((hist, pol))
        models = train(source, parts[0][1], parts[0][0])
        pending = proposals(cal, parts[1][1], models)
        log_local(records, r, "cal", cal, pending[-1])
        choices, candidates = select(cal, parts[1][0].sum(0), pending)
        records["candidates.csv.gz"].extend(dict(rep=r, **row) for row in candidates)
        seal = lock(theta, models, choices)
        records["locks.csv"].append(dict(identity, rep=r, actor_id=3000+r, **hashes, **choices, seal=seal))
        fitted.append((theta, models, choices, seal))
        if (r+1) % 8 == 0:
            mark(f"trained-{r+1}")
    require(len({item[3] for item in fitted}) == 64, "locks")
    actor_n = sum(a["n"] for a in records["training.csv.gz"])
    require(actor_n == 23592960, "training count")
    for name in ("training.csv.gz", "locks.csv", "frequencies.csv.gz", "candidates.csv.gz"):
        table(out/name, records[name])
    mark("locked")

    from ..GEOMETRY_E002_CONSTRAINED01.evaluate import answers, score, MEASURES
    from .analysis import analyse
    require(list(MODES) == cfg["modes"], "modes")
    test = list(product(cfg["target"], cfg["prices"]+cfg["unseen_prices"], cfg["budgets"]))
    scores, actions = [], []
    for r, (theta, models, choices, seal) in enumerate(fitted):
        require(seal == lock(theta, models, choices), "lock before")
        pol = frozen_policy(theta, test)
        log_policy(records, r, "test", pol)
        plan = proposals(test, pol, models)
        log_local(records, r, "test", test, plan[-1])
        action = deploy(test, plan, choices)
        require(seal == lock(theta, models, choices), "lock after")
        truth = answers(test, pol)
        outcomes = np.stack([score(test, truth, a) for a in action])
        scores.append(outcomes)
        actions.append(action)
        for k, (i, l, b) in enumerate(test):
            for m, mode in enumerate(MODES):
                _, neg, empty, pos = action[m, k]
                records["test.csv.gz"].append(dict(rep=r, i=i, l=l, b=b, mode=mode, q_neg=neg,
                    q_empty=empty, q_pos=pos, **dict(zip(MEASURES, outcomes[m, k], strict=True))))
    mark("enumerated")
    primary = analyse(test, np.stack(scores), np.stack(actions), [a[2] for a in fitted], records)
    sizes = {k: len(v) for k, v in records.items()}
    require(sizes == COUNTS, ("denominator", sizes))
    for name, data in records.items():
        if not (out/name).exists():
            table(out/name, data)
    mark("exported")
    worlds = len(records["frequencies.csv.gz"])*512
    trials = 512*sum(1+x["b"] for x in records["frequencies.csv.gz"])
    require(worlds == 7864320 and trials == 19660800, "depth count")
    dump(out/"execution_receipt.json", dict(run=cfg["run"], execution=execution, freeze=FREEZE,
         status="EXECUTED_PENDING_VERIFICATION", rows=sizes, primary=primary, actor_trials=actor_n,
         actor_queries=sum(a["voluntary"]+a["forced"]+a["second"] for a in records["training.csv.gz"]),
         actor_training_fee_units=sum(a["cost_units"] for a in records["training.csv.gz"]),
         paired_worlds=worlds, paired_terminal_feedback=trials,
         paired_queries=512*sum(1 if x["b"] == 1 else 3 for x in records["frequencies.csv.gz"]),
         paired_fee_units=512*sum(x["l"]*(1 if x["b"] == 1 else 3) for x in records["frequencies.csv.gz"]),
         hardware_gpu_jobs=0, llm_requests=0, human_calibration="NOT_PLANNED", clocks=clocks))
    print("primary", primary["overall"], flush=True)


if __name__ == "__main__":
    directory = Path(sys.argv[1]).resolve()
    require(not directory.is_relative_to(Path.cwd().resolve()), "outside checkout")
    directory.mkdir(exist_ok=False, parents=True)
    try:
        run(directory)
    except Exception as error:
        dump(directory/"STOP.json", dict(status="STOPPED", reason=type(error).__name__))
        raise
