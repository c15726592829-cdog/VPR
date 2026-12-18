"""Frozen synthetic COMPARISON01 run. Requires a clean execution commit."""
import os
import sys
import json
import hashlib
from pathlib import Path
import platform
import time

START = time.perf_counter()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from ..GEOMETRY_E002_POLICY01.run import git, table, dump
from ..GEOMETRY_E002_POLICY01.train import fingerprint
from ..GEOMETRY_E002_POLICY01.actor import require
from .system import MODES, cells, policy, draw, holdout, empirical, score, calibration
from .learning import warm, learn
from .analysis import analyse

BASE = "c5534f8f53aa4a260f328d7614f5271625b523ac"
DIRECTION = "2fc4d30b5878271046f59d7476778b3201ef24e3"
FREEZE = "00ead37e92bc6b9d7dcba88bd5b584c5b0c0af15"
PREFIX = "research/S3_parameter_realizability/GEOMETRY_E002_COMPARISON01/"
COUNTS = {"warm.csv.gz": 8192, "training.csv.gz": 73728, "locks.csv": 64, "gates.csv": 256,
          "summary.csv": 27, "contrasts.csv": 33, "paired.csv": 2112, "item_risk.csv.gz": 84480,
          "strata.csv": 154}


def source():
    lineage = [BASE, DIRECTION, FREEZE, git("rev-parse","HEAD").decode().strip()]
    for before, after in zip(lineage, lineage[1:]):
        require(git("rev-parse",after+"^").decode().strip() == before, "lineage")
    names = [PREFIX+x for x in ("PROTOCOL.md", "design.json")]
    require(not git("status","--porcelain") and not git("diff","--name-only",FREEZE,"HEAD","--",*names),
            "dirty execution or protocol change")
    files = {name:git("show",FREEZE+":"+name) for name in names}
    cfg = json.loads(files[names[1]])
    require(cfg["modes"] == list(MODES) and len(set(cfg["source"]+cfg["calibration"]+cfg["target"])) == 60
            and cfg["direction"] == DIRECTION and cfg["base"] == BASE and cfg["reps"] == 64, "config")
    changed = git("diff","--name-only",FREEZE,"HEAD").decode().splitlines()
    require(all(f.startswith(PREFIX) or f in [".gitattributes","tests/test_e002_comparison.py"] for f in changed), "scope")
    return cfg, dict(lineage=lineage, protocol_sha256={k:hashlib.sha256(v).hexdigest()
                         for k,v in files.items()}, python=platform.python_version(), numpy=np.__version__,
                         os=platform.system(), arch=platform.machine(), cpu=platform.processor(), threads=1)


def execute(folder):
    cfg, meta = source()
    dump(folder/"provenance.json", meta)
    checkpoints, counts, gates, models, histories, locks = {}, [], [], [], [], []
    tables = {"warm.csv.gz": [], "training.csv.gz": [], "gates.csv": [], "locks.csv": locks}
    fit, cal = [cells(cfg, split) for split in ("source","calibration")]

    def mark(phase):
        cpu = time.process_time()
        elapsed = time.perf_counter()-START
        size = sum(p.stat().st_size for p in folder.iterdir())
        require(cpu < 1500 and size < 2**28, "resource stop")
        checkpoints[phase] = dict(cpu=cpu, wall=elapsed, bytes=size)
        print(phase, round(cpu, 4), round(elapsed, 4), size, flush=True)

    for r in range(cfg["reps"]):
        t, warm_log, identity = warm(cfg, fit, r)
        tables["warm.csv.gz"].extend(warm_log)
        source_data, identity["fit"] = draw(fit, cfg, r, cfg["fit"])
        trace, (t0,t1) = learn(t, empirical(fit, source_data), cfg, r)
        tables["training.csv.gz"].extend(trace)
        history = [y[None] for y in t0]+t1
        cal_data, identity["calibration"] = draw(cal, cfg, r, cfg["cal"])
        counts.append([source_data, cal_data])
        gate = calibration(policy(t, cal)[0], cal, cal_data, cfg["contrasts"])
        tables["gates.csv"].extend(dict(rep=r,pair=k,**v) for k,v in gate.items())
        gates.append(gate)
        for y in history+t:
            y.flags.writeable = False
        histories.append(history)
        models.append(t)
        locks.append(dict(**identity, first=fingerprint(t1), final=fingerprint(t)))
        if (r+1)%8 == 0:
            mark(f"trained-{r+1}")
    for name, seq in tables.items():
        table(folder/name, seq)
    np.savez_compressed(folder/"feedback.npz", counts=np.asarray(counts, dtype="<i4"))
    packed = {key+str(k):np.stack([t[k] for t in series]) for key, series in
              [("snapshot", histories), ("final", models)] for k in range(len(series[0]))}
    np.savez_compressed(folder/"synthetic_actors.npz", **packed)
    mark("locked")
    grids, results = {}, {}
    for split in ("main","price","weak"):
        x = cells(cfg, split)
        grids[split] = x
        truth = holdout(x, cfg["laws"][split])
        rows = []
        for r,t in enumerate(models):
            require(fingerprint(t) == locks[r]["final"], "lock")
            rows.append(score(policy(t,x)[0], truth))
        results[split] = np.stack(rows)
        np.savez_compressed(folder/(split+".npz"), cells=x, outcomes=results[split])
    mark("enumerated")
    verdict, analysis = analyse(cfg, results, grids, gates)
    for name, seq in analysis.items():
        table(folder/name, seq)
    tables.update(analysis)
    actual = {name:len(t) for name,t in tables.items()}
    require(actual == COUNTS, "row counts "+str(actual))
    tally = {k:int(sum(s[k] for s in tables["warm.csv.gz"])) for k in
             ("n","wins","cost_units","voluntary","forced","second")}
    worlds = int(np.sum(counts))
    require(tally["n"] == 5898240 and worlds == 7864320, "feedback")
    digest = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}
    mark("exported")
    dump(folder/"receipt.json", dict(run=cfg["run"], execution=meta["lineage"][-1], verdict=verdict,
        status="EXECUTED_PENDING_VERIFICATION", sha256=digest, clocks=checkpoints, rows=actual,
        warm=tally, paired_worlds=worlds, terminal_labels=worlds*5, simulator_queries=worlds*2,
        per_arm_updates=64*128, grid_outcomes=sum(int(np.prod(a.shape[:3])) for a in results.values()),
        gpu=0, llm=0, human_calibration="NOT_PLANNED"))
    print(json.dumps(verdict))


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    require(not dest.is_relative_to(Path.cwd().resolve()), "external destination required")
    dest.mkdir(exist_ok=False, parents=True)
    try:
        execute(dest)
    except Exception as exc:
        dump(dest/"STOP.json", dict(status="STOPPED", error=type(exc).__name__))
        raise
