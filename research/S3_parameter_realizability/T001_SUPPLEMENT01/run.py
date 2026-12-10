"""Guarded, auditable execution of the preregistered CPU experiments."""

import argparse
import gzip
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from .exact_gate import validate_shared
from .measure import (Space, calculate_direction, context_diagnostics, fit_record,
                      m1_direction, m2_direction, projector)
from .sampling import FREEZE, ROOT, load_design, make_models, produce_pairs
from .statistics import Statistics, differences, group_summary


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",",":"), allow_nan=False,
                      default=lambda x:x.item())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                               default=lambda x:x.item())+"\n", encoding="utf-8", newline="\n")


@contextmanager
def gzip_rows(path):
    with path.open("wb") as file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0, compresslevel=3) as stream:
            yield lambda row:stream.write((encode(row)+"\n").encode("utf-8"))


def peak_rss():
    if os.name != "nt":
        import resource
        n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return n if platform.system()=="Darwin" else n*1024
    import ctypes as ct
    from ctypes import wintypes as wt
    class Counters(ct.Structure):
        _fields_ = [("cb", wt.DWORD), ("pageFaults", wt.DWORD)] + [
            (name,ct.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                          "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                          "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    data = Counters()
    data.cb = ct.sizeof(data)
    get_handle = ct.windll.kernel32.GetCurrentProcess
    get_handle.restype = ct.c_void_p
    get_rss = ct.windll.psapi.GetProcessMemoryInfo
    get_rss.argtypes = [ct.c_void_p, ct.POINTER(Counters), wt.DWORD]
    if not get_rss(get_handle(), ct.byref(data), data.cb):
        raise OSError("Could not measure peak RSS")
    return int(data.PeakWorkingSetSize)


def guard(start, out, limits):
    values = {"elapsed_seconds":time.monotonic()-start,"peak_rss_bytes":peak_rss(),
              "file_bytes":sum(p.stat().st_size for p in out.iterdir() if p.is_file())}
    for key, limit in (("elapsed_seconds","max_wall_seconds_each"),("peak_rss_bytes","max_peak_rss_bytes_each"),
                       ("file_bytes","max_output_bytes_each")):
        if values[key] >= limits[limit]:
            raise RuntimeError(f"CPU experiment resource cap reached: {key}: {values[key]}")
    return values


def exact_records(which, space, design, directions, archive, d):
    truth = space.context(tuple(m.q for m in space.models))
    fit = projector(design)
    result = {}
    for method in directions:
        if which=="M1":
            v, projection, kind, g = m1_direction(truth,method,design,fit,space.reward,space.cost)
        else:
            v, projection, kind, g = m2_direction(truth,method,design,fit)
        record = fit_record(projection,truth,g,kind,design["thresholds"]["positive_effect_abs"])
        result[method] = {"direction":v.tolist(),"fit":record,"p":truth.raw.p,
                          "mu":truth.raw.mu,"V":truth.raw.V}
        if record:
            if which=="M1" and method.startswith(("raw_", "center_")):
                name = "nondecreasing" if method.endswith("one_sided") else method.split("_")[-1]
                e = archive["nested"][d-1]["methods"][name]["V_safe"]
                np.testing.assert_allclose(record["V_safe"],e,atol=design["thresholds"]["energy_identity_abs"],rtol=0)
            if which=="M2" and method!="free":
                e = archive["multi_prefix"]["methods"][method]["V_safe"]
                np.testing.assert_allclose(record["V_safe"],e,atol=design["thresholds"]["energy_identity_abs"],rtol=0)
    return truth,result


def experiment(which, out):
    started = time.monotonic()
    design, old = load_design()
    assert design["authorization"][which]=="PI_APPROVED_CPU_ONLY"
    out.mkdir(parents=True, exist_ok=False)
    limits = design["resources"]
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
    count = 0
    cases = 0
    try:
        archive = json.loads((ROOT/"validation/RQ03_T001/numerical_results.json").read_bytes())
        if which=="M2":
            save(out/"exact_gate.json",validate_shared(old,archive,design["thresholds"]["independent_abs"]))
            print("PASS deterministic M2 independent exact gate",flush=True)
        models, nu = make_models(which,old)
        methods = design[which]["methods"]
        dims = design["M1"]["dimensions"] if which=="M1" else [models[0].feature.shape[1]]
        spaces = {d:Space.create((models[0].subset(d),) if which=="M1" else models,nu) for d in dims}
        exact = {d:exact_records(which,space,design,methods,archive,d) for d,space in spaces.items()}
        save(out/"exact_optima.json",{d:row for d,(_,row) in exact.items()})
        pairs, provenance = produce_pairs(which,design,old,models)
        stats = Statistics()
        fit = projector(design)
        population_profiles = {d:context_diagnostics(truth,design,which=="M2") for d,(truth,_) in exact.items()}
        with gzip_rows(out/"draws.jsonl.gz") as draws, gzip_rows(out/"directions.jsonl.gz") as write:
            for pair in pairs:
                guard(started,out,limits)
                if pair.index==0:
                    print(f"{which}: G={pair.G}, starting registered cell",flush=True)
                draws(pair.entry())
                qa,qb = (tuple(row/pair.G for row in side) for side in (pair.A,pair.B))
                for d,space in spaces.items():
                    cases += 1
                    truth, records = exact[d]
                    A, B = space.context(qa), space.context(qb)
                    profiles = {"A": context_diagnostics(A,design,which=="M2"),
                                "B":context_diagnostics(B,design,which=="M2"),
                                "pop":population_profiles[d]}
                    evaluated = {}
                    for method in methods:
                        row = calculate_direction(space,(A,B,truth),method,design,fit,which,method)
                        evaluated[method] = row
                        stats.add(pair.G,d,method,pair.index,row,profiles,which)
                        count += 1
                    write({"G":pair.G,"pair":pair.index,"d":d,"profiles":profiles,"methods":evaluated})
        exact_count = design[which]
        assert len(pairs)==exact_count.get("expected_mother_pairs",exact_count.get("expected_pairs"))
        assert count==exact_count["expected_directions"]
        if which=="M1":
            assert cases==exact_count["expected_dim_pairs"]
            for method in ("raw_free","raw_equal","raw_one_sided"):
                sequence = [exact[d][1][method]["fit"]["V_safe"] for d in dims]
                assert min(np.diff(sequence))>=-design["thresholds"]["energy_identity_abs"]
        results = {"experiment":which,"protocol_commit":FREEZE,"sampling":provenance,
                   "mother_pairs":len(pairs),"case_pairs":cases,"directions":count,
                   "cell_metrics":group_summary(stats),"paired_differences":differences(stats,which,design)}
        save(out/"statistics.json",results)
        budget = guard(started,out,limits)
        print(f"{which} complete: {len(pairs)} mother pairs, {cases} case pairs, {count} directions",flush=True)
        status = "COMPLETE"
    except Exception as exc:
        status = "FAILED"
        save(out/"execution.json",{"status":status,"experiment":which,"exception":str(exc),
                                   "count_before_failure":count,"elapsed_seconds":time.monotonic()-started,
                                   "peak_rss_bytes":peak_rss()})
        raise
    save(out/"execution.json",{"status":status,"experiment":which,"start_utc":started_utc,
                               "protocol_commit":FREEZE,"python":platform.python_version(),
                               "numpy":np.__version__,"platform":platform.system(),"limits":limits,
                               "resources":budget,"counts":{"pairs":len(pairs),"cases":cases,"directions":count},
                               "GPU_requests":0,"LLM_requests":0,"training":0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("M1","M2"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if any(os.getenv(name)!="1" for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")):
        raise RuntimeError("Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 before Python starts")
    experiment(args.experiment,args.output)


if __name__=="__main__":
    main()
