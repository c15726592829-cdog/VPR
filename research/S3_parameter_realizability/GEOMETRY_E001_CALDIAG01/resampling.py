"""Replay the original bootstrap, adding support masks without altering the original fit."""
from collections import Counter
import numpy as np
from common import GEO, read, save, require, batches_with_data
from research.S3_parameter_realizability.GEOMETRY_E001.analysis import (
    primary, diagnostic_summary, stratified_bootstrap_indices, quantile_ci)


def masks(details):
    rows = details["secondary"]["H3_2_local"]
    main = [r["A_chi"] is not None and r["B_local_derivative"] is not None for r in rows]
    shared = [all(r[k] is not None for k in ("A_chi","P_raw_A","P_KL_A","B_raw_cost","B_KL_cost"))
              for r in rows]
    return tuple("".join("1" if ok else "0" for ok in mask) for mask in [main, shared])


def summarize(series, baseline):
    return dict(point=baseline, histogram=Counter(s.count("1") for s in series),
                patterns=Counter(series), changed=sum(s!=baseline for s in series),
                below_eight=sum(s.count("1") < 8 for s in series),
                included={f"X{i:02}":sum(s[i]=="1" for s in series) for i in range(12)})


def replay(a, b, ref, stats, stratified):
    threshold = stats["h3_2_min_common_prefixes"]
    delta = stats["secondary_local_kl_delta_nats"]
    reps = stats["bootstrap_reps"]
    estimates, base = primary(a,b,threshold,delta=delta)
    require(estimates == ref["estimate"], "ARCHIVED_ESTIMATE")
    draws, traces, support = {k:[] for k in estimates}, [], []
    for i in range(reps):
        def resample(data, role):
            rng = np.random.default_rng(np.random.SeedSequence((20261211,i,role)))
            idx = stratified_bootstrap_indices(32,rng,device=data.device if stratified else None)
            return data.resample(idx)
        point, items = primary(resample(a,0),resample(b,1),threshold,delta=delta)
        for name in draws:
            draws[name].append(point[name])
        traces.append(items["fit_diagnostics"])
        support.append(masks(items))
        if (i+1)%500==0:
            print("replicates", i+1, flush=True)
    diag = diagnostic_summary(base["fit_diagnostics"],traces)
    require(diag == ref["nonregular_diagnostics"], "NONREGULAR_COUNTS")
    checks = {}
    for key,level in [("stratified_primary_intervals",1-stats["alpha"]/stats["primary_family_size"]),
                      ("marginal_95_intervals",0.95)]:
        result = {k:quantile_ci(v,reps,level,stats["min_valid_bootstrap_fraction"]) for k,v in draws.items()}
        require(result == ref[key], "ORIGINAL_INTERVALS")
        checks[key] = result
    name = "H3_2_local_A_chi_B_cost_rank_correlation"
    main, complete = zip(*support)
    valid = sum(v is not None and np.isfinite(v) for v in draws[name])
    return dict(replicates=reps, original_estimates=estimates, original_intervals=checks,
                nonregular_exact=True, diagnostics=diag,
                main=summarize(main,masks(base)[0]), both_scales=summarize(complete,masks(base)[1]),
                rank_association_valid=valid, invalid_with_enough_support=sum(
                    v is None and s.count("1")>=threshold for s,v in zip(main,draws[name]))), support


if __name__=="__main__":
    pairs, archive = batches_with_data()
    out, sets = {}, {}
    settings = read(GEO/"design.json")["stats"]
    for view,label,device in [("V0_primary","V0",False),("V1_sensitivity","V1",False),
                              ("V0_device_stratified","V0",True)]:
        print(view, flush=True)
        out[view], sets[label+str(device)] = replay(*pairs[label],archive[view],settings,device)
    shared = {}
    for i,name in enumerate(["primary","both_scales"]):
        joint = ["".join("1" if x==y=="1" else "0" for x,y in zip(a[i],b[i]))
                 for a,b in zip(sets["V0False"],sets["V1False"])]
        baseline = "".join("1" if x==y=="1" else "0" for x,y in zip(*(
            out[k]["main" if i==0 else name]["point"] for k in ("V0_primary","V1_sensitivity"))))
        shared[name] = summarize(joint,baseline)
    save("bootstrap_audit.json",dict(status="PASS", views=out, V0_V1_intersection=shared,
                                    mask_order="X00 through X11", nominal_per_comparison=.9875,
                                    target_family=.95, post_hoc=True))
