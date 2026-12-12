#!/usr/bin/env python3
"""Independently reconstruct the registered primary bootstrap interval endpoints."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


NAMES = (
    "H3_1_free_B_correctness",
    "H3_1_free_minus_equal_B_cost",
    "H3_2_local_A_chi_B_cost_rank_correlation",
    "H3_3_equal_B_cost_d64_minus_d16",
)


def basic(z, label, cost):
    p = label.mean()
    f = np.where(label, (cost[label].mean() if p else 0.)-cost, 0.)
    f -= f.mean(axis=1,keepdims=True)
    return z, label, f, p


def predict(batch,v):
    if v is None:
        return None,None
    score,correct,response,p = batch
    tangent = score[:,:,:len(v)] @ v
    return float((correct*tangent).mean()), float((response*tangent).mean()/p) if p else None


def paired_effects(a,b,mathlib):
    A = basic(*a)
    B = basic(*b)
    models = [mathlib.one_constraint(A,d,equal)[0] for d,equal in ((64,False),(64,True),(16,True))]
    free, equal64, equal16 = [predict(B,v) for v in models]
    pairs=[]
    for j in range(12):
        a_j = basic(*(field[j:j+1] for field in a))
        b_j = basic(*(field[j:j+1] for field in b))
        v, energy, _ = mathlib.one_constraint(a_j,16,True)
        response_energy = np.mean(a_j[2]**2)
        if energy is not None and response_energy > 0 and b_j[3] > 0:
            pairs.append((energy/response_energy,predict(b_j,v)[1]))
    return (free[0],mathlib.delta(free[1],equal64[1]),mathlib.spearman(pairs),
            mathlib.delta(equal64[1],equal16[1]))


def resample(arrays, rng, cells):
    if cells is None:
        indices=rng.integers(0,32,size=(12,32))
    else:
        indices=np.empty((12,32),dtype=int)
        for prefix,groups in enumerate(cells):
            for positions in groups:
                indices[prefix,positions]=rng.choice(positions,size=len(positions))
    return tuple(field[np.arange(12)[:,None],indices] for field in arrays)


def interval_check(reps, published, coverage):
    values=np.array([value for value in reps if value is not None and math.isfinite(value)])
    observed=published["interval"]
    if len(values)!=published["valid_replicates"] or published["requested_replicates"]!=2000:
        raise ValueError("Bootstrap denominator mismatch")
    if len(values)<1800:
        if observed is not None:
            raise ValueError("Bootstrap interval missingness mismatch")
        return {"valid":len(values),"interval":None,"max_abs_endpoint_difference":None}
    lower=(1-coverage)/2
    result=np.quantile(values,[lower,1-lower])
    error=np.max(np.abs(result-np.asarray(observed)))
    if not np.allclose(result,observed,rtol=1e-7,atol=1e-8):
        raise ValueError(f"Bootstrap interval endpoint mismatch ({float(error):.8g})")
    return {"valid":len(values),"interval":result.tolist(),"max_abs_endpoint_difference":float(error)}


def run(evidence, output):
    dependency=evidence/"audit-geometry-moments.py"
    spec=importlib.util.spec_from_file_location("independent_moments",dependency)
    lib=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    data=evidence/"labeled_score_dataset.json"
    meta=evidence/"formal_analysis.json"
    raw=json.loads(data.read_bytes())
    analysis=json.loads(meta.read_bytes())
    coordinate=sorted((r for r in raw if r["batch"]=="A"),key=lambda r:(r["prefix_id"],r["rollout_index"]))
    devices=np.asarray([r["device_sha256"] for r in coordinate]).reshape(12,32)
    devices_cells=[[np.flatnonzero(row==key) for key in sorted(set(row))] for row in devices]
    result={}
    for name, label, cells in (("V0_primary","V0",None),("V1_sensitivity","V1",None),
                                ("V0_device_stratified","V0",devices_cells)):
        a,b=[lib.unpack(raw,label,batch) for batch in "AB"]
        samples={key:[] for key in NAMES}
        for i in range(2000):
            left,right=[resample(batch,np.random.default_rng(np.random.SeedSequence([20261211,i,j])),cells)
                        for j,batch in enumerate((a,b))]
            for key,value in zip(NAMES,paired_effects(left,right,lib),strict=True):
                samples[key].append(value)
        intervals={}
        for key, values in samples.items():
            intervals[key]={
                "nominal_98_75":interval_check(values,analysis[name]["stratified_primary_intervals"][key],.9875),
                "nominal_95":interval_check(values,analysis[name]["marginal_95_intervals"][key],.95),
            }
        result[name]=intervals
        print(name,"2000 repetitions and 8 intervals independently reproduced",flush=True)
    entry={"status":"PASS", "scope":"four registered primary estimates in three bootstrap analyses",
           "seed":20261211,"replicates":6000,"intervals":24,"data_sha256":hashlib.sha256(data.read_bytes()).hexdigest(),
           "analysis_sha256":hashlib.sha256(meta.read_bytes()).hexdigest(),"absolute_tolerance":1e-8,
           "relative_tolerance":1e-7,"comparisons":result}
    output.write_text(json.dumps(entry,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    run(args.evidence,args.output)
