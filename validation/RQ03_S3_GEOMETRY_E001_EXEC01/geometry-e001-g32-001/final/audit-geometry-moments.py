#!/usr/bin/env python3
"""Recompute the G32 Fisher moments and H3 point estimates independently on CPU."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ABS = 1e-9
REL = 1e-7
FIELDS = ("correctness_derivative", "cost_improvement_derivative", "local_KL_quadratic")


class Audit:
    def __init__(self):
        self.maxima = {}
        self.counts = {}

    def check(self, name, expected, actual):
        if expected is None or actual is None:
            if expected is not None or actual is not None:
                raise ValueError(f"Missingness differs in {name}")
            return
        x, y = np.asarray(expected, dtype="float64"), np.asarray(actual, dtype="float64")
        if x.shape != y.shape or not np.allclose(x,y,rtol=REL,atol=ABS, equal_nan=False):
            raise ValueError(f"Independent calculation differs in {name}")
        self.maxima[name] = max(self.maxima.get(name,0.),float(np.max(np.abs(x-y),initial=0.)))
        self.counts[name] = self.counts.get(name,0) + 1


def moments(z,r,c,center=False):
    if center:
        z = z-z.mean(axis=1,keepdims=True)
    p = float(r.mean())
    mu = float(c[r].mean()) if p else None
    f = np.zeros_like(c)
    if p:
        f[r] = mu - c[r]
    f -= f.mean(axis=1,keepdims=True)
    return (z,r,f,p,mu,np.mean(f*f),np.einsum("ijk,ijl->kl",z,z)/r.size,
            np.einsum("ijk,ij->k",z,f)/r.size if p else None,
            np.einsum("ijk,ij->k",z,r)/r.size)


def evaluation(m,direction):
    z,r,f,p,_,_,_,_,_ = m
    tangent = np.einsum("ijk,k->ij",z[:,:,:len(direction)],direction)
    return (float(tangent[r].sum()/r.size),
            float((f*tangent).mean()/p) if p else None,
            float((tangent*tangent).mean()/2))


def one_constraint(m,d,equal):
    z,r,f,p,*_ = m
    if p == 0:
        return None,None,0
    Z = z[:,:,:d].reshape(-1,d)/math.sqrt(r.size)
    y = f.reshape(-1)/math.sqrt(r.size)
    U,S,Vh = np.linalg.svd(Z,full_matrices=False)
    keep = S > 1e-10 * S[0]
    rank = int(keep.sum())
    transform = Vh[keep].T / S[keep]
    coefficients = U[:,keep].T @ y
    if equal:
        g = (z[:,:,:d]*r[:,:,None]).mean(axis=(0,1)) @ transform
        norm = np.linalg.norm(g)
        if norm > 1e-10:
            direction = g/norm
            coefficients -= np.dot(coefficients,direction)*direction
    return transform @ coefficients,float(coefficients @ coefficients),rank


def evaluate_fit(table,a,b,audit):
    for key,values in (("A",a),("B",b)):
        z,r,f,p,mu,V,F,beta,g = values
        target = table[key]
        for label,x,y in (("p",p,target["p"]),("mu_plus",mu,target["mu_plus"]),
                          ("V",float(V) if p else None,target["V"]),("F",F,target["F"]),
                          ("b",beta,target["b"]),("g",g,target["g"])):
            audit.check(label,x,y)
        audit.check("successful_paths",r.sum(axis=1),target["success_count_by_prefix"])
        for d, observed in table["spectra"].items():
            d=int(d)
            singular = np.linalg.svd(z[:,:,:d].reshape(-1,d)/math.sqrt(r.size),compute_uv=False)
            spectrum = singular**2
            audit.check("fisher_spectrum",spectrum,observed[key]["spectrum"])
            audit.check("fisher_rank",int(np.count_nonzero(singular>1e-10*singular[0])),observed[key]["rank"])
    for fit in table["fitted_and_out_of_sample"]:
        if "direction" not in fit:
            continue
        for tag,batch in (("A",a),("B",b)):
            for field,value in zip(FIELDS,evaluation(batch,fit["direction"]),strict=True):
                audit.check(field,value,fit[tag][field])
        if not fit["trace_multiplier"] and fit["A_V_safe"] is not None:
            energy = fit["A_V_safe"]
            audit.check("V_safe",2*evaluation(a,fit["direction"])[2],energy)
            audit.check("chi",energy/a[5] if a[5]>0 else None,fit["chi"])
            audit.check("representation_decomposition_roundoff",
                        a[5]-fit["A_L_repr"]-fit["A_L_constraint"]-energy,fit["A_metric_balance"])


def spearman(seq,minimum=8):
    if len(seq)<minimum:
        return None
    ranks=[]
    for vals in zip(*seq,strict=True):
        r=[sum(v<x for v in vals)+(sum(v==x for v in vals)-1)/2 for x in vals]
        if max(r)==min(r):
            return None
        ranks.append(r)
    return float(np.corrcoef(ranks)[0,1])


def delta(a,b):
    return a-b if a is not None and b is not None else None


def primary(batches,b,audit,target):
    a=moments(*batches[0])
    free,_,_=one_constraint(a,64,False)
    eq64,_,_=one_constraint(a,64,True)
    eq16,_,_=one_constraint(a,16,True)
    e_free = evaluation(b,free) if free is not None else (None,)*3
    e64 = evaluation(b,eq64) if eq64 is not None else (None,)*3
    e16 = evaluation(b,eq16) if eq16 is not None else (None,)*3
    paired=[]
    for n,(za,ra,ca,zb,rb,cb) in enumerate(zip(*batches[0],*batches[1],strict=True)):
        ma,mb=moments(za[None],ra[None],ca[None]),moments(zb[None],rb[None],cb[None])
        point=target["details"]["secondary"]["H3_2_local"][n]
        vec,safe,rank=one_constraint(ma,16,True)
        chi = safe/ma[5] if safe is not None and ma[5]>0 else None
        performance = evaluation(mb,vec)[1] if vec is not None else None
        if chi is not None and performance is not None:
            paired.append((chi,performance))
        audit.check("A_prefix_chi",chi,point["A_chi"])
        audit.check("B_prefix_derivative",performance,point["B_raw_cost"])
        p=ma[3]
        audit.check("P_raw_A",safe/p if rank and p else None,point["P_raw_A"])
        if safe is not None and safe>0 and rank and p:
            audit.check("P_KL_A",math.sqrt(0.02*safe)/p,point["P_KL_A"])
    return e_free,e64,e16,paired


def unpack(rows,label,tag):
    items=sorted((r for r in rows if r["batch"]==tag),key=lambda r:(r["prefix_id"],r["rollout_index"]))
    if len(items)!=384:
        raise ValueError("Missing or duplicate labels")
    z=np.asarray([r["score"] for r in items],dtype="float64").reshape(12,32,64)
    y=np.asarray([r[label] for r in items],dtype=bool).reshape(12,32)
    c=np.asarray([r["cost_tokens"] for r in items],dtype="float64").reshape(12,32)
    return z,y,c


def verify(root):
    rows=json.loads((root/"labeled_score_dataset.json").read_bytes())
    report=json.loads((root/"formal_analysis.json").read_bytes())
    jobs=(("V0","V0_primary","V0_geometry"),("V1","V1_sensitivity","V1_summary"))
    audit=Audit()
    support={}
    for label,science,geometry in jobs:
        a,b=unpack(rows,label,"A"),unpack(rows,label,"B")
        ma,mb=moments(*a),moments(*b)
        for key,center in (("raw_score",False),("centered_score",True)):
            evaluate_fit(report[geometry][key],moments(*a,center=center),moments(*b,center=center),audit)
        target=report[science]
        e_free,e64,e16,paired=primary((a,b),mb,audit,target)
        point={"H3_1_free_B_correctness":e_free[0],"H3_1_free_minus_equal_B_cost":delta(e_free[1],e64[1]),
               "H3_2_local_A_chi_B_cost_rank_correlation":spearman(paired),
               "H3_3_equal_B_cost_d64_minus_d16":delta(e64[1],e16[1])}
        for name,estimate in point.items():
            audit.check("primary_" + name,estimate,target["estimate"][name])
        support[label]=len(paired)
        audit.check("H3_2_common_prefixes",len(paired),target["details"]["H3_2_common_prefixes"])
        for d,result in target["details"]["secondary"]["H3_3_KL_matched"].items():
            if result.get("direction") is None:
                continue
            for field,v in zip(FIELDS,evaluation(mb,result["direction"]),strict=True):
                audit.check("kl_matched_"+field,v,result["B"][field])
            audit.check("registered_A_KL",0.01,evaluation(ma,result["direction"])[2])
        for intervals in (target["stratified_primary_intervals"],target["marginal_95_intervals"]):
            for interval in intervals.values():
                n=interval["valid_replicates"]
                if interval["requested_replicates"]!=2000 or not 0<=n<=2000 or (interval["interval"] is None)!=(n<1800):
                    raise ValueError("Bootstrap validity denominator mismatch")
    return {"status":"PASS_CPU_POINT_RECOMPUTATION","checks":audit.counts,"max_abs_error":audit.maxima,
            "tolerance":{"absolute":ABS,"relative":REL},"H3_2_common_prefixes":support,
            "scope":"Raw and centered F, b, g, spectra, fitted direction evaluation, point estimands and KL normalization",
            "bootstrap":"Published coverage/validity counts checked. Resamples were not independently rerun."}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    args=parser.parse_args()
    result=verify(args.archive)
    (args.archive/"independent_science_recomputation.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
