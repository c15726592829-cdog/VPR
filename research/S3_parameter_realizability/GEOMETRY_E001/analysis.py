"""Registered A/B scientific contrasts. Real inputs require a separate stage permit."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import digest_file,read,require,write
from .access import DESIGN, permit
from .coordinates import coordinates
from .geometry import MODES, evaluate, fit, fixed_moments, retained_span_error, spectrum, stratified_bootstrap_indices


@dataclass(frozen=True)
class Batch:
    score: np.ndarray
    reward: np.ndarray
    cost: np.ndarray
    truncated: np.ndarray

    def resample(self, indices):
        p=np.arange(len(indices))[:,None]
        return Batch(self.score[p,indices],self.reward[p,indices],self.cost[p,indices],self.truncated[p,indices])

    def moments(self, *, center=False):
        groups,G=self.reward.shape
        return fixed_moments(np.repeat(np.arange(groups),G),self.score.reshape(groups*G,-1),
                             self.reward.ravel(),self.cost.ravel(),group_count=groups,center_score=center)

    def local(self, i):
        return Batch(self.score[i:i+1],self.reward[i:i+1],self.cost[i:i+1],self.truncated[i:i+1])


def batches(rows,G,label):
    indexed={}
    for r in rows:
        k=(r["prefix_id"],r["batch"],r["rollout_index"])
        require(k not in indexed,"DUPLICATE_DATASET_PATH")
        require(type(r[label]) is bool and type(r["cost_tokens"]) is int and 1<=r["cost_tokens"]<=1024
                and r["stop"] in ("eos","length") and (r["stop"]!="length" or r["cost_tokens"]==1024)
                and len(r["score"])==64 and np.isfinite(r["score"]).all(),"INVALID_LABEL_COST_OR_SCORE")
        indexed[k]=r
    require(indexed.keys()=={(c.prefix,c.batch,c.index) for c in coordinates(G)},"EXACT_A_B_PATH_INVENTORY_REQUIRED")
    out=[]
    for tag in ("A","B"):
        table=[[indexed[(f"X{x:02}",tag,i)] for i in range(G)] for x in range(12)]
        def array(key):
            return np.asarray([[r[key] for r in group] for group in table])
        out.append(Batch(array("score"),array(label),array("cost_tokens"),array("stop")=="length"))
    return out


def rank(values):
    order=np.argsort(values,kind="stable")
    sorted_v=values[order]
    bounds=np.r_[0,np.flatnonzero(sorted_v[1:]!=sorted_v[:-1])+1,len(values)]
    ranked=np.zeros(len(values))
    for a,b in zip(bounds[:-1],bounds[1:],strict=True):
        ranked[order[a:b]]=(a+b-1)/2.
    return ranked


def value(result, b, field):
    p=result["solution"]
    return evaluate(b,p.direction)[field] if p is not None else None


def difference(left,right):
    return left-right if left is not None and right is not None else None


def primary(a_data,b_data,min_coverage):
    a,b=a_data.moments(),b_data.moments()
    free=fit(a,64,"free")
    eq64=fit(a,64,"mixture_equal")
    eq16=fit(a,16,"mixture_equal")
    cost="cost_improvement_derivative"
    v64=value(eq64,b,cost)
    estimate={
        "H3_1_free_B_correctness":value(free,b,"correctness_derivative"),
        "H3_1_free_minus_equal_B_cost":difference(value(free,b,cost),v64),
        "H3_2_local_A_chi_B_cost_rank_correlation":None,
        "H3_3_equal_B_cost_d64_minus_d16":difference(v64,value(eq16,b,cost)),
    }
    local=[]
    for i in range(len(a_data.reward)):
        ai,bi=a_data.local(i).moments(),b_data.local(i).moments()
        x=fit(ai,16,"mixture_equal")
        future=value(x,bi,cost)
        local.append({"prefix_id":f"X{i:02}","A_chi":x["chi"],"B_local_derivative":future,
                      "A_p":ai.p,"B_p":bi.p,"A_status":x["status"]})
    paired=[(f["A_chi"],f["B_local_derivative"]) for f in local
            if f["A_chi"] is not None and f["B_local_derivative"] is not None]
    if len(paired)>=min_coverage:
        x,y=map(rank,np.asarray(paired).T)
        if x.std()>0 and y.std()>0:
            estimate["H3_2_local_A_chi_B_cost_rank_correlation"]=float(np.corrcoef(x,y)[0,1])
    return estimate,{"H3_2_common_prefixes":len(paired),"H3_2_local":local}


def quantile_ci(values,expected,confidence,min_fraction):
    finite=[v for v in values if v is not None and np.isfinite(v)]
    if len(finite)<expected*min_fraction:
        return {"interval":None,"valid_replicates":len(finite),"requested_replicates":expected}
    tail=(1-confidence)/2
    return {"interval":np.quantile(finite,[tail,1-tail]).tolist(),"valid_replicates":len(finite),
            "requested_replicates":expected}


def bootstrap(a,b,stats):
    estimate,details=primary(a,b,stats["h3_2_min_common_prefixes"])
    G=a.reward.shape[1]
    rep=stats["bootstrap_reps"]
    draws={key:[] for key in estimate}
    for i in range(rep):
        ra=np.random.default_rng(np.random.SeedSequence((20261211,i,0)))
        rb=np.random.default_rng(np.random.SeedSequence((20261211,i,1)))
        simulation,_=primary(a.resample(stratified_bootstrap_indices(G,ra)),
                             b.resample(stratified_bootstrap_indices(G,rb)),stats["h3_2_min_common_prefixes"])
        for k,v in simulation.items():
            draws[k].append(v)
    simultaneous=1-stats["alpha"]/stats["primary_family_size"]
    return {"estimate":estimate,"details":details,"simultaneous_confidence":simultaneous,
            "stratified_primary_intervals":{k:quantile_ci(v,rep,simultaneous,stats["min_valid_bootstrap_fraction"])
                                          for k,v in draws.items()},
            "marginal_95_intervals":{k:quantile_ci(v,rep,.95,stats["min_valid_bootstrap_fraction"]) for k,v in draws.items()}}


def describe(batch, moments):
    p=moments.p
    return {"p":p,"mu_plus":moments.mu,"V":moments.V,"uncentered_energy":moments.uncentered_energy,
            "between_prefix_energy":moments.between_prefix_energy,
            "equal_question_cost":float(np.mean(moments.prefix_success_cost))
            if all(m is not None for m in moments.prefix_success_cost) else None,
            "p_by_prefix":moments.p_prefix.tolist(),"mean_success_cost_by_prefix":moments.prefix_success_cost,
            "variance_success_cost_by_prefix":moments.prefix_success_variance,
            "success_count_by_prefix":batch.reward.sum(axis=1).tolist(),
            "planned_paths_by_prefix":batch.reward.shape[1],"truncated_count_by_prefix":batch.truncated.sum(axis=1).tolist(),
            "score_conditional_means":moments.score_means.tolist(),
            "score_conditional_component_se":moments.score_component_se.tolist(),
            "F":moments.F.tolist(),"b":moments.b.tolist() if p>0 else None,"g":moments.g.tolist(),
            "g_by_prefix":moments.g_prefix.tolist()}


def tables(a_data,b_data,stats):
    results={}
    for center in (False,True):
        a,b=a_data.moments(center=center),b_data.moments(center=center)
        cases=[]
        for d in stats["dimensions"]:
            for mode in MODES:
                for damping in stats["trace_ridge_multipliers"]:
                    x=fit(a,d,mode,trace_multiplier=damping)
                    got=x.pop("solution")
                    row={"dimension":d,"constraint":mode,"trace_multiplier":damping,**x}
                    if got is not None:
                        row.update(direction=got.direction.tolist(),A_L_repr=got.L_repr,A_L_constraint=got.L_constraint,
                                   A_V_safe=got.V_safe,A_metric_balance=got.L_metric_balance,
                                   A_fisher_energy=got.fisher_energy,A_regularized_energy=got.regularized_energy,
                                   A_alignment=got.alignment,A_kkt=got.kkt,
                                   B=evaluate(b,got.direction),A=evaluate(a,got.direction))
                    cases.append(row)
        results["centered_score" if center else "raw_score"]={
            "A":describe(a_data,a),"B":describe(b_data,b),
            "spectra":{str(d):{"A":spectrum(a,d),"B":spectrum(b,d)} for d in stats["dimensions"]},
            "A_retained_span_residuals":{f"{d}_{D}":retained_span_error(a,d,D) for d,D in ((16,32),(32,64),(16,64))},
            "fitted_and_out_of_sample":cases}
    return results


def analyze(args):
    approval,_=permit(args.approval,"FORMAL_FISHER_AND_H3",args.execution_commit)
    G=approval["approved_G"]
    require(G==32,"G_EXPANSION_REQUIRES_ITS_OWN_EXECUTION_PROTOCOL")
    score=read(args.score_receipt)
    label=read(args.label_receipt)
    require(score["status"]==label["status"]=="PASS" and score["stage"]=="PRODUCTION_SCORE"
            and label["stage"]=="DUAL_LABELS" and score["execution_commit"]==label["execution_commit"]==args.execution_commit
            and score["approved_G"]==label["approved_G"]==G
            and label["score_receipt_sha256"]==digest_file(args.score_receipt)
            and label["labeled_dataset_sha256"]==digest_file(args.labeled_dataset),"UNVERIFIED_SCORE_OR_LABEL_DATASET")
    rows=read(args.labeled_dataset)
    settings=read(DESIGN)["stats"]
    a,b=batches(rows,G,"V0")
    v1a,v1b=batches(rows,G,"V1")
    out={"status":"ANALYSIS_EXECUTED_PENDING_REVIEW","human":"PENDING","finding_scope":"AUTOMATIC_EXPLORATORY",
         "G":G,"V0_primary":bootstrap(a,b,settings),"V0_geometry":tables(a,b,settings),
         "V1_summary":tables(v1a,v1b,settings)}
    write(args.output,out,durable=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("approval","score-receipt","label-receipt","labeled-dataset","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--execution-commit",required=True)
    analyze(p.parse_args())
