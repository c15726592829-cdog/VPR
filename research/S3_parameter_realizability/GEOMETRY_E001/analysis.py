"""Registered A/B scientific contrasts. Real inputs require a separate stage permit."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

from research.S3_parameter_realizability.REF_SAMPLER_PILOT01.pilot import digest_file,read,require,write
from .access import DESIGN, permit
from .coordinates import coordinates, fixed_shards
from .geometry import MODES, evaluate, fit, fixed_moments, retained_span_error, spectrum, stratified_bootstrap_indices
from .secondary import fit_diagnostic, kl_matched, local_prediction


@dataclass(frozen=True)
class Batch:
    score: np.ndarray
    reward: np.ndarray
    cost: np.ndarray
    truncated: np.ndarray
    device: np.ndarray | None = None

    def resample(self, indices):
        p=np.arange(len(indices))[:,None]
        return Batch(self.score[p,indices],self.reward[p,indices],self.cost[p,indices],self.truncated[p,indices],
                     self.device[p,indices] if self.device is not None else None)

    def moments(self, *, center=False):
        groups,G=self.reward.shape
        return fixed_moments(np.repeat(np.arange(groups),G),self.score.reshape(groups*G,-1),
                             self.reward.ravel(),self.cost.ravel(),group_count=groups,center_score=center)

    def local(self, i):
        return Batch(self.score[i:i+1],self.reward[i:i+1],self.cost[i:i+1],self.truncated[i:i+1],
                     self.device[i:i+1] if self.device is not None else None)


def batches(rows,G,label,device_ids=None):
    expected_device = ({(c.prefix,c.batch,c.index):dev for dev,coords in fixed_shards(G,device_ids).items()
                        for c in coords} if device_ids is not None else None)
    indexed={}
    for r in rows:
        k=(r["prefix_id"],r["batch"],r["rollout_index"])
        require(k not in indexed,"DUPLICATE_DATASET_PATH")
        require(type(r[label]) is bool and type(r["cost_tokens"]) is int and 1<=r["cost_tokens"]<=1024
                and r["stop"] in ("eos","length") and (r["stop"]!="length" or r["cost_tokens"]==1024)
                and len(r["score"])==64 and np.isfinite(r["score"]).all(),"INVALID_LABEL_COST_OR_SCORE")
        if expected_device is not None:
            require(k in expected_device and r.get("device_sha256")==expected_device[k],"INVALID_FIXED_PATH_DEVICE")
        indexed[k]=r
    require(indexed.keys()=={(c.prefix,c.batch,c.index) for c in coordinates(G)},"EXACT_A_B_PATH_INVENTORY_REQUIRED")
    out=[]
    for tag in ("A","B"):
        table=[[indexed[(f"X{x:02}",tag,i)] for i in range(G)] for x in range(12)]
        def array(key):
            return np.asarray([[r[key] for r in group] for group in table])
        out.append(Batch(array("score"),array(label),array("cost_tokens"),array("stop")=="length",
                         array("device_sha256") if expected_device is not None else None))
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


def association(pairs,min_coverage):
    if len(pairs)>=min_coverage:
        x,y=map(rank,np.asarray(pairs).T)
        if x.std()>0 and y.std()>0:
            return float(np.corrcoef(x,y)[0,1])
    return None


def primary(a_data,b_data,min_coverage,*,delta=None):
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
    local_secondary=[]
    diagnostic={}
    for i in range(len(a_data.reward)):
        ai,bi=a_data.local(i).moments(),b_data.local(i).moments()
        x=fit(ai,16,"mixture_equal")
        future=value(x,bi,cost)
        local.append({"prefix_id":f"X{i:02}","A_chi":x["chi"],"B_local_derivative":future,
                      "A_p":ai.p,"B_p":bi.p,"A_status":x["status"]})
        if delta is not None:
            local_secondary.append(local[-1]|local_prediction(ai,bi,x,future,delta))
            diagnostic[f"local_X{i:02}_equal_d16"]=fit_diagnostic(ai,bi,16,x)
    paired=[(f["A_chi"],f["B_local_derivative"]) for f in local
            if f["A_chi"] is not None and f["B_local_derivative"] is not None]
    estimate["H3_2_local_A_chi_B_cost_rank_correlation"]=association(paired,min_coverage)
    details={"H3_2_common_prefixes":len(paired),"H3_2_local":local}
    if delta is not None:
        eq={16:eq16,32:fit(a,32,"mixture_equal"),64:eq64}
        matched={d:kl_matched(a,b,x,delta) for d,x in eq.items()}
        for d,x in eq.items():
            diagnostic[f"mixture_equal_d{d}"]=fit_diagnostic(a,b,d,x)
        diagnostic["mixture_free_d64"]=fit_diagnostic(a,b,64,free)
        diagnostic["mixture_one_sided_d64"]=fit_diagnostic(a,b,64,fit(a,64,"mixture_one_sided"))
        secondary={}
        support={}
        settings=(("raw","P_raw_A","B_raw_cost"),("KL","P_KL_A","B_KL_cost"))
        common=[row for row in local_secondary if all(row[k] is not None for k in
                                                      ("A_chi","P_raw_A","B_raw_cost","P_KL_A","B_KL_cost"))]
        for name,x,y in settings:
            pairs=[(item[x],item[y]) for item in local_secondary if item[x] is not None and item[y] is not None]
            secondary[f"H3_2_{name}_association"]=association(pairs,min_coverage)
            secondary[f"H3_2_{name}_association_on_shared_support"]=association([(r[x],r[y]) for r in common],min_coverage)
            support[name]=len(pairs)
        secondary["H3_2_chi_raw_association_on_shared_support"]=association(
            [(r["A_chi"],r["B_raw_cost"]) for r in common],min_coverage)
        for hi,lo in ((32,16),(64,32),(64,16)):
            high,low=matched[hi]["B"],matched[lo]["B"]
            for key in ("cost_improvement_derivative","correctness_derivative","local_KL_quadratic"):
                secondary[f"H3_3_KL_matched_d{hi}_minus_d{lo}_{key}"]=difference(
                    high[key] if high is not None else None,low[key] if low is not None else None)
        details.update(secondary={"estimates":secondary,"H3_2_local":local_secondary,
                                  "H3_2_support":support|{"shared":len(common)},
                                  "H3_3_KL_matched":matched,"delta_nats":delta},
                       fit_diagnostics=diagnostic)
    return estimate,details


def quantile_ci(values,expected,confidence,min_fraction):
    finite=[v for v in values if v is not None and np.isfinite(v)]
    if len(finite)<expected*min_fraction:
        return {"interval":None,"valid_replicates":len(finite),"requested_replicates":expected}
    tail=(1-confidence)/2
    return {"interval":np.quantile(finite,[tail,1-tail]).tolist(),"valid_replicates":len(finite),
            "requested_replicates":expected}


def diagnostic_summary(point,draws):
    out={}
    for name,metrics in point.items():
        result={}
        for key,baseline in metrics.items():
            values=[draw[name][key] for draw in draws]
            usable=[v for v in values if v is not None]
            result[key]={"point":baseline,"observed_replicates":len(usable),
                         "changed_from_point":sum(v!=baseline for v in usable) if baseline is not None else None,
                         "frequencies":dict(Counter(json.dumps(v,separators=(",",":")) for v in values))}
        out[name]=result
    return out


def bootstrap(a,b,stats,*,prefix_device=False,budget=lambda:None):
    delta=stats.get("secondary_local_kl_delta_nats")
    estimate,details=primary(a,b,stats["h3_2_min_common_prefixes"],delta=delta)
    G=a.reward.shape[1]
    rep=stats["bootstrap_reps"]
    draws={key:[] for key in estimate}
    secondary_draws={key:[] for key in details.get("secondary",{}).get("estimates",{})}
    diagnostics=[]
    if prefix_device:
        require(a.device is not None and b.device is not None and np.array_equal(a.device,b.device),
                "PREFIX_DEVICE_CELLS_NOT_PAIRED")
    for i in range(rep):
        budget()
        ra=np.random.default_rng(np.random.SeedSequence((20261211,i,0)))
        rb=np.random.default_rng(np.random.SeedSequence((20261211,i,1)))
        ia=stratified_bootstrap_indices(G,ra,groups=len(a.reward),device=a.device if prefix_device else None)
        ib=stratified_bootstrap_indices(G,rb,groups=len(b.reward),device=b.device if prefix_device else None)
        simulation,trace=primary(a.resample(ia),b.resample(ib),stats["h3_2_min_common_prefixes"],delta=delta)
        for k,v in simulation.items():
            draws[k].append(v)
        for k,v in trace.get("secondary",{}).get("estimates",{}).items():
            secondary_draws[k].append(v)
        if delta is not None:
            diagnostics.append(trace["fit_diagnostics"])
    simultaneous=1-stats["alpha"]/stats["primary_family_size"]
    out={"estimate":estimate,"details":details,"nominal_simultaneous_confidence":simultaneous,
            "resampling_strata":"fixed_prefix_x_device" if prefix_device else "fixed_prefix",
            "stratified_primary_intervals":{k:quantile_ci(v,rep,simultaneous,stats["min_valid_bootstrap_fraction"])
                                          for k,v in draws.items()},
            "marginal_95_intervals":{k:quantile_ci(v,rep,.95,stats["min_valid_bootstrap_fraction"]) for k,v in draws.items()}}
    if delta is not None:
        out.update(secondary_descriptive_95_intervals={k:quantile_ci(v,rep,.95,stats["min_valid_bootstrap_fraction"])
                                                        for k,v in secondary_draws.items()},
                   nonregular_diagnostics=diagnostic_summary(details["fit_diagnostics"],diagnostics))
    if prefix_device:
        out["paths_per_prefix_device_and_batch"]=[
            {label:{"A":int(np.sum(a.device[x]==label)),"B":int(np.sum(b.device[x]==label))}
             for label in np.unique(a.device[x])} for x in range(len(a.reward))]
    return out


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
    approval,deadline=permit(args.approval,"FORMAL_FISHER_AND_H3",args.execution_commit)
    G=approval["approved_G"]
    require(G==32,"G_EXPANSION_REQUIRES_ITS_OWN_EXECUTION_PROTOCOL")
    score=read(args.score_receipt)
    label=read(args.label_receipt)
    require(score["status"]==label["status"]=="PASS" and score["stage"]=="PRODUCTION_SCORE"
            and label["stage"]=="DUAL_LABELS" and score["execution_commit"]==label["execution_commit"]==args.execution_commit
            and score["approved_G"]==label["approved_G"]==G
            and score["run_plan_sha256"]==label["run_plan_sha256"]==approval["run_plan_sha256"]
            and score["qualification_sha256"]==label["qualification_sha256"]
            and score["qualified_gpu_uuid_sha256"]==label["qualified_gpu_uuid_sha256"]
            and label["score_receipt_sha256"]==digest_file(args.score_receipt)
            and label["labeled_dataset_sha256"]==digest_file(args.labeled_dataset),"UNVERIFIED_SCORE_OR_LABEL_DATASET")
    rows=read(args.labeled_dataset)
    settings=read(DESIGN)["stats"]
    devices=score["qualified_gpu_uuid_sha256"]
    a,b=batches(rows,G,"V0",devices)
    v1a,v1b=batches(rows,G,"V1",devices)
    def budget():
        require(time.monotonic()<deadline,"FORMAL_ANALYSIS_TIME_LIMIT")

    out={"status":"ANALYSIS_EXECUTED_PENDING_REVIEW","human":"PENDING","finding_scope":"AUTOMATIC_EXPLORATORY",
         "G":G,"V0_primary":bootstrap(a,b,settings,budget=budget),"V0_geometry":tables(a,b,settings),
         "V0_device_stratified":bootstrap(a,b,settings,prefix_device=True,budget=budget),
         "V1_sensitivity":bootstrap(v1a,v1b,settings,budget=budget),"V1_summary":tables(v1a,v1b,settings)}
    budget()
    write(args.output,out,durable=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("approval","score-receipt","label-receipt","labeled-dataset","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--execution-commit",required=True)
    analyze(p.parse_args())
