"""Independent check of every registered direction, pairing and primary contrast."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import logsumexp

from validation.RQ03_T001 import review01_independent_recomputation as prior

from .sampling import FREEZE, ROOT, load_design


class Checks:
    def __init__(self, thresholds):
        self.stats = defaultdict(lambda: {"count":0,"maximum_absolute_error":0.0})
        self.atol = thresholds["independent_abs"]
        self.rtol = thresholds["independent_rel"]

    def compare(self, family, a, b):
        entry = self.stats[family]
        entry["count"] += 1
        if a is None or b is None:
            if a is None and b is None:
                return
            raise AssertionError((family,a,b))
        delta = abs(float(a)-float(b))
        entry["maximum_absolute_error"] = max(entry["maximum_absolute_error"],delta)
        if delta > self.atol+self.rtol*abs(float(b)):
            raise AssertionError((family,a,b,delta))


M1_DECOMP = {
    "raw_free": (False,"free",0), "raw_equal": (False,"equal",0), "raw_one_sided": (False,"one",0),
    "center_free": (True,"free",0), "center_equal": (True,"equal",0), "center_one_sided": (True,"one",0),
    "damped_equal": (True,"equal",1), "damped_one_sided": (True,"one",1),
}


def records(path):
    with gzip.open(path,"rt",encoding="utf-8") as source:
        yield from map(json.loads,source)


def scalars(m,v):
    p = m["p"]
    return float(m["g"] @ v), float(m["b"] @ v/p) if p else None


def base_objects(which, old, d):
    if which=="M1":
        q,r,c,features = prior.nested_master(old["nested"])
        return ((q,r,c,features[:,:d]),),np.ones(1)
    return tuple(prior.parse_model(x) for x in old["multi_prefix"]["cases"]),np.array(old["multi_prefix"]["nu"])


def matrix_data(models):
    rz = [(model[1],model[2],prior.scores(model[0],model[3])) for model in models]
    r,c,z = [np.concatenate(parts,axis=0) for parts in zip(*rz,strict=True)]
    return rz,r,c,z


def law(masses, nu, matrix):
    rz,r,c,z = matrix
    q = np.concatenate([a*w for a,w in zip(nu,masses,strict=True)])
    local = [prior.moments(qs,rs,cs,zs) for qs,(rs,cs,zs) in zip(masses,rz,strict=True)]
    return q,prior.moments(q,r,c,z),local


def solved(which, method, context, matrix, spec):
    _,r,c,z = matrix
    q,m,parts = context
    tol = spec["thresholds"]
    if which=="M1":
        if method=="score_b":
            return m["b"],None
        if method.startswith("finite_MLE"):
            if m["V"]<=tol["positive_effect_abs"]:
                return np.zeros(z.shape[1]),None
            t = spec["M1"]["tilt_u"]
            ratio = prior.tilt(q,r,c,t) - (1 if method=="finite_MLE_advantage" else 0)
            return (q*ratio) @ z/t,None
        center,kind,damped = M1_DECOMP[method]
        zfit = z - q @ z if center else z
        score_grad = (q*r) @ zfit
        penalty = spec["M1"]["damping"] if damped else 0
    else:
        zfit,penalty = z,0
        score_grad = np.stack([p["g"] for p in parts]) if method.startswith("per_prefix") else m["g"]
        kind = {"free":"free","pooled_equal":"equal","per_prefix_equal":"equal","per_prefix_one_sided":"one"}[method]
    fit = prior.solve(q,zfit,m["f"],score_grad,kind,tol["score_rcond"],tol["constraint_tolerance"],penalty)
    if any(x>tol["KKT_abs"] for x in fit["kkt"].values()):
        raise AssertionError(("independent_KKT",which,method,fit["kkt"]))
    return fit["direction"],fit


def fresh_mothers(which,spec,old,provenance):
    fallback = provenance["scheme"]=="FALLBACK"
    probs = [a[0] for a in base_objects(which,old,7 if which=="M1" else 2)[0]]
    draws = {}
    for j,G in enumerate(spec["G"]):
        if which=="M1":
            k = j if fallback else len(old["finite_sample"]["G"])*old["finite_sample"]["cases"].index("nested_5")+j
            root = spec["M1"]["fallback_seed"] if fallback else old["finite_sample"]["seed"]
            keys = (((k,0),),((k,1),))
        else:
            root = spec["M2"]["root_seed"]
            keys = tuple(tuple((j,side,k) for k in range(len(probs))) for side in (0,1))
        arrays = [[np.random.Generator(np.random.PCG64(np.random.SeedSequence(root,spawn_key=key))).multinomial(
                       G,q,size=spec["pairs_per_G"]) for key,q in zip(stream,probs,strict=True)]
                  for stream in keys]
        assert not (set(keys[0]) & set(keys[1]))
        draws[G] = arrays,keys
    return draws


def verify_draws(which,spec,old,summary,path):
    fresh = fresh_mothers(which,spec,old,summary["sampling"])
    keys = {}
    for r in records(path):
        G,i = r["G"],r["pair"]
        if (G,i) in keys:
            raise AssertionError("Repeated mother pair")
        angles,spawn = fresh[G]
        for label, side, indices in zip(("A","B"),angles,spawn,strict=True):
            if [list(t) for t in indices] != r[f"spawn_key_{label}"]:
                raise AssertionError(("spawn key",G,i,label))
            np.testing.assert_array_equal(r[label],[x[i] for x in side])
            if any(sum(w)!=G for w in r[label]):
                raise AssertionError("A/B prefix sample size")
        keys[G,i] = r
    assert set(keys)=={(G,i) for G in spec["G"] for i in range(spec["pairs_per_G"])}
    return keys


def finite_divergence(q,speed,scale):
    valid = q>0
    log = scale * speed[valid]
    log_normalizer = logsumexp(log,b=q[valid])
    ratio = log-log_normalizer
    return float(np.dot(q[valid]*np.exp(ratio),ratio))


def score_check(check, which, method, ctx, saved, weights_s, nu, v, scale, spec, matrix):
    q,mu,local = ctx
    rz,_,_,z = matrix
    correct,gain = scalars(mu,v)
    velocity = z @ v
    full = 0.5*float(q @ velocity**2)
    budget = spec["quadratic_full_KL_budget"]
    e_tol = spec["thresholds"]["KL_excess_abs"]
    tol = spec["thresholds"]["positive_effect_abs"]
    prefix = [scalars(m,v) for m in local]
    rates = [p[0] for p in prefix]
    per_gain = [p[1] for p in prefix]
    avg = float(nu @ per_gain) if None not in per_gain else None
    negative = any(dp < -tol for dp in rates)
    fit_rates = rates if method.startswith("per_prefix") else [correct]
    risk = (any(abs(x)>tol for x in fit_rates) if method.endswith("equal") else
            any(x<-tol for x in fit_rates) if method.endswith("one_sided") else None)
    scaled = scale**2*full if scale is not None else None
    cap_excess = scaled>budget+e_tol if scaled is not None else None
    rendered = [(z_s @ v, q_s) for q_s, (_,_,z_s) in zip(weights_s,rz,strict=True)]
    finite = sum(w * finite_divergence(q_s,speed,scale) for w,(speed,q_s) in zip(nu,rendered,strict=True)) if scale is not None else None
    for key,result in {"correct":correct,"gain":gain,"KL_quad":full,"KL_scaled":scaled,"negative":correct<-tol,
                       "negative_magnitude":max(-correct,0),"any_local_negative":negative,"compensation":correct>=-tol and negative,
                       "constraint_violation":risk,"scaled_over":cap_excess,"finite_KL":finite,"prefix_mean_gain":avg,
                       "path_residual":float(q @ (velocity-mu["f"])**2) if mu["p"] else None}.items():
        check.compare("row_metric/"+key,result,saved[key])
    for i,(group,(dp,dg),(speed,qs)) in enumerate(zip(saved["prefixes"],prefix,rendered)):
        for key,val in {"correct":dp,"gain":dg,"KL_quad":0.5*float(qs@speed**2),
                        "path_residual":float(qs@(speed-local[i]["f"])**2) if local[i]["p"] else None}.items():
            check.compare(f"prefix/{key}",val,group[key])
    return {"gain":gain,"correct":correct,"negative":correct<-tol,"prefix_mean_gain":avg,"scaled_over":cap_excess,
            "scaled_KL_error":scaled,"scaled_gain":scale*gain if scale is not None and gain is not None else None,
            "any_local_negative":negative,"compensation":correct>=-tol and negative,"constraint_violation":risk,
            **{f"p{i}_correct":p for i,p in enumerate(rates)}}


def verify_fits(which, name, checks, entry, A, B, matrix, spec):
    direction,first = solved(which,name,A,matrix,spec)
    _,second = solved(which,name,B,matrix,spec)
    for actual, stored, ctx in ((first,entry["estimator_A"],A),(second,entry["estimator_B"],B)):
        if actual is None:
            assert stored is None
            continue
        for metric, result in (("energy_score_metric",actual["energy"]),("rank",actual["rank"]),
                               ("energy_fit_metric",actual["metric_energy"])):
            checks.compare("estimator/"+metric,result,stored[metric])
        if stored["V_safe"] is not None:
            for key,result in (("L_repr",actual["loss_repr"]),("L_constraint",actual["loss_constraint"]),
                               ("V_safe",actual["metric_energy"])):
                checks.compare("decomposition/"+key,result,stored[key])
            if abs(ctx[1]["V"]-actual["loss_repr"]-actual["loss_constraint"]-actual["metric_energy"])>spec["thresholds"]["energy_identity_abs"]:
                raise AssertionError("Independent energy identity")
        if max(abs(stored["kkt"][key]) for key in ("whitened_primal","whitened_complementarity",
                                                   "whitened_dual_sign","whitened_stationarity"))>spec["thresholds"]["KKT_abs"]:
            raise AssertionError("Saved KKT residual exceeds frozen threshold")
    for reconstructed,earlier in zip(matrix[-1]@direction,matrix[-1]@np.array(entry["v"]),strict=True):
        checks.compare("path_direction",reconstructed,earlier)
    return direction


def verify_independent_statistics(check, which, spec, actual, summary):
    metrics = spec["bootstrap"][f"{which}_metrics"]
    for row in summary["cell_metrics"]:
        cell = actual[row["G"],row["d"],row["method"]]
        for metric in metrics:
            expected = np.asarray([cell[i][metric] if cell[i][metric] is not None else np.nan
                                   for i in range(spec["pairs_per_G"])],dtype=float)
            good = expected[np.isfinite(expected)]
            saved = row["metrics"][metric]
            assert len(good)==saved["n"]
            check.compare("cell_mean/"+metric,float(good.mean()) if len(good) else None,saved["mean"])
    n = spec["pairs_per_G"]
    chosen = np.random.SeedSequence(spec["bootstrap"]["seed"],
                                   spawn_key=(0 if which=="M1" else 1,))
    rng_by_G = {G:np.random.default_rng(seed).integers(0,n,size=(spec["bootstrap"]["replicates"],n))
                for G,seed in zip(spec["G"],chosen.spawn(len(spec["G"])),strict=True)}
    for contrast in summary["paired_differences"]:
        G = contrast["G"]
        first,second = (actual[(G,*contrast[side])] for side in ("first","second"))
        idx = rng_by_G[G]
        for key,saved in contrast["metrics"].items():
            values = np.array([float(second[k][key])-float(first[k][key])
                               if second[k][key] is not None and first[k][key] is not None else np.nan for k in range(n)])
            observed = values[np.isfinite(values)]
            assert len(observed)==saved["n"]
            check.compare("contrast_mean/"+key,float(observed.mean()) if len(observed) else None,saved["mean"])
            drawn = values[idx]
            count = np.isfinite(drawn).sum(axis=1)
            evaluable = count>0
            assert int(evaluable.sum())==saved["valid_bootstrap_replicates"]
            if evaluable.any():
                ends = np.quantile(np.nansum(drawn[evaluable],axis=1)/count[evaluable],[.025,.975])
                for x,y in zip(ends,saved["ci_95"],strict=True):
                    check.compare("bootstrap_endpoint/"+key,x,y)


def audit(which, directory):
    start = monotonic()
    spec,old = load_design()
    summary = json.loads((directory/"statistics.json").read_bytes())
    assert summary["protocol_commit"]==FREEZE
    raw = verify_draws(which,spec,old,summary,directory/"draws.jsonl.gz")
    dims = spec["M1"]["dimensions"] if which=="M1" else [2]
    model_specs = {d:base_objects(which,old,d) for d in dims}
    checks = Checks(spec["thresholds"])
    tally = defaultdict(dict)
    seen = set()
    n_directions = 0
    for row in records(directory/"directions.jsonl.gz"):
        G,id,d = row["G"],row["pair"],row["d"]
        assert (G,id,d) not in seen
        seen.add((G,id,d))
        models,nu = model_specs[d]
        matrix = matrix_data(models)
        truth = tuple(model[0] for model in models)
        mother = raw[G,id]
        left,right = (tuple(np.asarray(part)/G for part in mother[side]) for side in ("A","B"))
        A,B,P = (law(q_s,nu,matrix) for q_s in (left,right,truth))
        eig = np.linalg.svd(np.sqrt(A[0])[:,None]*matrix[-1],compute_uv=False)
        full_rank = int(np.sum(eig>spec["thresholds"]["score_rcond"]*eig[0]))
        checks.compare("raw_rank",full_rank,row["profiles"]["A"]["raw"]["rank"])
        assert set(row["methods"])==set(spec[which]["methods"])
        for method,entry in row["methods"].items():
            v = verify_fits(which,method,checks,entry,A,B,matrix,spec)
            energy = A[0] @ (matrix[-1] @ v)**2
            scale = float(np.sqrt(2*spec["quadratic_full_KL_budget"]/energy)) if energy>spec["thresholds"]["positive_effect_abs"]**2 else None
            checks.compare("scale",scale,entry["scale"])
            evaluated = {}
            for key,context,strata in zip(("A","B","pop"),(A,B,P),(left,right,truth),strict=True):
                result = score_check(checks,which,method,context,entry["scored"][key],strata,nu,v,scale,spec,matrix)
                evaluated.update({f"{key}_{m}":value for m,value in result.items()})
            evaluated["A_rank_raw"] = full_rank
            evaluated["A_no_descent"] = evaluated["A_gain"]<=spec["thresholds"]["positive_effect_abs"] if A[1]["p"] else None
            if scale is not None:
                evaluated["pop_scaled_KL_error"] -= evaluated["A_scaled_KL_error"]
            evaluated["B_gain_error"] = None if evaluated["B_gain"] is None else evaluated["B_gain"]-evaluated["pop_gain"]
            evaluated["B_correct_error"] = evaluated["B_correct"]-evaluated["pop_correct"]
            tally[G,d,method][id] = evaluated
            n_directions += 1
    assert seen=={(*key,d) for key in raw for d in dims}
    assert n_directions==spec[which]["expected_directions"]
    verify_independent_statistics(checks,which,spec,tally,summary)
    return {"status":"PASS","experiment":which,"protocol_commit":FREEZE,"mother_pairs":len(raw),
            "case_pairs":len(seen),"directions":n_directions,"check_categories":dict(checks.stats),
            "comparison_fields":sum(x["count"] for x in checks.stats.values()),"elapsed_seconds":monotonic()-start}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment",choices=("M1","M2"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--output",required=True,type=Path)
    args = cli.parse_args()
    result = audit(args.experiment,args.root)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    print(f"{result['experiment']} {result['status']}: {result['directions']} directions and {result['comparison_fields']} comparisons")


if __name__=="__main__":
    main()
