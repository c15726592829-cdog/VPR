"""Descriptive summaries and common-mother paired bootstrap at each fixed G."""

from collections import defaultdict
from itertools import pairwise

import numpy as np


def scalars(detail, diagnostics, which):
    out = {}
    for field, values in detail["scored"].items():
        for name, value in values.items():
            if name != "prefixes":
                out[f"{field}_{name}"] = value
        if which == "M2":
            for k, group in enumerate(values["prefixes"]):
                for name, value in group.items():
                    out[f"{field}_p{k}_{name}"] = value
        dc = diagnostics[field]
        for matrix in ("raw", "center"):
            for metric in ("rank", "condition_retained", "discarded", "full_rank"):
                out[f"{field}_{metric}_{matrix}"] = dc[matrix][metric]
            for i, value in enumerate(dc[matrix]["spectrum"]):
                out[f"{field}_{matrix}_eigenvalue_{i}"] = value
        for metric in ("zero_success", "zero_success_variance", "p", "variance_success"):
            out[f"{field}_{metric}"] = dc[metric]
        for k, prefix in enumerate(dc.get("prefixes", ())):
            for name in ("zero_success", "zero_success_variance", "p", "variance_success"):
                out[f"{field}_p{k}_{name}"] = prefix[name]
            for matrix in ("raw", "center"):
                for metric in ("rank", "condition_retained", "discarded"):
                    out[f"{field}_p{k}_{matrix}_{metric}"] = prefix[matrix][metric]
    for field in ("A","B"):
        f = detail[f"estimator_{field}"]
        if f:
            for key in ("chi","L_repr","L_constraint","V_safe","energy_fit_metric","energy_score_metric","count_effective_constraints"):
                out[f"{field}_{key}"] = f[key]
            out[f"{field}_active_constraints"] = len(f["active_boundary_indices"])
            for metric in ("whitened_stationarity","whitened_primal","whitened_complementarity","whitened_dual_sign"):
                out[f"{field}_KKT_{metric}"] = f["kkt"][metric]
    out["A_no_descent"] = detail["A_no_descent"]
    out["scale_undefined"] = detail["scale"] is None
    out["pop_scaled_KL_error"] = difference(out["pop_KL_scaled"],out["A_KL_scaled"])
    out["B_scaled_KL_error"] = difference(out["B_KL_scaled"],out["A_KL_scaled"])
    out["B_gain_error"] = difference(out["B_gain"],out["pop_gain"])
    out["B_correct_error"] = difference(out["B_correct"],out["pop_correct"])
    out["B_prefix_mean_gain_error"] = difference(out["B_prefix_mean_gain"],out["pop_prefix_mean_gain"])
    for k in range(len(detail["scored"]["pop"]["prefixes"])):
        for metric in ("gain","correct","KL_scaled"):
            out[f"B_p{k}_{metric}_error"] = difference(out[f"B_p{k}_{metric}"],out[f"pop_p{k}_{metric}"])
    return out


def difference(a,b):
    return float(a)-float(b) if a is not None and b is not None else None


class Statistics:
    def __init__(self):
        self.cells = defaultdict(dict)

    def add(self, size, dimension, method, case_id, row, diagnostics, which):
        key = size, dimension, method
        if case_id in self.cells[key]:
            raise ValueError(f"Duplicate observation: {key}/{case_id}")
        self.cells[key][case_id] = scalars(row, diagnostics, which)


def describe(values, valid=None):
    x = np.asarray([np.nan if v is None else v for v in values],dtype=float)
    f = np.isfinite(x)
    if valid is not None:
        f &= valid
    n = int(f.sum())
    return {"n":n,"mean":float(x[f].mean()) if n else None,
            "median":float(np.median(x[f])) if n else None,"max_abs":float(np.abs(x[f]).max()) if n else None}


def group_summary(stat):
    results = []
    for (G,d,method), rows in sorted(stat.cells.items()):
        n = len(rows)
        metrics = {k: [r[k] for r in rows.values()] for k in next(iter(rows.values()))}
        summed = {name:describe(values) for name,values in metrics.items()}
        for name,values in metrics.items():
            if name.endswith("negative_magnitude"):
                negative = metrics[name.removesuffix("_magnitude")]
                summed[name]["conditional_negative"] = describe(values,np.asarray(negative,dtype=bool))
        risk = np.array(metrics["A_full_rank_raw"],dtype=bool)
        by_rank = {str(flag):{"n":int((risk==flag).sum()),
                            **{key:describe(metrics[key],risk==flag)
                               for key in ("pop_gain","pop_negative","pop_scaled_KL_error","B_gain_error")}}
                   for flag in (False,True)}
        hist = {str(rank):metrics["A_rank_raw"].count(rank) for rank in sorted(set(metrics["A_rank_raw"]))}
        results.append({"G":G,"d":d,"method":method,"planned_pairs":n,"metrics":summed,"A_raw_rank_histogram":hist,
                        "A_raw_rank_strata":by_rank})
    return results


def bootstrap(first, second, weights, ids, metrics):
    result = {}
    for key in metrics:
        vals = np.array([difference(second[ix][key],first[ix][key])
                         if second[ix][key] is not None and first[ix][key] is not None else np.nan for ix in ids])
        valid = np.isfinite(vals)
        n = int(valid.sum())
        replicates = weights[:,valid].sum(axis=1)
        used = replicates>0
        draws = (weights[used][:,valid] @ vals[valid])/replicates[used]
        result[key] = {"n":n,"mean":float(vals[valid].mean()) if n else None,
                       "ci_95":np.quantile(draws,[.025,.975]).tolist() if len(draws) else None,
                       "valid_bootstrap_replicates":int(used.sum())}
    return result


def differences(stat, which, design):
    p = design["bootstrap"]
    ns = design["pairs_per_G"]
    idx = list(range(ns))
    sizes = design["G"]
    root = np.random.SeedSequence(p["seed"]).spawn(2)[0 if which=="M1" else 1]
    results = []
    for G, seed in zip(sizes,root.spawn(len(sizes)),strict=True):
        rng = np.random.default_rng(seed)
        sample = rng.integers(0, ns, size=(p["replicates"],ns))
        w = np.array([np.bincount(row,minlength=ns) for row in sample])
        if which == "M1":
            contrasts = [((lo,m),(hi,m)) for m in design[which]["methods"]
                         for lo, hi in pairwise(design[which]["dimensions"])]
        else:
            contrasts = [((2,"free"),(2,"pooled_equal")),((2,"pooled_equal"),(2,"per_prefix_equal")),
                         ((2,"per_prefix_equal"),(2,"per_prefix_one_sided"))]
        for first,second in contrasts:
            result = bootstrap(stat.cells[(G,*first)],stat.cells[(G,*second)],w,idx,p[f"{which}_metrics"])
            results.append({"G":G,"first":first,"second":second,"metrics":result})
    return results
