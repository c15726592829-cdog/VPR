"""G8/16/24 on A without replacement, original G32 B retained at every size."""
import csv
import gzip
import io
from collections import defaultdict, Counter
import numpy as np
from common import PUBLIC, batches_with_data, save, require, sha
from research.S3_parameter_realizability.GEOMETRY_E001.geometry import fit, spectrum

SIZES = (8,16,24,32)
DIMS = (16,32,64)
MODES = ("free","mixture_equal")
METRICS = ("rank","effective_rank","mean_score_norm","V","chi","L_repr","L_constraint",
           "V_safe","A_energy","B_energy","A_prediction","B_cost","bias","abs_error",
           "A_correctness","B_correctness","negative_part","constraint_rank","B_KL_at_delta")


def order(rep):
    if rep == -1:
        return np.tile(np.arange(32), (12,1))
    ids=np.empty((12,32),dtype=int)
    for x in range(12):
        for parity in [0,1]:
            rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261214,rep,x,parity])))
            ids[x,parity::2]=rng.permutation(np.arange(parity,32,2))
    require(np.array_equal(np.sort(ids),order(-1)), "SUBSET_IDS")
    return ids


def observations(a,b,desc,d,mode):
    result=fit(a,d,mode)
    sol=result["solution"]
    values=dict.fromkeys(METRICS)
    values.update(desc, V=a.V, chi=result["chi"])
    observation=dict(status=result["status"],p_A=a.p,p_B=b.p,B_status="OK" if b.p else "ZERO_SUCCESS")
    if sol is not None:
        v=sol.direction
        cost=float(b.b[:d]@v/b.p) if b.p else None
        prediction=sol.V_safe/a.p if sol.rank else None
        error=prediction-cost if prediction is not None and cost is not None else None
        dg=float(b.g[:d]@v)
        eb=float(v@b.F[:d,:d]@v)
        values.update(L_repr=sol.L_repr,L_constraint=sol.L_constraint,V_safe=sol.V_safe,
                      constraint_rank=sol.kkt["constraint_rank"] if mode!="free" else None,
                      A_energy=sol.fisher_energy,B_energy=eb,A_prediction=prediction,B_cost=cost,
                      A_correctness=float(a.g[:d]@v),B_correctness=dg,negative_part=max(-dg,0.),
                      B_KL_at_delta=.01*eb/sol.fisher_energy if sol.fisher_energy>0 else None,
                      bias=error,abs_error=abs(error) if error is not None else None)
    require(all(x is None or np.isfinite(x) for x in values.values()),"NONFINITE_METRIC")
    return {**observation,**values}


def summary(rows):
    out=dict(n=len(rows),statuses=Counter(r["status"] for r in rows),
             zero_success_A=sum(r["p_A"]==0 for r in rows),zero_success_B=sum(r["p_B"]==0 for r in rows),
             zero_target=sum(r["V"]==0 for r in rows),zero_constraint_rank=sum(
                 r["constraint_rank"]==0 for r in rows))
    for m in METRICS:
        x=np.array([r[m] for r in rows if r[m] is not None])
        out[m]=dict(valid=len(x), missing=len(rows)-len(x),mean=float(x.mean()) if len(x) else None,
                    q10_q50_q90=np.quantile(x,[.1,.5,.9]) if len(x) else None)
        if m=="B_correctness":
            out[m].update(negative=int((x<0).sum()),below_minus_1e_10=int((x < -1e-10).sum()))
        if m=="bias":
            out[m]["rmse"]=float(np.sqrt(np.mean(x*x))) if len(x) else None
    return out


def main():
    pairs,archive=batches_with_data()
    group=defaultdict(list)
    frozen_B={label:[b.moments()]+[b.local(i).moments() for i in range(12)]
              for label,(_,b) in pairs.items()}
    writer=None
    n=0
    with (PUBLIC/"subsample_cells.csv.gz").open("xb") as stream, gzip.GzipFile(
            filename="",mode="wb",fileobj=stream,mtime=0,compresslevel=5) as gz, io.TextIOWrapper(
            gz,encoding="utf8",newline="") as text:
        for rep in range(-1,200):
            permutation=order(rep)
            for G in SIZES if rep==-1 else SIZES[:-1]:
                selected=np.sort(permutation[:,:G])
                selection=sha(selected.astype("<i4").tobytes().hex())
                for label,(data,_) in pairs.items():
                    part=data.resample(selected)
                    for i,b in enumerate(frozen_B[label]):
                        scope="mixture" if i==0 else f"X{i-1:02}"
                        a=part.moments() if i==0 else part.local(i-1).moments()
                        for d in DIMS:
                            spec=spectrum(a,d)
                            desc=dict(rank=spec["rank"],effective_rank=spec["effective_rank"],
                                      mean_score_norm=float(np.linalg.norm(a.score_means[:,:d],axis=1).mean()))
                            for mode in MODES:
                                values=observations(a,b,desc,d,mode)
                                kind="ordered" if rep==-1 else "permuted"
                                row=dict(subset=kind,rep=rep,G=G,selection_sha256=selection,label=label,
                                         scope=scope,d=d,mode=mode,**values)
                                if writer is None:
                                    writer=csv.DictWriter(text,fieldnames=list(row),lineterminator="\n")
                                    writer.writeheader()
                                writer.writerow(row)
                                n+=1
                                aggregate="mixture" if i==0 else "local"
                                group[(kind,G,label,aggregate,d,mode)].append(values)
                                if G==32 and i==0:
                                    ref=archive["V0_geometry" if label=="V0" else "V1_summary"]["raw_score"]
                                    expected=next(r for r in ref["fitted_and_out_of_sample"]
                                                  if (r["dimension"],r["constraint"],r["trace_multiplier"])==(d,mode,0))
                                    require(np.isclose(expected["A_V_safe"],values["V_safe"],
                                                       rtol=1e-11,atol=1e-11),"G32_ANCHOR")
            if (rep+1)%50==0:
                print("nested permutations",rep+1,flush=True)
    require(n==(200*3+4)*2*13*3*2,"SUBSET_COVERAGE")
    table=[dict(kind=k,G=g,label=l,scope=x,d=d,mode=m,**summary(v))
           for (k,g,l,x,d,m),v in sorted(group.items())]
    save("finite_sample_summary.json",dict(post_hoc=True,cells=n,seed=20261214,B_fixed_G=32,
                                          repeated_A_permutations=200,table=table))


if __name__=="__main__":
    main()
