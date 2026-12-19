"""CPU-only E003 estimators. Positive cost effect always means token savings."""
import csv
import sys
from pathlib import Path
import numpy as np

from e003 import (BASE, DATA, MODELS, P, apply, check, file_sha, load_table, obj,
                  predictions, save, validate_plan, weights)

METRICS = ("V0", "V1", "saved_tokens")
EPS = 1e-12


def resampling():
    # The same row of counts applies to both models and every paired contrast.
    gen = np.random.Generator(np.random.PCG64(P["bootstrap_seed"]))
    b = P["bootstrap"]
    n = P["per_dataset"]
    freq = np.zeros((b, 2*n))
    for j in range(2):
        ix = gen.integers(n, size=(b,n)) + n*j
        np.add.at(freq, (np.arange(b)[:,None],ix), 1.)
    return freq/(2*n)


def stats(freq,x):
    x = np.asarray(x,float)
    check(x.shape[0]==512 and np.isfinite(x).all(),"not all questions")
    qs = np.quantile(freq@x,[.025,.975],axis=0,method="linear")
    return dict(mean=x.mean(0).tolist(),ci95=qs.T.tolist(),
                strata={ds:v.mean(0).tolist() for ds,v in zip(DATA,np.split(x,2))})


def harms(delta):
    z=np.where(abs(delta)<EPS,0,delta)
    return dict(worse=int((z<0).sum()),better=int((z>0).sum()),ties=int((z==0).sum()),
                loss_fraction=float((z<0).mean()),mean_negative_part=float(np.maximum(0,-z).mean()),
                worst=float(z.min()),best=float(z.max()))


def paired(y,tau):
    # y is Q x role(A,B,C,D) x action x metric.
    q=weights(y,tau)
    own=apply(q,y)
    swapped=apply(q,y[:,[1,0,3,2]])
    k=y[...,0].sum(-1)
    moving=np.any(abs(q-.25)>EPS,axis=-1)
    check(abs(own[...,0]).max()<EPS and own[...,2].min()>-1e-8, "own mass/cost")
    check(not moving[k<=1].any(), "unsupported movement")
    return q,own,swapped,dict(zero=int((k==0).sum()),one=int((k==1).sum()),
        eligible=int((k>=2).sum()),changed=int(moving.sum()),unchanged=int((~moving).sum()),
        total=int(k.size),by_success_count=np.bincount(k.ravel().astype(int),minlength=5).tolist())


def conditional(y,q,idx):
    # Average actual evaluation roles against the corresponding role-swapped weights.
    c,s=-y[...,2],y[...,idx]
    b0=s.mean((1,2))
    c0=(s*c).mean((1,2))
    b1=(q*s).sum(2).mean(1)
    c1=(q*s*c).sum(2).mean(1)
    shared=(b0>0)&(b1>0)
    out=dict(shared=int(shared.sum()),zero_uniform=int((b0==0).sum()),zero_tilt=int((b1==0).sum()))
    if not shared.any():
        return dict(**out,status="UNESTIMABLE")
    m0=c0.sum()/b0.sum()
    m1=c1.sum()/b1.sum()
    within=np.average((c1[shared]/b1[shared]-c0[shared]/b0[shared]),weights=b0[shared])
    return dict(**out,status="ESTIMABLE",uniform=float(m0),tilt=float(m1),delta=float(m1-m0),
                within=float(within),other=float(m1-m0-within))


def compare(y,freq,tau):
    q,own,x,availability=paired(y,tau)
    avg=x.mean(1)
    cat={}
    for n,s in (("AB",slice(0,2)),("CD",slice(2,4)),("both",slice(None))):
        o=own[:,s].mean(1)
        d=x[:,s].mean(1)
        cat[n]=dict(same=stats(freq,o),cross=stats(freq,d),gap=stats(freq,o-d))
    uniform=y.mean((1,2))
    return dict(panels=cat,eligibility=availability,
                directions={k:stats(freq,x[:,i]) for i,k in enumerate(["A_to_B","B_to_A","C_to_D","D_to_C"])},
                harms={n:harms(avg[:,j]) for j,n in enumerate(["V0","V1"])},
                baseline_V0_V1_cost=(uniform.mean(0)*[1,1,-1]).tolist(),
                cross_V0_V1_cost=((uniform+avg).mean(0)*[1,1,-1]).tolist(),
                conditional_cost={n:conditional(y,q[:,[1,0,3,2]],j)
                                  for j,n in enumerate(["V0","V1"])})


def verdict(pair, label=0):
    cost_pt=cost_ci=success_pt=success_ci=True
    for item in pair:
        for k in ("AB","CD","both"):
            s=item["panels"][k]["cross"]
            cost_pt &= s["mean"][2]>0
            success_pt &= s["mean"][label]>=0
        joint=item["panels"]["both"]["cross"]["ci95"]
        cost_ci &= joint[2][0]>0
        success_ci &= joint[label][0]>=0

    def classify(passed,confidence):
        return "NOT_MET" if not passed else ("SUPPORTED" if confidence else "INSUFFICIENT_EVIDENCE")
    return dict(cost=classify(cost_pt,cost_ci),success=classify(success_pt,success_ci),
                joint=classify(cost_pt and success_pt,cost_ci and success_ci))


def controls(y,freq):
    trained=obj(BASE/"policies.json")
    results={}
    for name in ["standard","cool","compact","compact_cool","prior","KL","simple_low_temp"]:
        all_q=[]
        for d in DATA:
            spec=trained[d]
            if name=="simple_low_temp":
                c=np.array(spec["c"])
                alpha=(spec["weights"]["KL"]@c-c[3])/(c[1]-c[3])
                check(0<=alpha<=1,"low temp mixture")
                q=[0,alpha,0,1-alpha]
            else:
                q=spec["weights"][name]
            all_q.extend([q]*256)
        amounts=np.sum(y.mean(1)*np.array(all_q)[...,None],axis=1)
        results[name]=dict(V0_V1_cost=(amounts.mean(0)*[1,1,-1]).tolist(),
                against_uniform=stats(freq,amounts-y.mean((1,2))),
                against_standard=stats(freq,amounts-y[:,:,0].mean(1)))
    return results


def forecast(y,stored,freq):
    q=np.array([p["q"] for p in stored])
    same=np.array([p["own"] for p in stored])
    f=np.array([p["forecast"] for p in stored])
    other_q=np.concatenate([np.roll(u,1,axis=0) for u in np.split(q,2)])
    tests={}
    for i,role in ((2,"C"),(3,"D")):
        observed=apply(q,y[:,i])
        err=(f-observed)**2
        same_err=(same-observed)**2
        zero_err=observed**2
        nonzero=(abs(f)>EPS)&(abs(observed)>EPS)
        counts=nonzero.sum(0)
        agree=(nonzero & (np.sign(f)==np.sign(observed))).sum(0)
        tests[role]=dict(actual=stats(freq,observed),forecast_minus_actual=stats(freq,f-observed),
            MSE_B=err.mean(0).tolist(),MSE_A=same_err.mean(0).tolist(),MSE_zero=zero_err.mean(0).tolist(),
            B_minus_zero_squared_error=stats(freq,err-zero_err),
            B_minus_A_squared_error=stats(freq,err-same_err),
            nonzero_observed=(abs(observed)>EPS).sum(0).tolist(),
            nonzero_both=counts.tolist(),agree=agree.tolist(),
            sign_match=[float(a/c) if c else None for a,c in zip(agree,counts)])
    return dict(forecast_B=stats(freq,f), nonzero_B=(abs(f)>EPS).sum(0).tolist(),
                tests=tests, A_own=stats(freq,same),
                C_same_question_minus_rotated=apply(q-other_q+.25,y[:,2]).mean(0).tolist())


def export(folder,output):
    raw=folder/"export"
    check(all(file_sha(raw/k)==v for k,v in obj(raw/"commitment.json").items()),"sealed files")
    roster=obj(raw/"roster.json")
    validate_plan(roster)
    f=resampling()
    stored=obj(raw/"predictions.json")
    paths=[obj(raw/(phase+".json")) for phase in ("AB","CD")]
    check([len(r) for r in paths]==[8192,8192],"panel sizes")
    report=dict(order=METRICS,positive_savings=True,models={})
    with (output/"question_effects.csv").open("x",newline="",encoding="utf8") as csvfile:
        w=csv.writer(csvfile,lineterminator="\n")
        w.writerow(["model","dataset","question_id","pair"]+[k+"_"+m for k in
                    ["same","cross","gap"] for m in METRICS])
        for name in MODELS:
            ab,cd=[load_table(rows,roster,phase,name) for rows,phase in zip(paths,P["phases"])]
            pred=predictions(ab,roster)
            for i,r in enumerate(pred):
                old=stored[name][i]
                check(old["id"]==r["id"] and all(np.allclose(r[k],old[k],rtol=0,atol=1e-11)
                      for k in ("own","q","forecast")), "AB prediction identity")
            y=np.concatenate((ab,cd),axis=1)
            _,o,x,_=paired(y,64)
            for i,q in enumerate(roster):
                for ph,j in (("AB",0),("CD",2)):
                    a,b=o[i,j:j+2].mean(0),x[i,j:j+2].mean(0)
                    w.writerow([name,q["ds"],q["id"],ph,*a,*b,*(a-b)])
            result={str(t):compare(y,f,t) for t in P["tau"]}
            report["models"][name]=dict(strengths=result,controls=controls(y,f),
                       forecasts=forecast(y,stored[name],f),V0=verdict([result["64"]]),
                       V1_sensitivity=verdict([result["64"]],1))
    main=[item["strengths"]["64"] for item in report["models"].values()]
    report["V0"]=verdict(main)
    report["V1_sensitivity"]=verdict(main,1)
    save(output/"results.json",report)
    print("decision",report["V0"])


if __name__=="__main__":
    export(Path(sys.argv[1]),Path(sys.argv[2]))
