"""Post-hoc label contrasts, conditional score means and H3.2 prediction diagnostics."""
from dataclasses import replace
import numpy as np
from common import require, save, batches_with_data
from research.S3_parameter_realizability.GEOMETRY_E001.geometry import MODES, fit, evaluate, spectrum
from research.S3_parameter_realizability.GEOMETRY_E001.analysis import association
from research.S3_parameter_realizability.GEOMETRY_E001.secondary import local_prediction

LABELS=("V0","V1")
DIMS=(16,32,64)
norm=np.linalg.norm
absolute=lambda v: float(np.max(np.abs(v)))


def cosine(u,v,F):
    if u is None or v is None:
        return {"status":"NO_DIRECTION","value":None}
    a,b=u@F@u,v@F@v
    if not np.isfinite([a,b]).all():
        return {"status":"NONFINITE","value":None}
    if min(a,b)<=0:
        return {"status":"ZERO_OR_UNRESOLVED_ENERGY","value":None}
    value=(u@F@v)/np.sqrt(a*b)
    require(np.isfinite(value) and abs(value)<=1+1e-9,"COSINE_DOMAIN")
    return {"status":"OK","value":value}


def compact(m,v):
    r=evaluate(m,v)
    return {k:r[k] for k in ("p","correctness_derivative","cost_improvement_derivative","local_KL_quadratic")}


def describe(m):
    return dict(p=m.p,p_by_prefix=m.p_prefix,mu=m.mu,mu_by_prefix=m.prefix_success_cost,
                f_centered=m.fc,b=m.b,g=m.g,g_by_prefix=m.g_prefix,V=m.V,
                success_cost_variance_by_prefix=m.prefix_success_variance)


def sensitivity(pairs):
    moments={(label,side,center):batch.moments(center=center)
             for label,data in pairs.items() for side,batch in zip("AB",data) for center in (False,True)}
    effects={}
    for side in "AB":
        raw,ctr=([moments[l,side,c] for l in LABELS] for c in (False,True))
        a=raw[0]
        delta=raw[1].reward-a.reward
        dg=a.z.T@(a.q*delta)
        dgc=ctr[0].z.T@(a.q*delta)
        require(np.array_equal(raw[0].F,raw[1].F) and np.array_equal(ctr[0].F,ctr[1].F),"F_INVARIANCE")
        means=a.score_means
        residual=absolute(a.F-ctr[0].F-means.T@means/len(means))
        require(residual<1e-12 and absolute(dg-raw[1].g+a.g)<1e-12 and
                absolute(dgc-ctr[1].g+ctr[0].g)<1e-12,"MOMENT_DECOMPOSITION")
        local={}
        for label,r,c in zip(LABELS,raw,ctr):
            shift=r.p_prefix[:,None]*means
            error=np.max(np.abs(r.g_prefix-c.g_prefix-shift),axis=1)
            require(error.max()<1e-12 and absolute(r.b-c.b)<1e-11,"CENTER_IDENTITY")
            local[label]=dict(raw=describe(r),centered=describe(c),b_max_diff=absolute(r.b-c.b),
                shift_norm=norm(shift,axis=1),identity_residuals=error,
                raw_g_norm=norm(r.g_prefix,axis=1),centered_g_norm=norm(c.g_prefix,axis=1))
        effects[side]=dict(F_raw=a.F,F_centered=ctr[0].F,F_mean_identity_error=residual,
            F_label_max_diff=0,mean_score=means,mean_score_norm=norm(means,axis=1),
            score_component_se=a.score_component_se,delta_R=delta.astype(int).reshape(12,32),
            delta_p=float(a.q@delta),delta_p_by_prefix=raw[1].p_prefix-a.p_prefix,
            delta_g=dg,delta_g_norm=norm(dg),delta_g_centered=dgc,
            delta_g_by_prefix=raw[1].g_prefix-a.g_prefix,labels=local,
            delta_b=raw[1].b-a.b,delta_V=raw[1].V-a.V)
    crossing=[]
    for center in [False,True]:
        for d in DIMS:
            for mode in MODES:
                row={"centered":center,"dimension":d,"constraint":mode}
                directions=[]
                for label in LABELS:
                    a=moments[label,"A",center]
                    fitted=fit(a,d,mode)
                    sol=fitted["solution"]
                    record={"status":fitted["status"],"chi":fitted["chi"]}
                    directions.append(sol.direction if sol else None)
                    if sol:
                        record.update(L_repr=sol.L_repr,L_constraint=sol.L_constraint,
                            V_safe=sol.V_safe,direction=sol.direction,rank=sol.rank,
                            A=compact(a,sol.direction),KKT=sol.kkt,
                            B={target:compact(moments[target,"B",center],sol.direction)
                               for target in LABELS})
                    row[label]=record
                row["cos_F_raw_A"]=cosine(*directions,moments["V0","A",False].F[:d,:d])
                crossing.append(row)
    changes={}
    for label in LABELS:
        a,c=(moments[label,"A",k] for k in (False,True))
        mixed=replace(a, g=c.g, g_prefix=c.g_prefix)
        channels={}
        for mode in ("free","mixture_equal","prefix_equal"):
            raw=fit(a,64,mode)["solution"].direction
            swap=fit(mixed,64,mode)["solution"].direction
            cen=fit(c,64,mode)["solution"].direction
            row={"cos_raw_to_g_swap":cosine(raw,swap,a.F),"cos_raw_to_centered":cosine(raw,cen,a.F)}
            for side in "AB":
                u,t=(moments[label,side,k] for k in (False,True))
                values=[[compact(target,v) for target in [u,t]] for v in (raw,swap,cen)]
                base=u.g@raw
                change_g=(t.g-u.g)@raw
                change_constraint=t.g@(swap-raw)
                change_metric=t.g@(cen-swap)
                final=t.g@cen
                require(abs(base+change_g+change_constraint+change_metric-final)<1e-10,"TELESCOPE")
                row[side]=dict(raw=base,gradient_change_fixed_direction=change_g,
                    constraint_change_fixed_F=change_constraint,metric_change=change_metric,
                    centered=final,change_g_by_prefix=(t.g_prefix-u.g_prefix)@raw/12,
                    eval_direction_by_gradient=values)
            channels[mode]=row
        changes[label]=channels
    return dict(post_hoc=True,batches=effects,comparisons=crossing,d64_shift=changes,
                order="X00..X11, then 0..31",evaluation_grid="rows raw, centered g only, fully centered. columns raw, centered")


def metrics(rows):
    valid=[x for x in rows if x["common"]]
    result=dict(n=len(valid),included=[r["prefix_id"] for r in valid])
    for scale in ("raw","KL"):
        pred="P_"+scale+"_A"
        obs="B_"+scale+"_cost"
        x=np.array([r[pred] for r in valid])
        y=np.array([r[obs] for r in valid])
        error=x-y
        result[scale]=dict(chi_spearman=association([(r["A_chi"],r[obs]) for r in valid],8),
            prediction_spearman=association(list(zip(x,y)),8),
            MAE=np.abs(error).mean() if len(x) else None,
            RMSE=np.sqrt((error**2).mean()) if len(x) else None,
            bias=error.mean() if len(x) else None,
            sign_matches=int(sum(np.sign(x)==np.sign(y))),
            sign_fraction=float(np.mean(np.sign(x)==np.sign(y))) if len(x) else None)
    return result


def predictive(pairs, archive):
    out={}
    for label,(A,B) in pairs.items():
        source=archive["V0_primary" if label=="V0" else "V1_sensitivity"]["details"]["secondary"]["H3_2_local"]
        rows=[]
        for i in range(12):
            a,b=A.local(i).moments(),B.local(i).moments()
            x=fit(a,16,"mixture_equal")
            sol=x["solution"]
            evaluated=compact(b,sol.direction) if sol else None
            value=evaluated["cost_improvement_derivative"] if sol else None
            row=local_prediction(a,b,x,value,.01)
            row.update(prefix_id=f"X{i:02}",A_chi=x["chi"],p_A=a.p,p_B=b.p,mu_A=a.mu,mu_B=b.mu,
                       B_V=b.V,A_status=x["status"],raw_evaluation=evaluated,
                       condition=spectrum(a,16)["resolved_condition_number"])
            for key in ("A_chi","P_raw_A","P_KL_A","B_raw_cost","B_KL_cost"):
                require(row[key]==source[i][key], "PREDICTION_ARCHIVE")
            reasons=[]
            if not a.p:
                reasons.append("ZERO_SUCCESS_A")
            if not b.p:
                reasons.append("ZERO_SUCCESS_B")
            if a.V==0:
                reasons.append("ZERO_ENERGY_A")
            if sol is None and a.p:
                reasons.append(x["status"])
            if row["P_KL_A"] is None:
                reasons.append(row["KL"]["status"])
            row["common"]=all(row[k] is not None for k in ("A_chi","P_raw_A","P_KL_A","B_raw_cost","B_KL_cost"))
            row["exclusions"]=reasons
            if row["common"]:
                v=sol.direction
                contrib=b.q*b.fc*(b.z[:,:16]@v)/b.p
                row.update(raw_error=row["P_raw_A"]-value,KL_error=row["P_KL_A"]-row["B_KL_cost"],
                           B_to_A_energy_ratio=float(v@b.F[:16,:16]@v/sol.fisher_energy),
                           B_cost_contributions=contrib, A_cost_contributions=a.q*a.fc*(a.z[:,:16]@v)/a.p,
                           B_alignment=b.b[:16]@v, B_success_cost_variance=b.prefix_success_variance[0],
                           A_success_cost_variance=a.prefix_success_variance[0])
                require(np.isclose(contrib.sum(),value,rtol=1e-10,atol=1e-9),"CONTRIBUTIONS")
            rows.append(row)
        overall=metrics(rows)
        for scale in ("raw","KL"):
            for row in rows:
                if row["common"]:
                    row[scale+"_absolute_error_share"]=abs(row[scale+"_error"])/(overall[scale]["MAE"]*overall["n"])
        out[label]=dict(prefixes=rows,overall=overall,
                        leave_one_out={r["prefix_id"]:metrics([v for v in rows if v is not r])
                                       for r in rows})
    common=set(out["V0"]["overall"]["included"]) & set(out["V1"]["overall"]["included"])
    out["joint_support"]=sorted(common)
    out["joint_metrics"]={l:metrics([r for r in out[l]["prefixes"] if r["prefix_id"] in common]) for l in LABELS}
    return out


if __name__=="__main__":
    batches,data=batches_with_data()
    save("label_geometry.json",sensitivity(batches))
    save("predictive_errors.json",predictive(batches,data))
