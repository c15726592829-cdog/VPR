"""Prespecified A-side scales and their independent B-side evaluations."""
import math

import numpy as np

from .geometry import evaluate, spectrum


def kl_matched(a,b,fitted,delta):
    """Keep the A-side direction and use the empirical A Fisher to set its scale."""
    if not math.isfinite(delta) or delta<=0:
        raise ValueError("Invalid prespecified local KL budget")
    v=fitted["solution"]
    if v is None:
        return {"status":fitted["status"],"A_fisher_quadratic":None,"A_scale":None,"B":None}
    q=v.fisher_energy
    out={"A_fisher_quadratic":q if math.isfinite(q) else None,"A_scale":None,"B":None}
    if v.rank==0 or not math.isfinite(q) or q<=0:
        return out|{"status":"UNESTIMABLE_A_FISHER_QUADRATIC"}
    # sqrt first to avoid an unnecessarily overflowing quotient for small positive q.
    scale=math.sqrt(2*delta)/math.sqrt(q)
    direction=scale*v.direction
    if not math.isfinite(scale) or not np.isfinite(direction).all():
        return out|{"status":"NONFINITE_KL_MATCHED_DIRECTION"}
    d=len(direction)
    # Positive weighted sum of squares is the same empirical quadratic as v' F_A v.
    tangent=a.z[:,:d]@direction
    achieved=float(a.q@(tangent*tangent))/2.
    if not math.isclose(achieved,delta,rel_tol=1e-10,abs_tol=0.):
        return out|{"status":"A_KL_MATCH_CHECK_FAILED"}
    out.update(A_scale=scale,A_KL_quadratic=achieved,direction=direction.tolist())
    with np.errstate(over="ignore",invalid="ignore"):
        evaluation=evaluate(b,direction)
    numbers=[evaluation[k] for k in ("cost_improvement_derivative","correctness_derivative","local_KL_quadratic")]
    if not all(x is None or math.isfinite(x) for x in numbers):
        return out|{"status":"NONFINITE_B_KL_EVALUATION"}
    return out|{"status":evaluation["status"],"B":evaluation}


def local_prediction(a,b,fitted,raw_B_cost,delta):
    """P_raw = V_safe/p_A and P_KL = sqrt(2 delta V_safe)/p_A on registered support."""
    m=kl_matched(a,b,fitted,delta)
    v=fitted["solution"]
    safe=v.V_safe if v is not None and v.rank>0 and a.p>0 else None
    if safe is not None and (not math.isfinite(safe) or safe<0):
        safe=None
    # At a resolved zero target, the energy V_safe is zero even though chi is undefined.
    raw=safe/a.p if safe is not None else None
    scaled=math.sqrt(2*delta)*math.sqrt(safe)/a.p if safe is not None and safe>0 and m["A_scale"] is not None else None
    return {"A_V":a.V,"A_V_safe":safe,"P_raw_A":raw,"P_KL_A":scaled,
            "B_raw_cost":raw_B_cost,"B_KL_cost":m["B"]["cost_improvement_derivative"] if m["B"] is not None else None,
            "KL":m}


def fit_diagnostic(a,b,d,fitted):
    solution=fitted["solution"]
    kkt=solution.kkt if solution is not None else {}
    return {"A_fisher_rank":solution.rank if solution is not None else spectrum(a,d)["rank"],
            "B_fisher_rank":spectrum(b,d)["rank"],"A_constraint_rank":kkt.get("constraint_rank"),
            "A_active_constraint_ids":kkt.get("active_constraint_ids"),
            "A_nonzero_dual_constraint_ids":kkt.get("nonzero_dual_constraint_ids"),
            "A_zero_success":a.p==0,"B_zero_success":b.p==0,
            "A_zero_target_energy":a.V==0,"B_zero_target_energy":b.V==0,
            "A_fit_status":fitted["status"]}
