"""Moment, constrained projection and hold-out diagnostics for the frozen designs."""

from dataclasses import dataclass
from functools import partial

import numpy as np

from research.S3_parameter_realizability.T001.geometry import Moments, moments, project, score_direction
from research.S3_parameter_realizability.T001.models import tilt_weights


@dataclass(frozen=True)
class Context:
    q: np.ndarray
    conditional: tuple
    raw: Moments
    center: Moments
    prefixes: tuple


@dataclass(frozen=True)
class Space:
    models: tuple
    nu: np.ndarray
    scores: tuple
    reward: np.ndarray
    cost: np.ndarray
    score: np.ndarray
    boundaries: np.ndarray

    @classmethod
    def create(cls, models, nu):
        matrices = tuple(model.score() for model in models)
        return cls(models, nu, matrices, np.concatenate([m.r for m in models]),
                   np.concatenate([m.cost for m in models]), np.vstack(matrices),
                   np.cumsum([len(model.q) for model in models])[:-1])

    def context(self, conditional):
        q = np.concatenate([w * q for w, q in zip(self.nu, conditional, strict=True)])
        prefix_moments = tuple(moments(q_s, m.r, m.cost, z)
                               for q_s, m, z in zip(conditional, self.models, self.scores, strict=True))
        return Context(q, conditional, moments(q, self.reward, self.cost, self.score),
                       moments(q, self.reward, self.cost, self.score, center=True), prefix_moments)


M1_GEOMETRY = {
    "raw_free": ("raw", "free", False), "raw_equal": ("raw", "equal", False),
    "raw_one_sided": ("raw", "nondecreasing", False), "center_free": ("center", "free", False),
    "center_equal": ("center", "equal", False), "center_one_sided": ("center", "nondecreasing", False),
    "damped_equal": ("center", "equal", True), "damped_one_sided": ("center", "nondecreasing", True),
}
M2_GEOMETRY = {
    "free": ("free", False), "pooled_equal": ("equal", False),
    "per_prefix_equal": ("equal", True), "per_prefix_one_sided": ("nondecreasing", True),
}


def projector(design):
    t = design["thresholds"]
    return partial(project, rcond=t["score_rcond"], tol=t["constraint_tolerance"])


def m1_fit(context, method, design, fit):
    if method in M1_GEOMETRY:
        field, kind, damped = M1_GEOMETRY[method]
        pc = getattr(context, field)
        penalty = design["M1"]["damping"] if damped else 0.0
        answer = fit(context.q, pc.score, pc.f, pc.g, kind=kind, damping=penalty)
        return answer.direction, answer, kind, pc.g[None, :]
    a = context.raw
    if method == "score_b":
        return a.b, None, "free", a.g[None, :]
    return None, None, "free", a.g[None, :]


def m1_direction(context, method, design, fit, reward, cost):
    v, answer, kind, g = m1_fit(context, method, design, fit)
    if v is None:
        a = context.raw
        tol = design["thresholds"]["positive_effect_abs"]
        t = design["M1"]["tilt_u"]
        if a.V > tol:
            w = tilt_weights(context.q, reward, cost, t)
            v = score_direction(context.q, a.score, w,
                                center_weight=method == "finite_MLE_advantage") / t
        else:
            v = np.zeros_like(a.b)
    return v, answer, kind, g


def m2_direction(context, method, design, fit):
    kind, separate = M2_GEOMETRY[method]
    a = context.raw
    g = np.stack([x.g for x in context.prefixes]) if separate else a.g[None, :]
    answer = fit(context.q, a.score, a.f, g.T, kind=kind)
    return answer.direction, answer, kind, g


def spectrum(q, matrix, rcond):
    s = np.linalg.svd(np.sqrt(q)[:, None] * matrix, compute_uv=False)
    retained = s[s > rcond * s[0]]
    d = matrix.shape[1]
    return {"rank": len(retained), "spectrum": np.pad(s**2, (0, d - len(s))).tolist(), "discarded": d-len(retained),
            "condition_retained": (retained[0]/retained[-1])**2 if len(retained) else None,
            "full_rank": len(retained) == d}


def group_diagnostics(q, m, threshold, rcond):
    ctr = m.score - q @ m.score
    return {"p": m.p, "cost_mean": m.mu, "variance_success": m.V/m.p if m.p > 0 else None,
            "zero_success": m.p == 0, "zero_success_variance": m.p > 0 and m.V <= threshold,
            "positive_cost_variation": m.V > threshold,
            "raw": spectrum(q, m.score, rcond), "center": spectrum(q, ctr, rcond)}


def context_diagnostics(ctx, design, per_prefix):
    t = design["thresholds"]
    tol, rcond = t["positive_effect_abs"], t["score_rcond"]
    result = group_diagnostics(ctx.q, ctx.raw, tol, rcond)
    if per_prefix:
        result["prefixes"] = [group_diagnostics(q, m, tol, rcond)
                              for q, m in zip(ctx.conditional, ctx.prefixes, strict=True)]
    return result


def full_metrics(q, pc, velocity, scale, budget, tol):
    grad_energy = float(q @ velocity**2)
    row = {"energy": grad_energy, "KL_quad": 0.5*grad_energy,
           "path_residual": float(q @ (velocity - pc.f)**2) if pc.p > 0 else None}
    row["KL_scaled"] = (0.5*(scale**2)*grad_energy) if scale is not None else None
    row["scaled_over"] = (row["KL_scaled"] > budget + tol) if scale is not None else None
    return row


def finite_tilt(q, velocity, scale):
    valid = q > 0
    ref = q[valid]
    log = scale * velocity[valid]
    m = np.max(log)
    total = np.sum(ref * np.exp(log - m))
    log_ratio = log - m - np.log(total)
    altered = ref * np.exp(log_ratio)
    p_new = np.zeros_like(q)
    p_new[valid] = altered
    return float(np.sum(altered * log_ratio)), p_new


def violation(values, kind, tol):
    if kind == "equal":
        return bool(np.any(np.abs(values) > tol))
    if kind == "nondecreasing":
        return bool(np.any(values < -tol))
    return None


def score_metrics(space, ctx, v, vel, kind, separate, scale, design):
    cut = design["thresholds"]
    tol = cut["positive_effect_abs"]
    budget = design["quadratic_full_KL_budget"]
    correct = float(ctx.raw.g @ v)
    gain = float(ctx.raw.b @ v / ctx.raw.p) if ctx.raw.p else None
    local = [float(m.g @ v) for m in ctx.prefixes]
    eval_vel = np.split(vel, space.boundaries)
    groups = [full_metrics(q, m, speed, scale, budget, cut["KL_excess_abs"])
              for q, m, speed in zip(ctx.conditional, ctx.prefixes, eval_vel, strict=True)]
    gains = [float(m.b @ v/m.p) if m.p else None for m in ctx.prefixes]
    for i, row in enumerate(groups):
        dp = local[i]
        row.update(gain=gains[i], correct=dp, negative=dp < -tol, negative_magnitude=max(-dp, 0.0), finite_KL=None,
                   constraint_violation=violation(np.array([dp]), kind, tol) if separate else None)
    fields = full_metrics(ctx.q, ctx.raw, vel, scale, budget, cut["KL_excess_abs"])
    values = np.array(local if separate else [correct])
    fields.update(gain=gain, correct=correct, negative=correct < -tol, negative_magnitude=max(-correct, 0.0),
                  constraint_violation=violation(values, kind, tol),
                  any_local_negative=bool(any(dp < -tol for dp in local)),
                  compensation=bool(correct >= -tol and any(dp < -tol for dp in local)),
                  prefix_mean_gain=float(space.nu @ gains) if all(x is not None for x in gains) else None,
                  prefixes=groups if len(groups)>1 else [],
                  scaled_gain=scale*gain if scale is not None and gain is not None else None,
                  scaled_correct=scale*correct if scale is not None else None, finite_KL=None, finite_p_change=None)
    if scale is not None:
        finite = [finite_tilt(q, speed, scale) for q, speed in zip(ctx.conditional, eval_vel, strict=True)]
        fields["finite_KL"] = float(space.nu @ [x[0] for x in finite])
        fields["finite_p_change"] = float(space.nu @ [(x[1] @ m.r - p.p)
                                                      for x, m, p in zip(finite, space.models, ctx.prefixes, strict=True)])
        for group, (delta, _p) in zip(fields["prefixes"], finite):
            group["finite_KL"] = delta
    return fields


def fit_record(item, context, gradients, kind, threshold):
    if item is None:
        return None
    rates = gradients @ item.direction
    active = np.flatnonzero((np.linalg.norm(gradients, axis=1) > threshold) & (np.abs(rates) <= threshold))
    return {"rank": item.rank, "chi": item.V_safe/context.raw.V if item.V_safe is not None and context.raw.V > threshold else None,
            "L_repr": item.L_repr, "L_constraint": item.L_constraint, "V_safe": item.V_safe,
            "energy_balance": item.L_metric_balance, "kkt": item.kkt,
            "energy_score_metric": item.fisher_energy, "energy_fit_metric": item.regularized_energy,
            "count_effective_constraints": item.kkt["nontrivial_constraints"],
            "active_boundary_indices": active.tolist() if kind != "free" else [],
            "constraint_rates_in_fit": rates.tolist() if kind != "free" else [],
            "no_descent": item.regularized_energy/context.raw.p <= threshold if context.raw.p else None}


def calculate_direction(space, contexts, method, design, fit, which, true_record):
    if which == "M1":
        def get(ctx):
            return m1_direction(ctx, method, design, fit, space.reward, space.cost)
        separate = False
    else:
        def get(ctx):
            return m2_direction(ctx, method, design, fit)
        separate = M2_GEOMETRY[method][1]
    A, B, population = contexts
    v, a_fit, kind, g_a = get(A)
    _, b_fit, _, g_b = get(B)
    vel = space.score @ v
    threshold = design["thresholds"]["positive_effect_abs"]
    a_energy = float(A.q @ vel**2)
    scale = np.sqrt(2*design["quadratic_full_KL_budget"]/a_energy) if a_energy > threshold**2 else None
    scores = {name: score_metrics(space, ctx, v, vel, kind, separate, scale, design)
              for name, ctx in zip(("A","B","pop"), contexts, strict=True)}
    return {"v": v.tolist(), "kind": kind, "scale": scale,
            "estimator_A": fit_record(a_fit, A, g_a, kind, threshold),
            "estimator_B": fit_record(b_fit, B, g_b, kind, threshold),
            "A_no_descent": ((A.raw.b @ v / A.raw.p) <= threshold) if A.raw.p else None,
            "scored": scores, "precise_optimum": true_record}
