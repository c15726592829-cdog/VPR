"""Weighted score-space projection, including rank-deficient and constrained cases."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Moments:
    p: float
    mu: float | None
    f: np.ndarray
    score: np.ndarray
    F: np.ndarray
    b: np.ndarray
    g: np.ndarray
    V: float


def moments(q, reward, cost, score, *, center=False):
    p = float(q @ reward)
    mu = float(q @ (reward * cost) / p) if p > 0. else None
    f = reward * (mu - cost) if mu is not None else np.zeros(len(q))
    z = score - q @ score if center else score
    return Moments(p, mu, f, z, (z.T * q) @ z, z.T @ (q * f),
                   z.T @ (q * reward), float(q @ (f ** 2)))


@dataclass(frozen=True)
class Projection:
    direction: np.ndarray
    whitened: np.ndarray
    rank: int
    singular_values: np.ndarray
    fisher_energy: float
    regularized_energy: float
    alignment: float
    residual: float
    L_repr: float | None
    L_constraint: float | None
    V_safe: float | None
    L_metric_balance: float | None
    kkt: dict


def _equality(free, rows, rcond):
    if not len(rows):
        return free.copy(), np.zeros(0), 0
    u, s, vh = np.linalg.svd(rows, full_matrices=False)
    rank = int(np.sum(s > rcond * s[0]))
    basis = vh[:rank]
    components = basis @ free
    return free - basis.T @ components, u[:, :rank] @ (components / s[:rank]), rank


def _cone(free, rows, rcond, tol):
    """Exact active-set enumeration for the registered small number of constraints."""
    if np.all(rows @ free >= -tol):
        return free.copy(), np.zeros(len(rows))
    best = None
    for count in range(1, min(rows.shape) + 1):
        for active in combinations(range(len(rows)), count):
            wh, multipliers, rank = _equality(free, rows[list(active)], rcond)
            if rank != count or np.min(rows @ wh) < -tol or np.max(multipliers) > tol:
                continue
            loss = float(np.linalg.norm(wh - free) ** 2)
            if best is None or loss < best[0]:
                all_multipliers = np.zeros(len(rows))
                all_multipliers[list(active)] = multipliers
                best = loss, wh, all_multipliers
    if best is None:
        raise ArithmeticError("No numerically feasible KKT active set.")
    return best[1], best[2]


def project(q, score, f, gradients=None, *, kind="free", damping=0., rcond=1e-10, tol=1e-10,
            rank_diagnostics=False):
    """Use SVD of the weighted score matrix to avoid squaring its condition number."""
    if kind not in {"free", "equal", "nondecreasing"} or damping < 0.:
        raise ValueError("Unknown constraint or negative damping.")
    observed = np.sqrt(q)[:, None] * score
    target = np.sqrt(q) * f
    dimension = score.shape[1]
    design = np.vstack([observed, np.sqrt(damping) * np.eye(dimension)]) if damping else observed
    response = np.r_[target, np.zeros(dimension)] if damping else target
    u, s, vh = np.linalg.svd(design, full_matrices=False)
    keep = s > rcond * s[0] if len(s) else np.zeros(0, dtype=bool)
    rank = int(keep.sum())
    whitening = vh[keep].T / s[keep]
    free = u[:, keep].T @ response
    g = np.empty((dimension, 0)) if gradients is None else np.asarray(gradients)
    g = g[:, None] if g.ndim == 1 else g
    if g.ndim != 2 or g.shape[0] != dimension:
        raise ValueError("Constraints must have one gradient per column.")
    constraints = g.T @ whitening
    if kind == "free":
        constraints = constraints[:0]
        constraint_ids = np.empty(0, dtype=int)
    else:
        norm = np.linalg.norm(constraints, axis=1)
        nontrivial = norm > tol
        constraints = constraints[nontrivial] / norm[nontrivial, None]
        constraint_ids = np.flatnonzero(nontrivial)
    if kind == "nondecreasing":
        wh, lambdas = _cone(free, constraints, rcond, tol)
    else:
        wh, lambdas, _ = _equality(free, constraints, rcond)
    v = whitening @ wh
    actual = observed @ v
    actual_dot_target = float(actual @ target)
    res = float(np.linalg.norm(actual - target) ** 2)
    represented = design @ (whitening @ free)
    repr_loss = float(np.linalg.norm(response - represented) ** 2)
    constraint_loss = float(np.linalg.norm(wh - free) ** 2)
    metric_energy = float(wh @ wh)
    resid_constraints = constraints @ wh
    primal = (max(0., -float(np.min(resid_constraints, initial=0.))) if kind == "nondecreasing"
              else float(np.max(np.abs(resid_constraints), initial=0.)))
    kkt = {
        "whitened_stationarity": float(np.linalg.norm(wh - free + constraints.T @ lambdas)),
        "whitened_primal": primal,
        "whitened_complementarity": float(np.max(np.abs(lambdas * resid_constraints), initial=0.)),
        "whitened_dual_sign": float(np.max(lambdas, initial=0.)) if kind == "nondecreasing" else 0.,
        "objective_identity": abs(actual_dot_target - metric_energy),
        "actual_constraint_derivatives": (g.T @ v).tolist(),
        "nontrivial_constraints": len(constraints),
    }
    if rank_diagnostics:
        s_constraints = np.linalg.svd(constraints, compute_uv=False) if len(constraints) else np.empty(0)
        constraint_rank = int(np.sum(s_constraints > rcond * s_constraints[0])) if len(s_constraints) else 0
        tight = (constraint_ids[np.abs(resid_constraints) <= tol] if kind == "nondecreasing" else constraint_ids)
        kkt.update(constraint_rank=constraint_rank, retained_constraint_ids=constraint_ids.tolist(),
                   active_constraint_ids=tight.tolist(),
                   nonzero_dual_constraint_ids=constraint_ids[np.abs(lambdas) > tol].tolist())
    return Projection(v, wh, rank, s, float(actual @ actual), metric_energy, actual_dot_target, res,
                      None if damping else repr_loss, None if damping else constraint_loss,
                      None if damping else metric_energy,
                      None if damping else float(target @ target - repr_loss - constraint_loss - metric_energy), kkt)


def score_direction(q, score, weight, *, center_weight=False):
    """Initial fixed-target MLE score, with optional empirical baseline subtraction."""
    return score.T @ (q * (weight - 1. if center_weight else weight))
