"""Finite-support conditional-KL frontier and exponential tilt."""

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class FrontierPoint:
    status: str
    target_kl: float
    saturation_kl: float
    conditional_kl: float
    gain: float
    relative_gain: float | None
    frozen_u: float
    applied_fit_kl: float

    def to_dict(self):
        return asdict(self)


class SuccessCosts:
    def __init__(self, costs, probabilities=None):
        self.cost = np.asarray(costs, dtype=float)
        if self.cost.ndim != 1 or not self.cost.size:
            raise ValueError("Expected a nonempty cost vector.")
        if not np.all(np.isfinite(self.cost) & (self.cost >= 0)):
            raise ValueError("Costs must be finite and nonnegative.")
        mass = np.ones_like(self.cost) if probabilities is None else np.asarray(probabilities, dtype=float)
        if mass.shape != self.cost.shape or not np.all(np.isfinite(mass) & (mass > 0)):
            raise ValueError("Expected one positive reference mass per supported path.")
        self.log_q = np.log(mass)
        self.log_q -= logsumexp(self.log_q)
        self.q = np.exp(self.log_q)
        self.minimum = float(self.cost.min())
        self.shifted = self.cost - self.minimum
        self.minimum_mask = self.shifted == 0
        self.saturation_kl = max(0., -float(logsumexp(self.log_q[self.minimum_mask])))
        self.mean = float(self.q @ self.cost)
        self.variance = float(self.q @ (self.cost - self.mean) ** 2)

    def tilt(self, u):
        if not math.isfinite(u) or u < 0:
            raise ValueError("The applied tilt must be finite and nonnegative.")
        with np.errstate(over="ignore"):
            logits = self.log_q - u * self.shifted
        log_q_u = logits - logsumexp(logits)
        q_u = np.exp(log_q_u)
        positive = q_u > 0
        kl = max(0., float(q_u[positive] @ (log_q_u[positive] - self.log_q[positive])))
        # Center the gain at the minimum instead of subtracting two large means.
        gain = max(0., float((self.q - q_u) @ self.shifted))
        return q_u, kl, gain

    def _solve_u(self, kl_target):
        # Discount the smallest positive gap by at least exp(-1) at the first bound.
        upper = 1. / float(self.shifted[~self.minimum_mask].min())
        if not math.isfinite(upper):
            raise ArithmeticError("Cost resolution is too fine for a finite tilt.")
        for _ in range(64):
            if self.tilt(upper)[1] >= kl_target:
                break
            upper *= 2.
            if not math.isfinite(upper):
                raise ArithmeticError("No finite upper bracket for the requested KL.")
        else:
            raise ArithmeticError("Failed to bracket the conditional KL.")
        lower = 0.
        for _ in range(90):
            middle = (lower + upper) / 2.
            if self.tilt(middle)[1] <= kl_target:
                lower = middle
            else:
                upper = middle
        return lower

    def frontier_weights(self, point):
        if point.status == "saturated":
            logits = np.where(self.minimum_mask, self.log_q, -np.inf)
            return np.exp(logits - logsumexp(logits))
        return self.tilt(point.frozen_u)[0]

    def solve(self, budget):
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("Budget must be finite and nonnegative.")
        status, u, kl, gain = "zero_budget", 0., 0., 0.
        if self.minimum_mask.all():
            status = "constant_cost"
        elif budget > 0 and budget >= self.saturation_kl:
            status = "saturated"
            # Report the exact in-sample endpoint and separately freeze a finite
            # proxy for independent evaluation, whose minimum may be different.
            kl = self.saturation_kl
            gain = float(self.q @ self.shifted)
            proxy = kl - min(1e-10, kl / 2.)
            u = self._solve_u(proxy) if proxy > 0 else 0.
        elif budget:
            status = "interior"
            u = self._solve_u(budget)
            _, kl, gain = self.tilt(u)
        relative = gain / self.mean if self.mean else None
        return FrontierPoint(status, budget, self.saturation_kl, kl, gain, relative, u, self.tilt(u)[1])
