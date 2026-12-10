"""Fixed-support finite exponential families and independent CPU autodifferentiation."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, xlogy

from .geometry import moments


@dataclass(frozen=True)
class Model:
    q: np.ndarray
    r: np.ndarray
    cost: np.ndarray
    feature: np.ndarray

    @classmethod
    def from_dict(cls, spec):
        return cls(np.array(spec["q"], dtype=float), np.array(spec["R"], dtype=float),
                   np.array(spec["C"], dtype=float), np.array(spec["features"], dtype=float))

    def law(self, theta):
        log = np.log(self.q) + self.feature @ theta
        return np.exp(log - logsumexp(log))

    def score(self):
        return self.feature - self.q @ self.feature

    def subset(self, dimension):
        return Model(self.q, self.r, self.cost, self.feature[:, :dimension])

    def moments(self):
        return moments(self.q, self.r, self.cost, self.score())


def success_statistics(q, r, cost):
    p = float(q @ r)
    return p, float(q @ (r * cost) / p) if p > 0. else None


def tilt_weights(q, r, cost, u):
    weights = np.ones(len(q))
    success = r == 1.
    if np.any(success):
        log = -u * cost[success]
        scaled = np.exp(log - log.max())
        weights[success] = scaled / np.average(scaled, weights=q[success])
    return weights


def kld(q, base):
    return float(np.sum(xlogy(q, q / base)))


def autograd(model):
    """Torch is used only for tiny FP64 CPU tensors, without model weights or training."""
    import torch

    def t(x):
        return torch.tensor(x, dtype=torch.float64, device="cpu")

    theta = torch.zeros(model.feature.shape[1], dtype=torch.float64, device="cpu", requires_grad=True)
    baseline, basis, reward, cost = t(model.q), t(model.feature), t(model.r), t(model.cost)

    def log_probs(z):
        return torch.log_softmax(baseline.log() + basis @ z, dim=0)

    def full_kl(z):
        dense = log_probs(z)
        return dense.exp() @ (dense - baseline.log())

    def success(z):
        return log_probs(z).exp() @ reward

    def mean_success(z):
        q = log_probs(z).exp()
        return (q @ (reward * cost)) / (q @ reward)

    J = torch.autograd.functional.jacobian
    H = torch.autograd.functional.hessian
    return {
        "score": J(log_probs, theta).detach().numpy(),
        "F": H(full_kl, theta).detach().numpy(),
        "g": J(success, theta).detach().numpy(),
        "mu_grad": J(mean_success, theta).detach().numpy() if model.q @ model.r > 0. else None,
        "backend": torch.__version__, "device": str(theta.device),
    }


def compare_diff(model, v, step):
    q_plus, q_minus = model.law(step * v), model.law(-step * v)
    p_plus, c_plus = success_statistics(q_plus, model.r, model.cost)
    p_minus, c_minus = success_statistics(q_minus, model.r, model.cost)
    return {
        "p_prime": (p_plus - p_minus) / (2 * step),
        "mu_prime": (c_plus - c_minus) / (2 * step) if c_plus is not None else None,
        "KL_curvature": (kld(q_plus, model.q) + kld(q_minus, model.q)) / step ** 2,
    }


def make_nested(spec, rng):
    q = np.asarray(spec["q"], dtype=float)
    n = len(q)
    # A single basis bank supplies every nested dimension.
    initial = np.column_stack([np.sqrt(q), rng.normal(size=(n, n - 1))])
    basis, _ = np.linalg.qr(initial)
    feature = basis[:, 1:] / np.sqrt(q)[:, None]
    return Model(q, np.asarray(spec["R"], dtype=float), np.asarray(spec["C"], dtype=float), feature)
