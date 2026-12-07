import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, rel_entr

from vpr.frontier import SuccessCosts


def test_tilt_normalization_cost_and_kl_monotonicity():
    ref = SuccessCosts([1, 4, 7], [.2, .3, .5])
    samples = [ref.tilt(u) for u in [0., .05, .1, .2, .5, 1., 3., 10.]]
    normalization_error = max(abs(w.sum() - 1) for w, _, _ in samples)
    assert normalization_error < 1e-14
    assert np.all(np.diff([k for _, k, _ in samples]) > 0.)
    assert np.all(np.diff([g for _, _, g in samples]) > 0.)
    print(f"normalization residual={normalization_error:.3e} (tol=1e-14)")


def test_cost_derivative_negative_variance():
    ref = SuccessCosts([1, 4, 7], [.2, .3, .5])
    u, h = .3, 1e-5
    weights, _, _ = ref.tilt(u)
    variance = weights @ ((ref.cost - weights @ ref.cost) ** 2)
    derivative = (ref.tilt(u+h)[0] @ ref.cost - ref.tilt(u-h)[0] @ ref.cost) / (2*h)
    err = abs(derivative + variance)
    print(f"cost derivative residual={err:.3e} (tol=1e-7)")
    assert err < 1e-7


def test_primal_dual_bisection_match():
    ref = SuccessCosts([2., 3., 9., 11.], [.1, .2, .3, .4])
    budget = .2
    point = ref.solve(budget)
    primal = minimize(
        lambda w: w @ ref.cost, ref.q.copy(), method="SLSQP",
        bounds=[(1e-12, 1.)] * len(ref.q),
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1.},
            {"type": "ineq", "fun": lambda w: budget - rel_entr(w, ref.q).sum()},
        ],
        options={"ftol": 1e-12},
    )
    assert primal.success, primal.message

    def dual(log_eta):
        eta = np.exp(log_eta)
        return ref.mean + eta * (logsumexp(ref.log_q - ref.cost / eta) + budget)

    optimum = minimize_scalar(dual, bounds=(-10, 12), method="bounded")
    assert optimum.success
    errors = abs(point.gain - (ref.mean - primal.fun)), abs(point.gain - optimum.fun)
    assert max(errors) < 1e-8
    assert abs(point.conditional_kl - budget) < 1e-12
    print(f"direct primal residual={errors[0]:.3e}; scalar dual residual={errors[1]:.3e} (tol=1e-8)")


def test_small_kl_expansion_has_order_delta_error():
    ref = SuccessCosts([2, 4, 12], [.1, .4, .5])
    errors = [abs(ref.solve(d).gain - np.sqrt(2 * ref.variance * d)) / d for d in (1e-4, 1e-5, 1e-6)]
    assert max(errors) < 2.
    print(f"max small-KL remainder divided by delta={max(errors):.6g} tokens (tol=2)")


@pytest.mark.parametrize("budget", [0., .1, 3.])
def test_constant_zero_and_nonzero_mean(budget):
    assert SuccessCosts([3, 3]).solve(budget).relative_gain == 0.
    assert SuccessCosts([0, 0]).solve(budget).relative_gain is None


def test_zero_budget_and_saturation_with_tied_minima():
    ref = SuccessCosts([2, 2, 7], [.1, .3, .6])
    zero = ref.solve(0.)
    assert zero.status == "zero_budget"
    assert zero.gain == zero.conditional_kl == zero.frozen_u == 0.
    threshold = -np.log(.4)
    edge = ref.solve(threshold + 1e-12)
    wide = ref.solve(4)
    assert edge.status == wide.status == "saturated"
    assert edge.saturation_kl == pytest.approx(threshold)
    assert edge.gain == wide.gain == pytest.approx(3.)
    assert abs(edge.applied_fit_kl - threshold) < 2e-10
    assert np.isfinite(edge.frozen_u) and edge.frozen_u == wide.frozen_u


def test_large_u_and_validation():
    tilts, kl, gain = SuccessCosts([100, 400, 512], [.01, .49, .5]).tilt(1e308)
    assert np.allclose(tilts, [1., 0., 0.])
    assert kl == pytest.approx(-np.log(.01))
    assert np.isfinite(gain)
    with pytest.raises(ValueError):
        SuccessCosts([])
    with pytest.raises(ValueError):
        SuccessCosts([1, 2], [.5, 0.])
    with pytest.raises(ValueError):
        SuccessCosts([1, 2]).solve(float("nan"))
