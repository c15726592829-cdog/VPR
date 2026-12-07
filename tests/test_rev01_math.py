import pytest

from validation.RQ01_REV01.numerical_checks import derivative_checks
from vpr.frontier import SuccessCosts


def test_kl_frontier_first_and_second_derivatives():
    points = derivative_checks()["interior_checks"]
    assert all(row["first"]["expected"] > 0 > row["second"]["expected"] for row in points)
    for row in points:
        for derivative in ("first", "second"):
            measure = row[derivative]
            print(f"delta={row['delta']} {derivative} absolute residual={measure['absolute_error']:.10e} "
                  f"(tol={measure['absolute_tolerance']})")
            assert measure["absolute_error"] < measure["absolute_tolerance"]
    assert [row["first"]["expected"] for row in points] == sorted(
        (row["first"]["expected"] for row in points), reverse=True,
    )


def test_derivatives_exclude_zero_and_saturation():
    ref = SuccessCosts([3, 5, 11], [.25, .25, .50])
    zero = ref.solve(0.)
    assert zero.status == "zero_budget" and zero.frozen_u == zero.gain == 0
    saturated = ref.solve(ref.saturation_kl)
    assert saturated.status == "saturated"
    assert saturated.gain == pytest.approx(ref.solve(ref.saturation_kl + .5).gain)
    assert SuccessCosts([4, 4]).solve(.1).status == "constant_cost"
