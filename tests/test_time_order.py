from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from wren_common.types import NDArray
from wren_pde_solver import boundary, partial_differential_equations
from wren_pde_solver.solution_builder import EMPTY_SOLUTION_BUILDER
from wren_pde_solver.solvers.finite_differences import FiniteDifferences
from wren_ttd import TTD

from pde.compare.order import compute_time_order


def _identity[T](x: T) -> T:
    return x


@pytest.mark.parametrize("constructor", [TTD, _identity])
def test_time_order_returns_something(
    constructor: Callable[[NDArray[Any]], NDArray[Any] | TTD[Any]],
) -> None:
    """Test spacial order returns something that remotely makes sense."""

    def fun(x: NDArray[Any], y: NDArray[Any]) -> NDArray[Any]:
        return np.e ** (-(x**2 + y**2))

    X_grid, Y_grid = np.meshgrid(np.linspace(-3, 3, 121), np.linspace(-3, 3, 121))
    IC = constructor(fun(X_grid, Y_grid))
    solver = (
        EMPTY_SOLUTION_BUILDER.with_spatial_step(np.array([0.1, 0.1]))
        .with_pde(
            partial_differential_equations.HomogeneousNoAdvectionScalarDiffusionPDE(
                2, np.float64(-2)
            )
        )
        .with_boundary_condition(boundary.ConstantDirichletBoundaryCondition(0))
        .with_initial_condition(IC)
        .with_solver(FiniteDifferences())
        .with_time_step(np.float64(0.001))
        .with_target_time(np.float64(1))
    )

    assert 0.9 < compute_time_order(solver) < 1.1


def test_time_order_with_ttd_returns_something() -> None:
    """Test time order returns something that remotely makes sense."""

    def fun(x: NDArray[Any], y: NDArray[Any]) -> NDArray[Any]:
        return np.e ** (-(x**2 + y**2))

    X_grid, Y_grid = np.meshgrid(np.linspace(-3, 3, 121), np.linspace(-3, 3, 121))
    IC = TTD(fun(X_grid, Y_grid))

    solver = (
        EMPTY_SOLUTION_BUILDER.with_spatial_step(np.array([0.1, 0.1]))
        .with_pde(
            partial_differential_equations.HomogeneousNoAdvectionScalarDiffusionPDE(
                2, np.float64(-2)
            )
        )
        .with_boundary_condition(boundary.ConstantDirichletBoundaryCondition(0))
        .with_initial_condition(IC)
        .with_solver(FiniteDifferences())
        .with_time_step(np.float64(0.001))
        .with_target_time(np.float64(1))
    )

    assert 0.9 < compute_time_order(solver) < 1.1
