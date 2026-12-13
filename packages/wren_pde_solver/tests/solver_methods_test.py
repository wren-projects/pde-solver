from typing import cast

import numpy as np
import pytest
from wren_pde_solver.boundary import ConstantDirichletBoundaryCondition
from wren_pde_solver.operators import divergence, gradient
from wren_pde_solver.pde import HomogeneousVectorAdvectionMatrixDiffusionPDE
from wren_pde_solver.pde_types import DType, NDArray, Vector
from wren_pde_solver.solvers.cir import CIR
from wren_pde_solver.solvers.finite_differences import FiniteDifferences
from wren_pde_solver.solvers.runge_kutta import RungeKutta4


def _pde(
    velocity: float, diffusion: float
) -> HomogeneousVectorAdvectionMatrixDiffusionPDE:
    return HomogeneousVectorAdvectionMatrixDiffusionPDE(
        dims=1,
        vector_advection=np.array([velocity], dtype=DType),
        matrix_diffusion=np.array([[diffusion]], dtype=DType),
    )


@pytest.mark.parametrize(
    ("velocity", "expected_increment"),
    [
        (1.0, np.array([-0.25, -0.25, -0.25, -0.25])),
        (-1.0, np.array([0.25, 0.25, 0.25, -1.0])),
        (0.0, np.zeros(4)),
    ],
)
def test_cir_uses_upwind_direction(
    velocity: float, expected_increment: NDArray
) -> None:
    """CIR uses backward differences for positive speed and forward for negative."""
    state = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 0.0], dtype=DType)

    actual = CIR()._compute_time_step(  # pyright: ignore[reportPrivateUsage]
        _pde(velocity, diffusion=0.0),
        state,
        np.array([1.0], dtype=DType),
        DType(0.25),
    )

    np.testing.assert_allclose(actual[1:-1], expected_increment)


def test_cir_keeps_finite_difference_diffusion_term() -> None:
    """CIR changes advection discretization without dropping diffusion."""
    pde = _pde(velocity=0.0, diffusion=-1.0)
    state = np.array([0.0, 1.0, 3.0, 2.0, 0.0], dtype=DType)
    spatial_step = np.array([1.0], dtype=DType)
    time_step = DType(0.1)

    cir_increment = CIR()._compute_time_step(  # pyright: ignore[reportPrivateUsage]
        pde, state, spatial_step, time_step
    )
    finite_difference_increment = FiniteDifferences()._compute_time_step(  # pyright: ignore[reportPrivateUsage]
        pde, state, spatial_step, time_step
    )

    np.testing.assert_allclose(cir_increment, finite_difference_increment)


def test_runge_kutta_uses_classical_four_stage_update() -> None:
    """RK4 combines four RHS evaluations into one state increment."""
    solver = RungeKutta4()
    pde = _pde(velocity=0.0, diffusion=-1.0)
    state = np.array([0.0, 1.0, 0.0, 2.0, 0.0], dtype=DType)
    spatial_step: Vector = np.array([1.0], dtype=DType)
    time_step = DType(0.1)

    def rhs(value: NDArray) -> NDArray:
        return -divergence(
            np.asarray(pde.matrix_diffusion, like=value)
            * gradient(value, spatial_step),
            spatial_step,
        )

    k1 = rhs(state)
    half_step = time_step / 2.0
    k2 = rhs(state + k1 * half_step)
    k3 = rhs(state + k2 * half_step)
    k4 = rhs(state + k3 * time_step)
    expected_increment = (k1 + 2.0 * k2 + 2.0 * k3 + k4) * (time_step / 6.0)

    actual = solver._compute_time_step(  # pyright: ignore[reportPrivateUsage]
        pde, state, spatial_step, time_step
    )

    np.testing.assert_allclose(actual, expected_increment)


def test_runge_kutta_fourth_order_temporal_convergence() -> None:
    """Verify fourth-order convergence against a fine-step discrete reference."""
    n_points = 33
    dx = 1.0 / (n_points - 1)
    diffusivity = 0.1
    final_time = 0.5
    mode = 5

    x = np.linspace(0.0, 1.0, n_points, dtype=DType)
    initial_state = np.sin(mode * np.pi * x)
    pde = _pde(velocity=0.0, diffusion=-diffusivity)
    spatial_step = np.array([dx], dtype=DType)
    solver = RungeKutta4()

    def integrate(n_steps: int) -> NDArray:
        time_step = DType(final_time / n_steps)
        state = initial_state.copy()
        for _ in range(n_steps):
            increment = solver._compute_time_step(  # pyright: ignore[reportPrivateUsage]
                pde, state, spatial_step, time_step
            )
            state = state + increment
        return state

    # Compare against a fine-step integration of the same spatially discretized
    # ODE, isolating temporal error from the spatial discretization error.
    expected_solution = integrate(2560)

    errors: list[float] = []
    for n_steps in (10, 20, 40):
        actual = integrate(n_steps)
        errors.append(
            cast(float, np.linalg.norm(actual - expected_solution) * np.sqrt(dx))
        )

    order_1 = cast(float, np.log2(errors[0] / errors[1]))
    order_2 = cast(float, np.log2(errors[1] / errors[2]))
    assert order_1 > 3.8
    assert order_2 > 3.8


def test_cir_remains_monotone_in_advection_dominated_regime() -> None:
    """CIR suppresses negative oscillations produced by centered advection."""
    n_points = 65
    dx = 1.0 / (n_points + 1)
    velocity = 1.0
    diffusivity = 1e-4
    time_step = DType(0.25 * dx / velocity)
    n_steps = 40

    x = np.arange(1, n_points + 1, dtype=DType) * dx
    initial_state = np.exp(-200.0 * (x - 0.3) ** 2)
    pde = _pde(velocity=velocity, diffusion=-diffusivity)
    boundary_condition = ConstantDirichletBoundaryCondition(0.0)
    spatial_step = np.array([dx], dtype=DType)

    def solve(solver: CIR | FiniteDifferences) -> NDArray:
        return solver(
            pde=pde,
            initial_condition=initial_state.copy(),
            spacial_step=spatial_step,
            boundary_condition=boundary_condition,
            time_step=time_step,
            target_time=DType(n_steps * time_step),
        )

    finite_difference_solution = solve(FiniteDifferences())
    cir_solution = solve(CIR())

    assert np.min(finite_difference_solution) < -1e-2
    assert np.min(cir_solution) >= -1e-12
