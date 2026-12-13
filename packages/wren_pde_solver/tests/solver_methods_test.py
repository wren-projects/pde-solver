import numpy as np
import pytest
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
    k2 = rhs(state + k1 * (0.5 * time_step))
    k3 = rhs(state + k2 * (0.5 * time_step))
    k4 = rhs(state + k3 * time_step)
    expected_increment = (k1 + 2.0 * k2 + 2.0 * k3 + k4) * (time_step / 6.0)

    actual = solver._compute_time_step(  # pyright: ignore[reportPrivateUsage]
        pde, state, spatial_step, time_step
    )

    np.testing.assert_allclose(actual, expected_increment)
