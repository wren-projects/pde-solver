import numpy as np
from wren_common.tests import TEST_SEED
from wren_pde_solver.boundary import ConstantDirichletBoundaryCondition
from wren_pde_solver.pde import HomogeneousNoAdvectionNoDiffusionPDE
from wren_pde_solver.solvers.cir import CIR
from wren_pde_solver.solvers.finite_differences import FiniteDifferences
from wren_pde_solver.solvers.runge_kutta import RungeKutta4


def test_empty_state_3_dims(solver: FiniteDifferences | CIR | RungeKutta4) -> None:
    """Test that in 3 dimensions with no diffusion nor advection."""
    PDE = HomogeneousNoAdvectionNoDiffusionPDE(3)
    initial_condition = np.random.default_rng(TEST_SEED).random((10, 10, 10))
    solved = solver(
        pde=PDE,
        initial_condition=initial_condition,
        spacial_step=np.ones(3) * 0.01,
        time_step=np.float64(0.01),
        target_time=np.float64(1),
        boundary_condition=ConstantDirichletBoundaryCondition(0),
    )
    np.testing.assert_allclose(solved, initial_condition)
