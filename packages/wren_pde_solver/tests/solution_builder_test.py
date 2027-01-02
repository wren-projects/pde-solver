import numpy as np
import pytest
from wren_pde_solver.abc.boundary import BoundaryCondition
from wren_pde_solver.abc.pde import PDE
from wren_pde_solver.boundary import ConstantDirichletBoundaryCondition
from wren_pde_solver.pde import HomogeneousNoAdvectionScalarDiffusionPDE
from wren_pde_solver.pde_types import DType, NDArray, Vector
from wren_pde_solver.solution_builder import EMPTY_SOLUTION_BUILDER
from wren_pde_solver.solvers.cir import CIR
from wren_pde_solver.solvers.finite_differences import FiniteDifferences
from wren_pde_solver.solvers.runge_kutta import RungeKutta4


@pytest.mark.usefixtures("seeded_default_rng")
def test_builder_runs_and_returns_the_same_running_a_solver_directly_would(
    solver: FiniteDifferences | CIR | RungeKutta4,
) -> None:
    """Tests solver builder."""
    BC: BoundaryCondition = ConstantDirichletBoundaryCondition(0)
    IC: NDArray = np.random.default_rng().random(size=(20, 20, 18))
    PD: PDE = HomogeneousNoAdvectionScalarDiffusionPDE(3, scalar_diffusion=DType(10))
    dS: Vector = np.array([1, 1, 2])
    dT: DType = DType(0.1)
    TT: DType = DType(1)

    np.testing.assert_array_equal(
        EMPTY_SOLUTION_BUILDER.with_boundary_condition(BC)
        .with_initial_condition(IC)
        .with_pde(PD)
        .with_solver(solver)
        .with_spatial_step(dS)
        .with_time_step(dT)
        .with_target_time(TT)
        .compute(),
        solver(PD, IC, dS, BC, dT, TT),
    )


@pytest.mark.usefixtures("seeded_default_rng")
def test_builder_getters_work(solver: FiniteDifferences | CIR | RungeKutta4) -> None:
    """Tests solver builder getters."""
    BC: BoundaryCondition = ConstantDirichletBoundaryCondition(0)
    IC: NDArray = np.random.default_rng().random(size=(20, 20, 18))
    PD: PDE = HomogeneousNoAdvectionScalarDiffusionPDE(3, scalar_diffusion=DType(10))
    dS: Vector = np.array([1, 1, 2])
    dT: DType = DType(0.1)
    TT: DType = DType(1)
    assert EMPTY_SOLUTION_BUILDER.with_pde(PD).pde is PD
    assert EMPTY_SOLUTION_BUILDER.with_solver(solver).solver is solver
    assert EMPTY_SOLUTION_BUILDER.with_boundary_condition(BC).boundary_condition is BC
    assert EMPTY_SOLUTION_BUILDER.with_initial_condition(IC).initial_condition is IC
    assert EMPTY_SOLUTION_BUILDER.with_spatial_step(dS).spatial_step is dS
    assert EMPTY_SOLUTION_BUILDER.with_time_step(dT).time_step is dT
    assert EMPTY_SOLUTION_BUILDER.with_target_time(TT).target_time is TT


def test_builder_setters_create_copies() -> None:
    """
    Test builder.

    Test if builder withs fields it returns a new copy which didn't
    modify the original.
    """
    A = EMPTY_SOLUTION_BUILDER.with_target_time(DType(10))
    B = A.with_target_time(DType(20))
    assert A.target_time == 10
    assert B.target_time == 20


@pytest.mark.usefixtures("seeded_default_rng")
def type_test_dont_allow_build_unless_everything_is_set() -> None:
    """
    Test builder cannot be build.

    Note this is a pyright test, not a pytest one so it shouldn't start with 'test'.
    """
    BC: BoundaryCondition = ConstantDirichletBoundaryCondition(0)
    IC: NDArray = np.random.default_rng().random(size=(20, 20, 18))
    PD: PDE = HomogeneousNoAdvectionScalarDiffusionPDE(3, scalar_diffusion=DType(10))
    dS: Vector = np.array([1, 1, 2])
    dT: DType = DType(0.1)
    TT: DType = DType(1)

    # should be OK
    _ = (
        EMPTY_SOLUTION_BUILDER.with_boundary_condition(BC)
        .with_initial_condition(IC)
        .with_pde(PD)
        .with_solver(FiniteDifferences())
        .with_spatial_step(dS)
        .with_time_step(dT)
        .with_target_time(TT)
        .compute(),
    )

    # shouldn't be ok
    _a = (  # pyright: ignore[reportUnknownVariableType]
        EMPTY_SOLUTION_BUILDER.with_initial_condition(IC)  # pyright: ignore[reportUnknownMemberType]
        .with_pde(PD)
        .with_solver(FiniteDifferences())
        .with_spatial_step(dS)
        .with_time_step(dT)
        .with_target_time(TT)
        .compute(),  # pyright: ignore[reportAttributeAccessIssue]
    )
    _a = (  # pyright: ignore[reportUnknownVariableType]
        EMPTY_SOLUTION_BUILDER.with_boundary_condition(BC)  # pyright: ignore[reportUnknownMemberType]
        .with_pde(PD)
        .with_solver(FiniteDifferences())
        .with_spatial_step(dS)
        .with_time_step(dT)
        .with_target_time(TT)
        .compute(),  # pyright: ignore[reportAttributeAccessIssue]
    )
    _a = (  # pyright: ignore[reportUnknownVariableType]
        EMPTY_SOLUTION_BUILDER.with_boundary_condition(BC)  # pyright: ignore[reportUnknownMemberType]
        .with_initial_condition(IC)
        .with_solver(FiniteDifferences())
        .with_spatial_step(dS)
        .with_time_step(dT)
        .with_target_time(TT)
        .compute(),  # pyright: ignore[reportAttributeAccessIssue]
    )
    _a = (  # pyright: ignore[reportUnknownVariableType]
        EMPTY_SOLUTION_BUILDER.with_boundary_condition(BC)  # pyright: ignore[reportUnknownMemberType]
        .with_initial_condition(IC)
        .with_pde(PD)
        .with_spatial_step(dS)
        .with_time_step(dT)
        .with_target_time(TT)
        .compute(),  # pyright: ignore[reportAttributeAccessIssue]
    )
    _a = (  # pyright: ignore[reportUnknownVariableType]
        EMPTY_SOLUTION_BUILDER.with_boundary_condition(BC)  # pyright: ignore[reportUnknownMemberType]
        .with_initial_condition(IC)
        .with_pde(PD)
        .with_solver(FiniteDifferences())
        .with_time_step(dT)
        .with_target_time(TT)
        .compute(),  # pyright: ignore[reportAttributeAccessIssue]
    )
    _a = (  # pyright: ignore[reportUnknownVariableType]
        EMPTY_SOLUTION_BUILDER.with_boundary_condition(BC)  # pyright: ignore[reportUnknownMemberType]
        .with_initial_condition(IC)
        .with_pde(PD)
        .with_solver(FiniteDifferences())
        .with_spatial_step(dS)
        .with_target_time(TT)
        .compute(),  # pyright: ignore[reportAttributeAccessIssue]
    )
    _a = (  # pyright: ignore[reportUnknownVariableType]
        EMPTY_SOLUTION_BUILDER.with_boundary_condition(BC)  # pyright: ignore[reportUnknownMemberType]
        .with_initial_condition(IC)
        .with_pde(PD)
        .with_solver(FiniteDifferences())
        .with_spatial_step(dS)
        .with_time_step(dT)
        .compute(),  # pyright: ignore[reportAttributeAccessIssue]
    )
