from typing import cast

import numpy as np
from numpy.typing import NDArray
from wren_pde_solver import PDE, CompleteSolutionBuilder
from wren_pde_solver.pde_types import DType
from wren_ttd import TTD


def compute_spacial_order[T: PDE, S: NDArray[DType] | TTD[DType]](
    solver_builder: CompleteSolutionBuilder[T, S],
) -> float:
    """
    Compute the order of a given solver in a given problem using step doubling.

    Parameters
    ----------
    solver_builder : SolverBuilderReady
        An InnerSolverBuilder (created via SolverBuilder) with all its arguments set.
        This specifies exactly how the solver is to be run. This function then takes
        the spacial_step and doubles/halfs it to find the order of the method in space.
        Note the initial condition needs to have each dimension size to be 1 mod 4.

    Returns
    -------
    float
        The spacial order of the method.

    Notes
    -----
    Let f(dx) be a method with spacial step dx. Let g be the true solution.
    e(dx) = g - f(dx) is called the error of the method (as a function of spacial step).
    For many methods, e behaves like a polynom of dx. We call the order of this polynom
    the spacial order of f.

    """
    dims = solver_builder.initial_condition.ndim

    assert all(n % 4 == 1 for n in solver_builder.initial_condition.shape), (
        "Initial condition shape is required to be of the size 1 mod 4 in each"
        "dimension."
    )

    # We now need to gather the different computations at the same points
    # (i.e. at the grid points the least-fine solver uses)

    TAKE_EVERY_FOURTH_ELEMENT = (np.s_[::4],) * dims
    TAKE_EVERY_SECOND_ELEMENT = (np.s_[::2],) * dims
    BORDER_SIZE = 3
    STRIP_BORDERS = (np.s_[BORDER_SIZE:-BORDER_SIZE],) * dims

    solutionA = cast(S, solver_builder.compute()[TAKE_EVERY_FOURTH_ELEMENT])

    solver_builder = solver_builder.with_spatial_step(
        solver_builder.spatial_step * 2
    ).with_initial_condition(
        cast(S, solver_builder.initial_condition[TAKE_EVERY_SECOND_ELEMENT])
    )

    solutionB = cast(S, (solver_builder.compute())[TAKE_EVERY_SECOND_ELEMENT])

    solver_builder = solver_builder.with_spatial_step(
        solver_builder.spatial_step * 2
    ).with_initial_condition(
        cast(S, solver_builder.initial_condition[TAKE_EVERY_SECOND_ELEMENT])
    )

    solutionC = solver_builder.compute()

    # don't forget to remove boundaries cause they can be very messy
    a = solutionA[STRIP_BORDERS]
    b = solutionB[STRIP_BORDERS]
    c = solutionC[STRIP_BORDERS]

    return cast(float, -np.log2(np.linalg.norm(a - b) / np.linalg.norm(b - c)))


def compute_time_order[T: PDE, S: NDArray[DType] | TTD[DType]](
    solver_builder: CompleteSolutionBuilder[T, S],
) -> float:
    """
    Compute the order of a given solver in a given problem using step doubling.

    Parameters
    ----------
    solver_builder : SolverBuilderReady
        An InnerSolverBuilder (created via SolverBuilder) with all its arguments set.
        This specifies exactly how the solver is to be run. This function then takes
        the time_step and doubles/halfs it to find the order of the method in time.

    Returns
    -------
    float
        The time order of the method.

    Notes
    -----
    Let f(dt) be a method with time step dt. Let g be the true solution.
    e(dt) = g - f(dt) is called the error of the method (as a function of time step).
    For many methods, e behaves like a polynom of dt. We call the order of this polynom
    the time order of f.

    """
    # We now need to gather the different computations at the same points
    # (i.e. at the grid points the least-fine solver uses)
    solutionA = solver_builder.compute()
    solutionB = solver_builder.with_time_step(solver_builder.time_step * 2).compute()
    solutionC = solver_builder.with_time_step(solver_builder.time_step * 4).compute()

    # don't forget to remove boundaries cause they can be very messy

    return cast(
        float,
        -np.log2(
            np.linalg.norm(solutionA - solutionB)
            / np.linalg.norm(solutionB - solutionC)
        ),
    )
