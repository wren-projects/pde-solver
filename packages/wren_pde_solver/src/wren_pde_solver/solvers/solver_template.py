from typing import final, override

import numpy as np
from wren_common.math import dot_product

from wren_pde_solver.abc.solver import Solver
from wren_pde_solver.operators import divergence, gradient
from wren_pde_solver.pde import HomogeneousVectorAdvectionMatrixDiffusionPDE
from wren_pde_solver.pde_types import DType, NDArray, Vector


@final
class SolverTemplate(Solver[HomogeneousVectorAdvectionMatrixDiffusionPDE]):
    """
    Starting point for adding a solver for this PDE family.

    Copy this module into a descriptively named module under ``solvers/``, rename
    the class, and replace the forward-Euler update in ``_compute_time_step`` with
    the numerical method being implemented. Keep the return value as the state
    increment for one time step; ``Solver.__call__`` applies that increment and
    the boundary condition.

    Import the new class from its module in applications, and add tests under the
    package's ``tests/`` directory. Tests should cover the numerical update and,
    where applicable, compare a solved case against an analytical solution.

    Relevant tests to extend:
    - ``solver_methods_test.py`` for the method-specific time-step calculation.
    - ``core_solver_test.py`` for the public interface on a zero-operator PDE.
    - ``solutions_test.py`` for analytical and cross-solver comparisons.
    - ``solution_builder_test.py`` for builder integration.

    Run these focused checks with
    ``uv run pytest packages/wren_pde_solver/tests/solver_methods_test.py
    packages/wren_pde_solver/tests/core_solver_test.py
    packages/wren_pde_solver/tests/solutions_test.py
    packages/wren_pde_solver/tests/solution_builder_test.py``.
    """

    def _compute_rhs(
        self,
        pde: HomogeneousVectorAdvectionMatrixDiffusionPDE,
        state: NDArray,
        spacial_step: Vector,
    ) -> NDArray:
        """Return the discretized time derivative du/dt for the current state."""
        advection = np.asarray(pde.vector_advection, like=state)
        diffusion = np.asarray(pde.matrix_diffusion, like=state)

        # PDE format:
        #   uₜ + ∇⋅(𝐚 ⋅ u) + ∇⋅(𝐁 ⋅ ∇u) = 0
        #   uₜ = -(∇⋅(𝐚 ⋅ u) + ∇⋅(𝐁 ⋅ ∇u))

        # α = ∇⋅(𝐚 ⋅ u)
        advection_flux = np.tensordot(advection, state, axes=0)
        advection_term = divergence(advection_flux, spacial_step)

        # β = ∇⋅(𝐁 ⋅ ∇u)
        state_gradient = gradient(state, spacial_step)
        diffusion_flux = dot_product(diffusion, state_gradient)
        diffusion_term = divergence(diffusion_flux, spacial_step)

        return -(advection_term + diffusion_term)

    @override
    def _compute_time_step(
        self,
        pde: HomogeneousVectorAdvectionMatrixDiffusionPDE,
        state: NDArray,
        spacial_step: Vector,
        time_step: DType,
    ) -> NDArray:
        # This template uses forward Euler; other methods can use _compute_rhs
        # for each stage and combine the stage derivatives.

        # Keep this call so tensor-train states are rounded before solver operations.
        _ = state.round()

        # Forward Euler increment: Δu = (du/dt) * Δt.
        return self._compute_rhs(pde, state, spacial_step) * time_step
