from typing import final, override

import numpy as np
from wren_common.math import dot_product

from wren_pde_solver.abc.solver import Solver
from wren_pde_solver.operators import divergence, gradient
from wren_pde_solver.pde import HomogeneousVectorAdvectionMatrixDiffusionPDE
from wren_pde_solver.pde_types import DType, NDArray, Vector


@final
class FiniteDifferences(Solver[HomogeneousVectorAdvectionMatrixDiffusionPDE]):
    """Solver using the Finite Differences method."""

    def _compute_rhs(
        self,
        pde: HomogeneousVectorAdvectionMatrixDiffusionPDE,
        state: NDArray,
        spacial_step: Vector,
    ) -> NDArray:
        """Return the discretized time derivative du/dt for the current state."""
        advection = np.asarray(pde.vector_advection, like=state)
        diffusion = np.asarray(pde.matrix_diffusion, like=state)

        # The PDE is uₜ + ∇⋅(𝐚 ⋅ u) + ∇⋅(𝐁 ⋅ ∇u) = 0.
        # α = ∇⋅(𝐚 ⋅ u), using centered finite differences.
        advection_flux = np.tensordot(advection, state, axes=0)
        advection_term = divergence(advection_flux, spacial_step)

        # β = ∇⋅(𝐁 ⋅ ∇u), also using centered finite differences.
        state_gradient = gradient(state, spacial_step)
        diffusion_flux = dot_product(diffusion, state_gradient)
        diffusion_term = divergence(diffusion_flux, spacial_step)

        # Rearranging the PDE gives du/dt = -(α + β).
        return -(advection_term + diffusion_term)

    @override
    def _compute_time_step(
        self,
        pde: HomogeneousVectorAdvectionMatrixDiffusionPDE,
        state: NDArray,
        spacial_step: Vector,
        time_step: DType,
    ) -> NDArray:
        # Round tensor-train states before applying solver operations.
        _ = state.round()

        # Forward Euler increment: Δu = (du/dt) * Δt.
        return self._compute_rhs(pde, state, spacial_step) * time_step
