from typing import final, override

import numpy as np
from wren_common.math import dot_product

from wren_pde_solver.abc.solver import Solver
from wren_pde_solver.operators import divergence, gradient
from wren_pde_solver.pde import HomogeneousVectorAdvectionMatrixDiffusionPDE
from wren_pde_solver.pde_types import DType, NDArray, Vector


@final
class RungeKutta4(Solver[HomogeneousVectorAdvectionMatrixDiffusionPDE]):
    """Solver using the classical 4th-order Runge-Kutta (RK4) method."""

    def _compute_rhs(
        self,
        pde: HomogeneousVectorAdvectionMatrixDiffusionPDE,
        state: NDArray,
        spacial_step: Vector,
    ) -> NDArray:
        """Return the discretized time derivative du/dt at the given state."""
        advection = np.asarray(pde.vector_advection, like=state)
        diffusion = np.asarray(pde.matrix_diffusion, like=state)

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
        # Round tensor-train states before applying solver operations.
        _ = state.round()

        # Each k is an RHS (du/dt) evaluation at an RK4 stage state.
        k1 = self._compute_rhs(pde, state, spacial_step)
        half_step = time_step / 2.0
        k2 = self._compute_rhs(pde, state + k1 * half_step, spacial_step)
        k3 = self._compute_rhs(pde, state + k2 * half_step, spacial_step)
        k4 = self._compute_rhs(pde, state + k3 * time_step, spacial_step)

        # Combine the stage derivatives to get the state increment Δu.
        return (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (time_step / 6.0)
