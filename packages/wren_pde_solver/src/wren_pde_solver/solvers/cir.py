from typing import final, override

import numpy as np
from wren_common.math import dot_product

from wren_pde_solver.abc.solver import Solver
from wren_pde_solver.operators import divergence, gradient
from wren_pde_solver.pde import HomogeneousVectorAdvectionMatrixDiffusionPDE
from wren_pde_solver.pde_types import DType, NDArray, Vector


@final
class CIR(Solver[HomogeneousVectorAdvectionMatrixDiffusionPDE]):
    """Solver using the Courant-Isaacson-Rees (upwind) method."""

    @staticmethod
    def _upwind_advection(
        state: NDArray,
        velocity: Vector,
        spacial_step: Vector,
    ) -> NDArray:
        """Compute ∇⋅(𝐚 ⋅ u) using the CIR upwind differences."""
        total_advection: NDArray | None = None

        for axis, (a_i, dx_i) in enumerate(zip(velocity, spacial_step, strict=True)):
            if a_i == 0:
                continue

            if a_i > 0:
                diff = state - np.roll(state, shift=1, axis=axis)
            else:
                diff = np.roll(state, shift=-1, axis=axis) - state

            term = diff * (a_i / dx_i)
            total_advection = (
                term if total_advection is None else total_advection + term
            )

        if total_advection is None:
            return np.zeros_like(state)
        return total_advection

    def _compute_rhs(
        self,
        pde: HomogeneousVectorAdvectionMatrixDiffusionPDE,
        state: NDArray,
        spacial_step: Vector,
    ) -> NDArray:
        """Return du/dt using upwind advection and centered diffusion."""
        advection = np.asarray(pde.vector_advection, like=state)
        diffusion = np.asarray(pde.matrix_diffusion, like=state)

        # α = ∇⋅(𝐚 ⋅ u) via upwind scheme
        advection_term = self._upwind_advection(state, advection, spacial_step)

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

        # This explicit method multiplies the derivative by Δt to get Δu.
        return self._compute_rhs(pde, state, spacial_step) * time_step
