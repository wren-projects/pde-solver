from typing import cast

import numpy as np
import pytest
from wren_common.tests import TEST_SEED
from wren_pde_solver.solvers.cir import CIR
from wren_pde_solver.solvers.finite_differences import FiniteDifferences
from wren_pde_solver.solvers.runge_kutta import RungeKutta4


@pytest.fixture
def seeded_default_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the default_rng inside the marked test case to use fixed seed."""
    # NOTE: we have to create a new RNG for each test case so they are independent,
    # since they run in non-deterministic order
    original = np.random.default_rng

    def seeded_rng(seed: int | None = None) -> np.random.Generator:
        return original(TEST_SEED if seed is None else seed)

    monkeypatch.setattr(np.random, "default_rng", seeded_rng)


@pytest.fixture(
    params=[FiniteDifferences, CIR, RungeKutta4],
    ids=["finite-differences", "cir", "runge-kutta-4"],
)
def solver(
    request: pytest.FixtureRequest,
) -> FiniteDifferences | CIR | RungeKutta4:
    """Provide each solver for shared public-interface tests."""
    solver_type = cast(
        type[FiniteDifferences] | type[CIR] | type[RungeKutta4], request.param
    )
    return solver_type()


__all__ = ["seeded_default_rng", "solver"]
