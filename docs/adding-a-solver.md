# Adding a Solver Method

This guide describes how to add a time-stepping method to the
`wren_pde_solver` package. A solver is a class that advances a discretized PDE
state; it is not the state or solution data itself.

## 1. Start from the solver template

Copy
[`solver_template.py`](../packages/wren_pde_solver/src/wren_pde_solver/solvers/solver_template.py)
to a descriptively named module in the same `solvers/` directory, for example
`my_method.py`. Rename `SolverTemplate` to the name of the method and keep the
imports and type annotations consistent with the new implementation.

The template specializes `Solver` for
`HomogeneousVectorAdvectionMatrixDiffusionPDE`. Keep that PDE type if the
method supports it; otherwise, specialize `Solver` for the most general PDE
type the method can correctly handle. Solver/PDE compatibility is expressed
through this generic type.

## 2. Implement one time-step increment

Implement `_compute_time_step` with the signature and return type shown in the
template. Its result must be the state **increment** for one time step,
`Δu`, not the updated state `u + Δu`. The base
[`Solver`](../packages/wren_pde_solver/src/wren_pde_solver/abc/solver.py)
handles the time loop, applies the boundary condition to each increment, and
adds it to the current state.

For methods that evaluate the spatial right-hand side, factor that work into a
helper such as `_compute_rhs`. The template shows how to form the advection
and diffusion terms using the shared `gradient` and `divergence` operators.
For a multi-stage method, evaluate the right-hand side at each stage and
combine the stage derivatives into a single increment.

When implementing the method:

- Use the supplied `spacial_step` and `time_step`; preserve the existing
  parameter names and types.
- Use the shared operators in
  [`operators.py`](../packages/wren_pde_solver/src/wren_pde_solver/operators.py)
  instead of implementing duplicate spatial discretizations.
- Keep operations compatible with both dense NumPy arrays and tensor-train
  states. Follow the template's NumPy operations, lift PDE coefficients with
  `np.asarray(coefficient, like=state)`, and round tensor-train states before
  solver operations as shown there. For a TTD state, `state.round()` compresses
  the tensor-train ranks in place using SVD truncation within its relative
  error tolerance (the default is used when no tolerance is supplied); it
  returns `None`, so do not assign its result. Use `state.rounded()` when a
  rounded copy is needed. This is distinct from NumPy's `ndarray.round()`,
  which rounds numerical values and returns a copy.
- Do not import or depend directly on the tensor-train backend. The solver
  should work through the array interface.
- Match the PDE's sign convention and document any method-specific stability
  or supported-PDE limitations.

## 3. Add focused tests

Add method-specific tests in
[`solver_methods_test.py`](../packages/wren_pde_solver/tests/solver_methods_test.py).
Check the increment for a small, hand-computable case, and include convergence,
stability, or monotonicity checks when those properties are part of the
method's expected behavior.

Also update the shared tests when applicable:

- [`conftest.py`](../packages/wren_pde_solver/tests/conftest.py): include the
  solver in the shared fixture so it runs through common solver tests.
- [`core_solver_test.py`](../packages/wren_pde_solver/tests/core_solver_test.py):
  check the public solver interface.
- [`solutions_test.py`](../packages/wren_pde_solver/tests/solutions_test.py):
  compare against an analytical solution or a trusted reference when
  appropriate.
- [`solution_builder_test.py`](../packages/wren_pde_solver/tests/solution_builder_test.py):
  cover builder integration if the method is included in its shared solver
  cases.

## 4. Import and use the solver

Import the class from its module in the application or test that uses it:

```python
from wren_pde_solver.solvers.my_method import MyMethod

solver = MyMethod()
solution = solver(
    pde=pde,
    initial_condition=initial_condition,
    spacial_step=spatial_step,
    boundary_condition=boundary_condition,
    time_step=time_step,
    target_time=target_time,
)
```

The base class records concrete solver subclasses when their modules are
imported, so importing the solver module makes the class available to the
solver registry. No central registry edit is needed.

## 5. Run the relevant checks

From the repository root, run the focused solver tests:

```sh
uv run pytest \
  packages/wren_pde_solver/tests/solver_methods_test.py \
  packages/wren_pde_solver/tests/core_solver_test.py \
  packages/wren_pde_solver/tests/solutions_test.py \
  packages/wren_pde_solver/tests/solution_builder_test.py
```

Then run the project's lint and type-check commands (`just lint` and
`just typecheck`) before considering the method complete.
