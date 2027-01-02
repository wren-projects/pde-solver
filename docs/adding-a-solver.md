# Adding a Solver Method

A solver advances a discretized PDE state in time. Use
[`FiniteDifferences`](../packages/wren_pde_solver/src/wren_pde_solver/solvers/finite_differences.py)
as a concrete example when adding a method.

## Implement a time step

Create a module in `wren_pde_solver/solvers/` and define a class that
specializes [`Solver`](../packages/wren_pde_solver/src/wren_pde_solver/abc/solver.py)
for the PDE types the method supports. The PDE type in the class declaration
communicates that compatibility.

Implement `_compute_time_step` with the same signature as the base class. Its
arguments include `spacial_step: Vector` and `time_step: DType`. Return the
state increment for one time step, not the updated state. The base solver
handles the time loop, applies boundary conditions to each increment, and adds
the increment to the current state.

For spatial derivatives, reuse the shared `gradient` and `divergence`
operators from
[`operators.py`](../packages/wren_pde_solver/src/wren_pde_solver/operators.py).
The [`FiniteDifferences` implementation](../packages/wren_pde_solver/src/wren_pde_solver/solvers/finite_differences.py)
shows how to combine these operators for advection and diffusion.

Solver code should work with both dense NumPy arrays and tensor-train (`TTD`)
states through the array interface. Convert PDE coefficients to the state's
array type with `np.asarray(coefficient, like=state)`; do not import or depend
directly on the tensor-train backend.

Be aware that `round()` means different things for different state types. For a
`TTD` state, `state.round()` performs in-place SVD rank compression within its
relative error tolerance and returns `None`; do not assign its return value.
Use `state.rounded()` when you need a rounded copy. NumPy's
`ndarray.round()` instead rounds numerical values and returns a copy.

Match the PDE's sign convention when forming the increment. The
`FiniteDifferences` solver documents the convention it implements in its
method. Document any method-specific stability requirements and limitations on
which PDEs it supports.

## Add and run tests

Add focused coverage for the method, such as a small hand-computable increment
and checks of expected convergence, stability, or monotonicity properties. Add
the solver to shared test cases when applicable. Existing shared test locations
include [`conftest.py`](../packages/wren_pde_solver/tests/conftest.py),
[`core_solver_test.py`](../packages/wren_pde_solver/tests/core_solver_test.py),
[`solutions_test.py`](../packages/wren_pde_solver/tests/solutions_test.py),
and [`solution_builder_test.py`](../packages/wren_pde_solver/tests/solution_builder_test.py).

From the repository root, run tests matching the solver's test stem:

```sh
uv run pytest -k solver_name
```

Replace `solver_name` with a keyword present in the relevant test names. Then
run the project's lint and type-check commands (`just lint` and
`just typecheck`).

## Use the solver

Import the class from its module and pass the discretization and time-step
parameters to it:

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

Concrete solver subclasses are registered when their modules are imported, so
no central registry edit is needed.
