# Chemical diffusion model contract

This document defines the frozen model for the bounded spatial chemistry
simulation. The small parameter set is a compute and correctness fixture; it
is not fitted to a particular organism, experiment, vessel, or material.

## Model and units

The state is a pair of dimensionless concentration fields `U` and `V` on a
two-dimensional periodic rectangular grid. Space and time use the dimensionless
Gray–Scott scaling. The continuous model is

```text
∂U/∂t = Du ∇²U - U V² + F (1 - U)
∂V/∂t = Dv ∇²V + U V² - (F + k) V
```

The local autocatalytic reaction is `U + 2V → 3V`; `V → P` is an irreversible
loss to inert product. The feed replenishes `U` toward 1 and removes `U` and
`V`. `P` is not stored. This is the standard dimensionless reaction–diffusion
system described by [Pearson (1993)](https://arxiv.org/abs/patt-sol/9304003),
which identifies the Gray–Scott reaction scheme, gives these equations in
dimensionless form, and uses periodic boundaries. The earlier stirred-tank
reaction study is [Gray and Scott (1984)](https://doi.org/10.1016/0009-2509(84)87017-7).

Frozen phase-1 parameters are `Du = 0.16`, `Dv = 0.08`, `F = 0.04`, and
`k = 0.06`. Every grid spacing is 1.0, so one grid interval is one unit of the
chosen dimensionless spatial coordinate. The fixtures use only the two shapes
`17 × 19` (`small`) and `33 × 35` (`medium`, the default). Each axis wraps
independently; the north, south, east, and west neighbors of an edge cell come
from the opposite edge. There is no random noise.

## Discrete method

For each step, first compute both reaction outputs from the same old pair:

```text
Uᵣ = U + dt · (-U V² + F (1 - U))
Vᵣ = V + dt · ( U V² - (F + k) V)
```

Then compute both diffusion outputs from the complete reaction stage:

```text
U' = Uᵣ + dt · Du · Δ₅ Uᵣ
V' = Vᵣ + dt · Dv · Δ₅ Vᵣ
Δ₅ q[row,col] = q[row-1,col] + q[row+1,col]
              + q[row,col-1] + q[row,col+1] - 4 q[row,col]
```

Indices in `Δ₅` are periodic. This is Lie splitting, reaction then diffusion;
both substeps use forward Euler. State is double-buffered conceptually: no value
in the input stage is overwritten while a stage is being computed. The method
is first order in time. It does not claim second-order splitting accuracy.

One invocation uses one constant step size and a fixed number of full steps.
Defaults are `dt = 0.1`, `steps = 40`, and physical end time `T = 4.0`.
The reference accepts only the two frozen shapes, `0 ≼ steps ≼ 1000`, and
finite `0 < dt ≼ 0.25`; booleans are not numeric inputs. The maximum scalar
work is therefore `33 · 35 · 1000 = 1,155,000` cell-steps. Invalid cases,
shapes, steps, or time steps fail before simulation.

For a two-dimensional equal-spacing five-point Laplacian, the most negative
periodic discrete eigenvalue is no lower than `-8 / h²`. Forward Euler
diffusion is linearly stable when `dt · D · (1/dx² + 1/dy²) ≼ 1/2`; with
`dx = dy = 1`, this is `dt · D ≼ 1/4`. The reference checks this condition
using the largest species diffusivity. It also caps `dt` at 0.25 as a separate
spike guard. With the frozen `Du`, that cap implies `dt · Du ≼ 0.04`, so the
explicit stability check is currently looser than the cap. These linear
diffusion bounds do not prove nonlinear stability or guarantee positivity.
The implementation never clips. It rejects nonfinite concentrations or any
concentration below `-1e-7` after a step.

## Cases and initial states

| Case | Initial state | Active stages |
| --- | --- | --- |
| `coupled` | Background `(U,V)=(1,0)` with two deterministic seed rectangles | Reaction, then diffusion |
| `diffusion` | Same two seed rectangles as `coupled` | Diffusion only |
| `equilibrium` | Uniform `(U,V)=(1,0)` | Reaction, then diffusion; this is an exact discrete equilibrium |
| `reaction` | Uniform `(U,V)=(0.5,0)` | Reaction only |

For both seeded cases, the first rectangle contains cells whose toroidal row
distance from `(rows//2, cols//2)` is at most 2 and whose toroidal column
distance is at most 2. The second contains cells whose toroidal distances from
`(0,0)` are both at most 1. Seed cells start at `(U,V)=(0.5,0.25)`; all other
cells start at `(1,0)`. The center seed stresses interior exchange. The corner
seed touches both periodic seams and stresses periodic neighbor exchange.

The reaction-only case has `V=0` for all time and exact solution
`U(t) = 1 - 0.5 exp(-F t)`. At the default settings the Euler result must be
within absolute error `2e-4` of this solution at `T=4`.

## Frozen comparison contract

The Python standard-library reference at
`corpus/acceptance/chemical-diffusion/reference/model.py` uses binary64 scalar lists,
with row-major flattening. Its API is:

```python
initial(case, rows, cols) -> (u, v)
simulate(case="coupled", rows=33, cols=35, steps=40, dt=0.1) -> (u, v)
```

Both outputs are flat lists of `rows * cols` floats. For any target comparison,
each species value must be finite, at least `-1e-7`, and satisfy
`abs(actual - reference) <= 2e-5 + 2e-5 * abs(reference)`. Comparisons reject
violations; they do not clip values. The reference controls also require exact
uniform equilibrium, conservation of each species sum in periodic diffusion
only, the discrete five-point Fourier multiplier, the analytic reaction-only
solution, and first-order temporal convergence on the coupled fixture.

## Phase-2 refinement rungs

The frozen model fixes every grid spacing at 1.0, so `small` and `medium`
are different physical domains, not refinements of one domain. Phase 2 adds
two shapes that refine the `medium` domain itself, without changing any
frozen constant:

| Shape | Grid | Spacing h | Steps for T = 4 | dt | Seed thresholds (center/corner) |
| --- | --- | ---: | ---: | ---: | ---: |
| `refine1` | 66 × 70 | 0.5 | 160 | 0.025 | 4 / 2 cells |
| `refine2` | 132 × 140 | 0.25 | 640 | 0.00625 | 8 / 4 cells |

The physical domain of both rungs is the `medium` domain (33 × 35 units),
the physical time is the phase-1 default `T = 4`, and `dt` scales with
`h²`, so `dt · D · (2/h²)` — the five-point periodic linear stability
number for the largest diffusivity — is identical on every rung. The seed
rectangles keep their physical place; because seeds align to cell
boundaries their physical width converges (5.0 → 4.5 → 4.25 units) rather
than staying fixed, so the refinement study measures the scheme and the
initial-condition discretization together. That is the claim this document
makes: nothing here is fitted to an experiment.

## Scope and limitations

This is a deterministic continuum reaction–diffusion model discretized on a
small uniform grid. It does not resolve individual molecules or stochastic
reaction events. `F`, `k`, `Du`, and `Dv` are fixed dimensionless parameters;
the fixtures do not constitute experimental calibration, a biological
prediction, or a claim that these values describe a real chemical system.
Spatial truncation error is present. Phase 1 froze the grid; the phase-2
refinement rungs above measure the discretization of the `medium` domain
under the documented ladder, and that measured statement — not an
experimental claim — is what mesh convergence now means here. The reference
tests check the discrete method and temporal behavior, not agreement with a
physical experiment or an exact solution of the nonlinear PDE. The target
tolerance is an implementation agreement contract, not a statement of
physical accuracy.

Stability reconciliation: the explicit linear check the executable applies
is `dt · Du · (2/h²) ≼ 1/2` for the selected shape's spacing. At the frozen
spacing `h = 1` this is the historical `dt · Du ≼ 0.25`, and the separate
`dt ≼ 0.25` spike guard is what actually governs (implying `dt · Du ≼
0.04`); under refinement the linear bound tightens with `h²` and becomes the
governing guard. These linear diffusion bounds do not prove nonlinear
stability or guarantee positivity; the implementation never clips.
