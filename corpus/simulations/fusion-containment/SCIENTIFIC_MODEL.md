# Scientific alpha source-to-wall experiment

`src/experimentum.fab` follows monoenergetic alpha test particles in one fixed,
analytic axisymmetric equilibrium. Sampling, field construction, interpolation,
orbit following and impact calculation are native Latin Faber. The Python
programs under `corpus/acceptance/fusion-containment/` independently check them.

This is a specified collisionless model. It does not predict an actual device's
confinement, plasma heating or wall power density. Published-equilibrium import,
an independent established-code benchmark, collisions and magnetic ripple are
subsequent work.

## Source and physical units

The unchanged `equilibrium-birth-v1` source uses SHA-256 words addressed by
seed, global ID, stream, rejection counter and lane. Reordering or batching IDs
does not change their births. Positions are uniform in physical volume inside
`psi <= 1/4`, including the cylindrical R Jacobian. Velocity directions are
isotropic. This is an idealized uniform birth profile, not a fusion-reactivity
profile derived from plasma density and temperature.

The toroidal angle is represented by phi=0. This is a symmetry reduction for
this axisymmetric field AND wall; adding nonaxisymmetric ripple or geometry
will require sampling the toroidal angle as well.

The native source preserves the speed-0.4 source contract. The experiment scales
its binary64 velocity to the alpha speed before the one binary32 launch store:

```text
mass = 6.6446573450e-27 kg; charge = +2 * 1.602176634e-19 C
kinetic energy = 3.5e6 eV; L0 = 1 m; B0 = selected field scale
t0 = mass / (charge * B0); velocity unit = L0/t0
physical speed = sqrt(2 * kinetic energy * elementary charge / mass)
```

The mass is from the [2022 CODATA table](https://physics.nist.gov/cuu/Constants/Table/allascii.txt);
the elementary charge is an exact [SI defining constant](https://www.bipm.org/en/measurement-units/).
This version uses nonrelativistic Lorentz dynamics. At 3.5 MeV, its speed
approximation differs from the relativistic value by about 0.07%; this physical
model error is separate from the much smaller numerical comparisons. A
relativistic normalization/integrator is not yet implemented.

At B0=5 T, t0=4.14726891155 ns and normalized alpha speed is about 0.0538803.
The selected 0.5 T control has a tenfold larger time unit and normalized speed.
Comparisons between field strengths must match physical observation time,
not just step count. The timestep operand is in millionths of t0, not in SI
microseconds.

## Field and orbit method

The existing exact equilibrium is

```text
psi(R,Z) = (R^2-9)^2/32 + R^2*Z^2/8
Br = -psi_Z/R; Bz = psi_R/R; Bphi = 3/R
```

It is an analytic Grad-Shafranov family member, not a general equilibrium
solver. It is sampled over R=[2,4], Z=[-1,1]. Four values are retained at each
node: psi, psi_R, psi_Z and psi_RZ, computed in host binary64 and stored once
as binary32. A bicubic Hermite flux interpolant supplies BOTH poloidal
derivatives. This preserves their shared flux representation instead of
independently interpolating field components. The field is C1 in flux across
cells; finite arithmetic still has rounding error.

The field's algebraic extension between the plasma boundary and the circular
wall is part of this idealized model. It is not a separately solved vacuum
field or coil configuration. Grid coordinates clamp outside the field domain;
accepted particle steps evaluate fields only while inside the enclosing wall.

The full-orbit magnetic Boris push uses physical v(0) launches, converted by
the inverse half-angle to stored v(-dt/2). Positions are at integer times and
stored velocities at half-integer times. A particle gets one independent lane;
it does not interact with other particles or change the field.

The wall is `(sqrt(x*x+y*y)-3)^2+z*z=1`. On an inside-to-outside step,
24 binary32 bisections locate the intersection of the numerical straight drift
segment with this wall and its fractional-step time. This removes the old
overshoot-as-impact convention. It does not recover the exact curved orbit
within a step; a grazing exit and re-entry within one step can be missed.
Timestep refinement is essential for such events.

## Output and interpretation

- `config` records population, grid, dt, steps, B0, time unit, velocity unit and
  normalized source speed.
- `launch` records each global ID and the actual once-rounded six-component
  state supplied to the device.
- `particle` records ID, wall code, completed steps, normalized hit time,
  final/impact position, stored half-step velocity and relative energy drift.
  A finite-time survivor has wall code 0 and hit time -1. Wall codes 1–4 are
  outer/upper, inner/upper, inner/lower and outer/lower, respectively.

Multiply positions by L0 and hit times by t0 for SI. The printed velocity is
the integrator's half-step state, not an independently synchronized velocity
at the fractional impact time. Energy drift tests its norm, not its impact
direction. No particle weights or source rate are present, so no watts or
wall heat flux are inferred from these counts.

## Verification and evidence

The focused reference tests cover the source contract, known birth bits,
physical scaling, exact straight-line impacts, Boris synchronization, Hermite
remainders, field derivatives, continuity and independent divergence/curl
differences. The comparator rejects corrupted states, energy diagnostics,
population IDs, scale metadata and missing device execution evidence.

The native verifier reconstructs printed launch values as binary32 and requires
exact source bits. Every particle in a retained experiment is then compared
with a binary64 integration on the same rounded launches, timestep and table.
Its predeclared limits are 2 mm for positions, 2e-4 normalized velocity,
1e-3 relative energy drift and two timesteps for impact time. These are
implementation comparison bounds, not a bound on omitted physical processes.
Quadrant ambiguity is reported explicitly when both impact points lie within
the positional tolerance of a quadrant boundary; survivor/loss disagreement
always fails.

From the repository root:

```sh
python3 corpus/acceptance/fusion-containment/run_experiment.py --particles 32 --steps 1000 --field-mt 500 --output /private/tmp/fusion-alpha-proof
python3 corpus/acceptance/fusion-containment/experiment_study.py --output /private/tmp/fusion-alpha-refinement.json
```

Use a new output path. The run driver retains commands, source and binary
hashes, actual backend identities, device timings, all outputs, per-particle
comparisons and a five-time survival curve. Wilson 95% intervals describe
equal-weight source-sampling uncertainty only; they do not measure numerical
or physical-model error.

Retained evidence is in
`corpus/acceptance/fusion-containment/receipts/scientific-2026-10-31/`. The numerical
study separately measures timestep, spatial representation, table rounding
and launch rounding for four fixed IDs over a common physical horizon.
It does not establish an application-wide accuracy target or a generally
adequate grid. Some finer grids have larger binary32 table errors.

The 2026-10-31 native runs used global IDs 0–31. CPU and Metal reported the
same wall bins in all four cases, with every particle checked against the
reference:

| Case | Observation time | Survived / hit wall | CPU process time | Metal process time | Maximum native/reference position difference |
| --- | --- | --- | --- | --- | --- |
| 5 T, grid 33, dt=0.05 | 2.0736 microseconds | 32 / 0 | 38.575 s | 1.387 s | 0.151 mm |
| 0.5 T, grid 33, dt=0.05 | 2.0736 microseconds | 9 / 23 | 2.369 s | 1.258 s | 0.0268 mm |
| 0.5 T, grid 33, dt=0.025 | 2.0736 microseconds | 9 / 23 | 3.739 s | 1.281 s | 0.0389 mm |
| 0.5 T, grid 65, dt=0.025 | 2.0736 microseconds | 9 / 23 | 4.778 s | 1.329 s | 0.0476 mm |

Process times include input preparation and compilation; these are one-host
observations, not portable throughput claims. The maximum relative energy
drift in these runs was 1.153e-5. Thirty-two markers give broad sampling
intervals; zero observed losses does not establish zero loss probability.

The separate four-ID binary64 study compares physical velocities synchronized
to the same observation time. Stored half-step velocities from different
timesteps are never treated as simultaneous. Its temporal differences decrease
with refinement, and its exact-table spatial errors decrease from grid 17 to
33 to 65. This does not imply that native f32 errors must decrease on the same
grid ladder: native/table rounding is measured separately.

## Current Faber constraints

The field and orbit kernels share `fluxus.fab`: imported kernel helpers in a
parallel lane currently fail the independence proof. Grid indices use i64
because Metal does not lower their i32 narrowing. Generic grid reads retain
runtime bounds checks. All kernels use the default safety tier.

The canonical formatter refuses `fluxus.fab` with
`ADM001.nucleum_orphaned_annotation`, while device check and execution pass.
The other three new Faber files pass formatting. These are recorded tooling
limitations, not physics exceptions.
