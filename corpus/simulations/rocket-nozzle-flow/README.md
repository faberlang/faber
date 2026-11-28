# Rocket nozzle flow

This Faber package implements the public quasi-one-dimensional (q1D) case
route for an ideal, inviscid gas in a fixed converging-diverging nozzle. The
route uses adaptive f32 SSP-RK2 updates on the selected axial mesh, with CFL
steps, accepted-time diagnostics, conservation budgets, convergence
classification and physical SI profiles. It does not claim a two-dimensional
nozzle-and-plume solution.

The case loader remains strict: it accepts the versioned schema, rejects
unknown properties and non-finite values, and preserves the authored physical
inputs. `fixtures/p89.json` is the canonical public fixture described in
[PROVENANCE.md](PROVENANCE.md).

## Public q1D route

The default package entry loads the case once, builds and normalizes its q1D
geometry once, allocates the selected mesh's axial state, initializes the
uniform state on the requested device, and runs the adaptive controller.
For p89, the selected `medium` level uses 128 axial cells. The trace reports
the actual accepted f32 steps and widened physical clock, retries, scheduled
diagnostics, snapshot-interval mass/momentum/energy budgets, convergence
classification, and SI geometry and state profiles. Budget rows preserve the
signed SSP-RK2 stage fluxes, absolute-flux denominators, floors and defects.
The trace is a q1D verification record; it is not `result.v1`.

Each segment endpoint can be checkpointed with its exact f32 bit patterns and
the global clock and diagnostic history. `--segment-steps N` caps one public
invocation without changing the case's global `max_steps` or physical horizon.
`--resume CHECKPOINT.json` continues from that checkpoint after validating the
exact case content and mesh size. A segment-limit result is classified
`not_converged`; it does not claim steady flow.

From the repository root, build the Faber CLI if needed and run a bounded
GPU segment (`--device metal` on Apple Silicon or `--device cuda` on NVIDIA `sm_80+`):

```sh
cargo build -p faber

target/debug/faber run --device metal corpus/simulations/rocket-nozzle-flow -- \
  corpus/simulations/rocket-nozzle-flow/fixtures/p89.json --segment-steps 1000
target/debug/faber run --device cuda corpus/simulations/rocket-nozzle-flow -- \
  corpus/simulations/rocket-nozzle-flow/fixtures/p89.json --segment-steps 1000
```

The existing initial-state gas controls remain available explicitly (build with
`--features interpreter` for `--device interpreter`):

```sh
target/debug/faber run --device interpreter corpus/simulations/rocket-nozzle-flow -- \
  --mode gas corpus/simulations/rocket-nozzle-flow/fixtures/p89.json
```

### Repository receipt runner

The repository-only receipt runner records one bounded Metal segment at a
time. Start with a fresh output directory under the package's `target/` tree.
The script requires Python 3.10 or newer. On the project Mac, use the Homebrew
interpreter at `/opt/homebrew/bin/python3`.

```sh
/opt/homebrew/bin/python3 corpus/acceptance/rocket-nozzle-flow/receipts/public-metal-case-20261031/run_case.py \
  --case corpus/simulations/rocket-nozzle-flow/fixtures/p89.json \
  --segment-steps 1000 \
  --output-dir corpus/simulations/rocket-nozzle-flow/target/nozzle-demo-run
```

After a segment receipt reports `continue_with_next_segment: true`, resume
with the checkpoint written for that segment. This example continues from
the first segment; use the checkpoint path from the latest receipt on later
steps.

```sh
/opt/homebrew/bin/python3 corpus/acceptance/rocket-nozzle-flow/receipts/public-metal-case-20261031/run_case.py \
  --case corpus/simulations/rocket-nozzle-flow/fixtures/p89.json \
  --segment-steps 1000 \
  --resume corpus/simulations/rocket-nozzle-flow/target/nozzle-demo-run/segment-0001.checkpoint.json \
  --output-dir corpus/simulations/rocket-nozzle-flow/target/nozzle-demo-run
```

Each invocation runs one segment and retains its stdout, stderr, device stats,
receipt and continuation checkpoint. Continue only while the preceding receipt
asks for another segment. A `steady` or `horizon` termination ends the run;
the case's `max_steps` limit remains global across resumes.

## Suite smoke

[`smoke/`](smoke/) is the suite-served route smoke, in the `a2-flood`
pattern: a seconds-scale tiny slice through the package's own modules. It
loads the p89 fixture through the package's strict loader and geometry
builder, selects the case's own `coarse` mesh level (64 axial cells), and
drives the production device solver (`advance_case_batch`, wired exactly as
`run_case` wires it) for four accepted SSP-RK2 steps. Its `+++ text stdout`
oracle is the real reference-route output, quantized to integers; the
CPU, Metal, and CUDA (`sm_80+`) routes print the same bytes:

```sh
target/debug/faber run --device cpu --threads 2 corpus/simulations/rocket-nozzle-flow/smoke
target/debug/faber run --device metal corpus/simulations/rocket-nozzle-flow/smoke
target/debug/faber run --device cuda corpus/simulations/rocket-nozzle-flow/smoke
```

The suite runs this case on the runner lane (`rocket-nozzle-flow/smoke` in
`corpus/simulations/`). The smoke's wall time is dominated by the fixed
per-invocation package analysis and device-image build of the q1D solver's
kernel set; the four-step slice itself is milliseconds, and step count does
not move the runtime. This smoke is short correctness coverage. It does not
establish CPU performance or Metal solver performance.

## Current status and remaining scope

The public adaptive q1D device route and segment checkpoint/resume path are
implemented. A bounded canonical p89 Metal run stopped after 55,500 steps at 0.0674364 s
of its 0.1 s horizon. Pressure, Mach, mass-flow and conservation checks pass,
but the steady residual and trailing-window criteria fail. It has not reached
steady flow or the configured horizon; full-case scientific acceptance remains
incomplete. The partial report is retained under the repository-only
`corpus/acceptance/rocket-nozzle-flow/receipts/public-metal-case-20261031/`. The
focused public-entry checks cover a short Metal segment, an exact 2-step plus
resume equivalence check, and a bounded horizon classification.

The remaining project scope includes q1D mesh/time refinement and the case
matrix, an axisymmetric multi-block nozzle solver, the plume, an independent
SU2 two-dimensional comparison, `result.v1` export and a viewer, and a
sustained 3–5 minute Metal performance benchmark. No CPU optimization
campaign or performance claim is made; CPU and reference runs remain short
correctness controls.

The model is inviscid and adiabatic, with a calorically perfect gas and no
swirl. It does not model viscosity, turbulence, wall heat transfer,
boundary-layer separation, combustion, dissociation, multiphase exhaust or
rarefied flow. Overexpanded inviscid results must not be interpreted as a
viscous separation prediction or a real-propellant model.

Verification drivers and oracles remain under
`corpus/acceptance/rocket-nozzle-flow/`; they are repository tooling, not part of the
public package export.
