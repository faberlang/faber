# Global flood

The A2 crust-flip flood solver on the whole sphere. A2
([`../a2-flood`](../a2-flood/)) is a regional solver whose open edges caused
most of its kernel gaps, and its f32 arithmetic produced metre-scale errors
(A2's f64 twin agrees with the independent f64 reference bit-for-bit). This
simulation is closed (no edges), binary64 only, and keeps the terrain that
decides where water crosses on the cell faces, so straits and ridges narrower
than a cell open and close where the real ground does.

It is also the performance-discovery workload: run it as exact and as fine as
the hardware allows, and fix what is slow.

## Status

In build (work units 1-6 of [`PLAN.md`](PLAN.md) done). The frame
kinematics, the face fluxes (HLL + MUSCL + sill hydrostatics), and the
SSP-RK2 stage (`rhs_x`, `rhs_y`, `combine`) are written and proven: the
kinematics matches the donor formulas to 1e-12 relative, the fluxes are
well-balanced to rounding on the aquaplanet and a ridged bed and feel the
surface gradient on moving water to 1.3e-14, the lake at rest over ridges
and gaps crossing seams holds to 1.4e-13 m/s for 1000 steps, and a moving
aquaplanet conserves water to 2e-15 relative. The corpus run solves the
100-step corpus flip on both devices bit-identically, and the independent
binary64 Python solver
([`reference/flood_reference.py`](reference/flood_reference.py)) agrees
with it to 1.8e-12 m per cell after 20 steps and generates the smoke
case's stdout. Williamson case 2 (steady geostrophic flow, axis tilted 45
degrees so it crosses seams and corners) converges at second order in
height: the day-5 normalized l2 height error is 1.2e-2 / 3.1e-3 /
7.9e-4 at C16/C32/C64 (3.9x, 3.9x per halving) with the seam rows within
1.5x of the interior everywhere -- the ghost-copy approximation is
clean. The height error was 3.5-3.8x larger with A2's minmod limiter;
the slope limiter is monotonized central (van Leer) since 2026-11-08,
amended with the reviewer's measurements (minmod's half-slope away from
extrema; MC is exact on linear fields and TVD in the same regime, and
every earlier oracle re-proved unchanged: flux identities 3.8e-16, rest
1.3e-13 m/s with zero depth drift over 1000 steps, mass 2.5e-15, the
20-step Python agreement 1.8e-12 m). The velocity error converges at
first order (7.7e-2 / 3.4e-2 / 1.5e-2, 2.3x per halving): about half is the
Coriolis rotation being applied once per step outside the RK stages (a
0.13 rad turn at the probe's 900 s steps; the production 60 s step cap
shrinks it about 15x -- the fix, when the experiment runs, is Strang
splitting: half the rotation before the step's rhs and half after,
which keeps the exact rotation and is second order, moving code only in
combine. Measured dead ends: the rotation as an increment (R - I) q
inside each stage is still first order -- 1/2(I + R^2) carries a
1/2 A^2 dt^2 local error, 2.0x per halving, and the largest absolute
error of the variants tried -- and a plain -f n x q term inside the
stages is second order but gives up the exact rotation), and half is
spatial, cause not yet found. Still
to build: the centrifugal potential, the ETOPO prep, scale, and CUDA.
Compiler findings live in [`GAPS.md`](GAPS.md) (GF11-GF15 found by this
build).

## Run

From the repository root:

```sh
cargo build -p faber
target/debug/faber run corpus/simulations/global-flood
target/debug/faber run --device cpu --threads 4 corpus/simulations/global-flood
target/debug/faber run --device reference corpus/simulations/global-flood
target/debug/faber corpus corpus/simulations --target runner --case global-flood/smoke
python3 corpus/simulations/global-flood/reference/global_reference.py
```

The default device is the multi-threaded CPU (`[device]` in `faber.toml`;
half the cores unless `--threads N`). Metal and WGSL have no f64.

The 20-step cell-by-cell check against the independent Python solver (the
unit-5 oracle; `--device reference` gives the same dump bit for bit):

```sh
target/debug/faber run corpus/simulations/global-flood/refcheck > /tmp/refcheck.txt
python3 corpus/simulations/global-flood/reference/flood_reference.py --steps 20 --dump 20 /tmp/refcheck-py.txt > /dev/null
python3 corpus/simulations/global-flood/reference/refcheck_compare.py /tmp/refcheck.txt /tmp/refcheck-py.txt
```

Williamson case 2, the day-5 convergence rung (the unit-6 oracle; one
command runs C16, C32 and C64, about two minutes on `--device cpu`):

```sh
target/debug/faber run corpus/simulations/global-flood/w2probe > /tmp/w2.txt
python3 corpus/simulations/global-flood/reference/w2_probe.py /tmp/w2.txt
```

For the `--device reference` leg set `W2_NMAX` to 16 in
`w2probe/src/main.fab` first (the interpreter needs about five minutes for
C16 and would take hours for C32/C64); its C16 dump is bit-identical to
the cpu device's.

Today's run is the corpus-size C8 aquaplanet flip: 100 steps (6000 s) of
the full launch graph, with the rung-0 validation lines (area, water
volume, ghosts, seams, the first CFL decision) followed by the solve
summary. The two devices print identical lines.

## Files

| Path | What |
| --- | --- |
| `src/params.fab` | constants, the f64 parameter block and clock layouts, the flip profile |
| `src/sphere.fab` | the cubed sphere: panel layout, geometry planes, ghost and seam tables |
| `src/terrain.fab` | terrain planes, the prepared-file format, the synthetic aquaplanet, ghost fill |
| `src/kernels.fab` | the solver contract and the written kernels |
| `src/solver.fab` | the declared solver kernels (bodiless, `@ unstable`) |
| `src/main.fab` | the corpus-size run |
| `smoke/` | the suite case: the same run over the template base, stdout from the reference |
| `probe/` | kernel probes: the kinematics clock dump (compared by `reference/kinematics_probe.py`) and the GAPS probes |
| `fluxprobe/` | the well-balanced flux oracle (compared by `reference/flux_probe.py`) |
| `restprobe/` | the lake-at-rest and mass-conservation oracle (1000 steps, both devices) |
| `refcheck/` | the 20-step cell dump compared against the Python solver |
| `w2probe/` | the Williamson-2 tilt-45 run to day 5 at C16/C32/C64 |
| `reference/refcheck_compare.py` | the 20-step Faber-vs-Python cell comparison (1e-9 m) |
| `reference/w2_probe.py` | Williamson-2 l2 errors, seam-vs-interior split, convergence |
| `reference/flood_reference.py` | independent binary64 solver; generates the smoke stdout |
| `reference/global_reference.py` | independent binary64 reference for the golden |
| `prep/convert.sh` | GDAL mosaic of the 288 ETOPO 2022 15" tiles into one raw f32 grid |
