# Global flood: build plan

This is the handoff for building the solver on the skeleton. The decisions
below are settled; implement them, do not reopen them. If one turns out to be
wrong in a way the code proves (a probe, a failing invariant), stop and
report the evidence instead of working around it silently.

Lane: branch `peer/sim-global-flood`. Commit on it, path-limited
(`git add -- <paths>` then `git commit -- <same paths>`), with plain commit
messages (no tracking handles or local names: commits are public). Never
commit to `main`.

## Settled decisions

| Decision | Why |
| --- | --- |
| Whole sphere, no edges | A2's open-edge ghosts caused most of its kernel gaps, and a crust flip is global. |
| Equiangular gnomonic cubed sphere, C`N` | Regular N x N faces fit rank-2 kernels and shift views; no pole singularity; cell sizes within about 1.4x. |
| Panel layout: one rank-2 tensor of 6(N+2G) x (N+2G), faces stacked by rows, G = 2 ghost ring | Every per-cell quantity is one rank-2 plane; stencils are plain `shift(...).edge<clamp>()` reads. |
| Binary64 only, default math tier | f32 gave metre-scale errors in A2 (rounding flips discrete decisions); A2's f64 twin is bit-exact against its f64 reference. No `relaxed`. |
| Routes: `--device cpu` (threaded, correctness), `reference` (small grids), `cuda` (scale, datacenter f64) | Metal and WGSL have no f64. |
| Structure of arrays: state is h, qx, qy, qz planes | Scalar planes are the only layout the native CPU engine runs today (GAPS GF2), and the coalesced GPU layout. |
| Momentum as a 3-D Cartesian vector, tangent to the sphere | Ghost copies across cube edges are plain copies: no rotation, no metric terms. Remove the radial part after every update. |
| Terrain on faces: per-face sill and open fraction, per-cell bed | Coarse cells open and close straits wrongly; the sill replaces the hydrostatic reconstruction's face bed max(z_L, z_R). |
| Fluxes computed once per face into face planes | Half A2's flux work, and one value per face is what makes conservation exact. |
| Seam faces: symmetric mean of the two sides' fluxes via the mirror tables | Bit-identical on both sides: mass conserved to rounding. |
| Ghost fill by the update's ghost lanes (each computes its source cell) | A lane may not read other coordinates of a tensor it writes; this costs 8/N extra work and no extra pass. |
| Three state buffers, two steps per loop iteration | Same reason: no in-place stage. |
| Parameters and clock as f64 tensors of named slots | No 8-byte scalar kernel parameters on cpu (GF6). |
| Geometry and tables built by device kernels | A high-resolution grid is a parallel build, not a host loop. Tables are computed geometrically, not hand-written. |
| Terrain prep in Faber; GDAL only mosaics and converts | The prep is a second large parallel workload; no domain format in the compiler. |
| Golden output from an independent binary64 Python reference | As A2: the reference shares no code with the Faber package. |

## Native-engine rules (until the GAPS rows are fixed)

Kernel bodies: scalar f64 only (no vector or class values built in a body);
read `prm`/`clock` slots into locals before the lane loop; lane coordinates
as `i ↦ f64`; integers stored with `↦ i32 via floor ⊥ 0`; integer tables
never negative; a reduction body reads only its own binder (write a scratch
plane first); no lane reads another coordinate of a tensor it writes. Run
`faber run --device cpu` and check stderr for `ENGINE002`: every hot kernel
(`flux_x`, `flux_y`, `update`, `cell_rate`) must run native.

## Launch graph (the target; main.fab grows into it)

```text
setup:   cell_geometry, face_geometry, ghost_sources, seam_mirrors
         terrain (aquaplanet or prepared files) -> fill_ghosts(bed)
         init_state(A); cell_rate(A) -> wave_speed; advance; kinematics
loop k in 0 .. STEPS / 2:          # two steps, buffers A -> C -> A
    step(A -> C):
        advance; kinematics
        if step % POTENTIAL_EVERY == 0: potential(bed_static -> bed)
        flux_x(A), flux_y(A); update(weights 0, 1;     base A, cur A) -> B
        flux_x(B), flux_y(B); update(weights 1/2, 1/2; base A, cur B) -> C
        cell_rate(C) -> wave_speed
    step(C -> A): the same with C as the start
    readback h on the schedule (clock time), not every step
```

`potential` must give a ghost cell its source cell's value (compute at the
source's unit centre through `src_row`/`src_col`).

## Work units, in order

Each unit ends with its check green on `--device cpu` and `--device
reference`, `faber check` clean (warnings allowed), and a commit.

1. **kinematics.** Port A2's frame kinematics (its `advance`, frame half:
   `flip_rate`, `flip_accel`, `spin_axis`, `frame_omega`, `frame_accel`) to
   f64 scalar code in `kernels.fab`. Done when the clock's theta, rate and
   the CLK_OM_*/CLK_AL_* slots match an independent Python evaluation of the
   donor formulas at 5 times across the flip to 1e-12 relative.
2. **flux_x, flux_y.** HLL, MUSCL in index space (first order beside
   dry cells) with the monotonized-central (van Leer) slope limiter —
   amended from A2's minmod on 2026-11-08 reviewer measurements after unit 6:
   minmod's half-slope away from extrema cost about 5x height error on
   Williamson 2; MC is exact on linear fields and TVD in the same regime,
   and this unit's oracles re-proved unchanged — hydrostatic reconstruction
   with z* = sill, open fraction and
   wall part as in CONTRACT. Done when, on the aquaplanet at rest and on a
   synthetic bed with ridges and gaps at rest, every momentum flux equals the
   pressure term it must cancel (residual below 1e-9 of the pressure) and
   every mass flux is 0.
3. **update.** Stage update with ghost lanes, seam means, Euler force, and on
   second stage friction and Coriolis; radial removal; dry clip. Done when an
   ocean at rest over a non-flat bed (ridges and gaps crossing seams) stays
   at rest for 1000 steps with max |q| / h below 1e-12 m/s, and total water
   volume is conserved to 1e-13 relative over 1000 steps of a moving case.
4. **Launch graph.** Wire the loop above into `main.fab` and the smoke.
5. **Python reference solver.** An independent binary64 port of the scheme
   (as A2's `ref.js` / `flood_reference.py`) for C8 and C16. Done when the
   Faber run and the reference agree to 1e-9 m on every cell after 20 steps
   of the corpus-size flip, and the smoke's stdout is regenerated from it.
6. **Williamson case 2** (steady geostrophic flow, Williamson et al. 1992,
   with the flow axis tilted 45 degrees so it crosses seams and corners).
   Done when the normalized l2 height error at day 5 decreases about 4x per
   halving of the cell (C16, C32, C64) and the seam rows are no worse than
   twice the interior. This measures the ghost-copy approximation; if it
   fails, report it with the numbers before changing the ghost scheme.
   Velocity cause NAMED 2026-11-08 (reported before any ghost-scheme
   change): the ghost fill copies the source cell's centre value, but the
   source is not where the stencil assumes the ghost is. Adjacent panels'
   equiangular grids share only the edge subdivision; a ghost's
   continuation position sits up to 0.36 cells from its source's centre
   (257 km at C16, halving per refinement -- first order), parabolically
   along the edge (second order at the middle, worst toward the ends; up to
   1.4 m/s in u and 47 m in h at C16). The O(dx) sample-position error
   corrupts the seam-face Riemann states; the flux error enters each seam
   cell's balance divided by the cell area, leaving a NON-CONVERGING
   spurious acceleration of about 2.7e-4 m/s^2 on every seam-adjacent cell
   (measured flat C16 -> C64 with unlimited slopes: ring 2.74/2.69/2.68e-4;
   the deep interior is clean second order unlimited, 2.98e-6 -> 1.98e-7).
   Over 5 days the seam forcing adjusts into the interior: perfect ghosts
   (analytic at the continuation position) cut the day-5 velocity error
   from 5.57e-2 to 1.63e-2 at C16 (interior 4.63e-2 -> 1.58e-2) and
   RESTORE convergence -- 6.0x per halving (C16 1.63e-2, C32 2.70e-3,
   still with the MC limiter) against 2.87x as shipped -- while
   unlimited slopes alone only reach 4.01e-2 at C16: the error's
   persistence under unlimited slopes was the seam ghosts, not the
   interior. Two smaller terms remain, both named: a residual
   first-order seam-ring term about 30x smaller that survives exact
   ghost values (it sits in the seam-face flux/mirror machinery -- exact
   fluxes kill it, the pressure pairing and the Coriolis are second
   order at seams), and the MC limiter's interior first-order term at
   smooth extrema (37% of the C16 single-step interior error).
   Proposed fix direction, awaiting a ruling: interpolate the ghost fill
   in the donor panel's coordinates (bilinear at the ghost's
   continuation position; the four weights are static per ghost, so the
   tables carry them and the fill keeps plain-copy cost -- measured on
   the scratch twin: it removes the flat term but not the smaller
   first-order one).
   LANDED 2026-11-08 under the ghost-fill ruling (approved with
   conditions; all met). (1) The evidence: honest bilinear ghosts on the
   scratch twin give day-5 velocity 1.60e-2 / 2.89e-3 / 6.09e-4 at
   C16/C32/C64 (5.54x, 4.74x per halving -- the 3.5x gate cleared; the
   ring acceleration drops to the defect-2 floor, 1.7e-5 halving, and
   the twin matches the package to all printed digits at C64). Bilinear
   sufficed; no quadratic escalation. (Reviewer's full-sweep offset
   correction: worst ghost-to-source offsets are 0.45/0.46/0.47 cell
   widths at C16/C32/C64, not the 0.36 of the west-seam sample.) (2) h,
   the reconstruction bed and q interpolate with the same static weights
   (ghost_interp_tables: donor block dr_r0..dr_c1, separable wtx/wty);
   the surface stays exactly flat at rest -- the twin bisect proved the
   pairing is mandatory (h alone or bed alone breaks the rest at 2.2
   m/s, together 2.2e-13). (3) The potential's ghost BEDS interpolate
   (d recomputed at each donor centre); the sills and the clamp keep the
   src-shifted reads, bit-identical across seams. The fallback is the
   FIRST WET donor in the fixed order 00/01/10/11 (all dry -> the
   corner), taken by every fill of a ghost against the same wetness --
   a corner-dry copy tilts the surface and half-closes the seam face
   (the frozen-bulge oracle caught both). The clamp still cannot see
   interpolated or fallback ghost beds, so the DRY-SIDE ZERO-FACE-DEPTH
   GUARD (this unit-8 stopgap, applied early) closes that leak class in
   both flux kernels (19 seam faces, worst 816 m, measured). (4) Cost:
   a ghost lane runs the combine body for its four donors (the body
   reads each donor's own rhs at its own coordinate); rhs_y now
   accumulates into rhs_x's planes in the same order combine used to
   sum, which freed four tensor slots for the donor tables under GF13's
   31-buffer limit. Done-when met: day-5 velocity 5.54x/4.74x, height
   6.59x/5.19x with seam/interior 1.12/1.01/0.86, every rest oracle
   holds (phase 0 1.31e-13 m/s, phase 2 frozen bulge 3.31e-13, mass
   2.5e-15), flux identities 3.8e-16, refcheck 4.5e-12 both devices
   byte-identical, potflip bit-exact, smoke 1/1.
7. **potential and the flip.** Port A2's centrifugal potential (cells and
   sills). Done when the C16 flip run agrees with the Python reference.
   Done 2026-11-08: the flip part of the potential over g (the change from
   the starting rotation), cells and sills through source-shifted reads,
   refreshed every step after the kinematics (A2's POTENTIAL_EVERY 10
   needs a device-visible step counter; 1 is also smoother), C16 20-step
   agreement 9.1e-13 m. The flip duration became a run value with a 24 h
   default (A2's 1.5 h peaked at ~12x Earth's spin and overwhelmed the
   dry clip).
8. **Prep in Faber** (`prep/`, its own package). Sill-vs-dry-cell design
   DECIDED 2026-11-08: per-cell storage curves (water by level from the
   fine terrain; a mostly-land cell holds a flooded channel), with the
   dry-side zero-face-depth guard as the stopgap until curves exist;
   A2's clamp-to-max rejected (closes mostly-land straits, the
   Bosphorus-type case the sills exist for). (`prep/`, its own package). Input: `prep/convert.sh`
   output (`etopo15s.f32`, 86400 x 43200, row 0 at 90 N, column 0 at 180 W,
   1/240 degree). Output: the prepared format in `terrain.fab`. bed = mean of
   the fine samples whose centres fall in the cell; sill = the minimax
   (bottleneck) path elevation between the two cells through fine samples
   inside the two cells' union; open = the fraction of the face's length
   whose fine samples along the face lie at or below the higher of the two
   cells' beds. Then a loader in the solver (one `↦ tensor<f64, [...]> via le`
   per file, scattered into the panel by a kernel). Done when, at today's sea
   level on C512 or finer, Gibraltar, the Bosphorus, Bab-el-Mandeb and the
   Bering Strait are open and Panama and Suez are closed (a corpus case).
   The open-fraction definition is v1; a level-dependent opening table is a
   later decision for the operator.
9. **Real terrain at scale.** Lake at rest on real terrain (unit 3's test),
   then the flip at C192 and up on `--device cpu`, with a wall-clock ledger
   (`ledger/`, A2's shape) recording power state, threads and N.
10. **CUDA.** The same graph with `--device cuda` on an f64-capable GPU
    (A100, H100, MI300X class; not consumer or L40S cards). Perf receipts.

Out of scope for the build: compiler fixes. Record each new gap in
`GAPS.md` with a probe and work around it inside the contract; the operator
routes compiler work.

## Perf ledger

Known deviations from the intended shape, to revisit in the perf work (not
correctness bugs):

- Resolved 2026-11-08 by the Strang choreography: fixed buffer roles (ha
  carries the step's start and finish, hb the rotated start and stage-2
  base, hc the stage-2 output) with four `combine` passes per step (the
  pre and post rotation halves and the two stages) and no `copy_plane`
  at all -- no launch takes one tensor in two slots, so the GF14
  workaround is structurally gone (the gap itself stays filed).
- Ghost lanes (8/N of lanes) run the combine body for FOUR donors each
  since the interpolated ghost fill (the ghost-fill ruling's cost note):
  roughly 12% extra combine work at C256, under 4% at C1000. rhs_y
  accumulates into rhs_x's planes (same summation order, same bits) so
  combine stays under GF13's 31-tensor limit with the four donor tables.
- Each step is its own `do device` region on the host loop (the readback
  schedule wants fewer).
- The smoke case runs the full 100-step solve on the corpus runner
  (interpreter): about 19 s, up from 1.2 s at rung 0.
- The two reductions still run interpreted (GF3): the per-step CFL max and
  the diagnostics sums.

## Scale

Cell size at C`N` is about 10,000 km / N. Memory today is about 400 bytes
per panel cell (about 45 f64 planes and 9 i32 tables), over 6(N + 4)^2 cells:

| Grid | Cell | Panel cells | Memory |
| --- | --- | --- | --- |
| C256 | 39 km | 0.41 M | 0.16 GB |
| C1000 | 10 km | 6.0 M | 2.4 GB |
| C2500 | 4 km | 37.6 M | 15 GB |
| C5000 | 2 km | 150 M | 60 GB |

Storing geometry versus recomputing it per step is a measured trade-off for
the perf work, not a decision for the build.

## Measured baselines (laptop, AC power, debug build, 2026-11-08)

| Command | Time |
| --- | --- |
| `cargo build -p faber` (cold, fresh worktree) | 52 s |
| C8 rung 0, `--device cpu` | 3.4 s |
| C8 rung 0, `--device interpreter` | 1.2 s |
| C64 rung 0, `--device cpu` | 3.6 s |
| C256 rung 0, `--device cpu` | 4.9 s |
| `faber corpus corpus/simulations --target runner --case global-flood/smoke` | 1.2 s |

The cpu route's fixed cost (about 3 s) is JIT compilation in a debug build.
