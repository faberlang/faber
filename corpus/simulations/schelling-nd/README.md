# Schelling segregation on a d-dimensional torus

Schelling's segregation model in Faber: two colours on a torus, each
agent content when at least a threshold share of its occupied neighbours
shares its colour, and unhappy agents relocate to cells where they would
be content. The base case (this package) is the 2D proof: Moore-8 neighbourhood
on an L×L torus at the 30% (3-of-8) and 50% (4-of-8) rules. The dimension sweep
generalizes the dimension; the kernel architecture here is already
dimension-blind (a flat board plus a host-built neighbour table), so the
same source runs unchanged when the table describes 3..6 dimensions.

## Model (exact)

- Board: flat `C = L^d` cells (2D here), torus wrap, 10% vacancy:
  `A = 9C/10` agents, colour 1 first `A/2`, colour 2 the rest.
- Satisfaction compares integer counts in exact f32 (all values ≤ 2^24):
  an agent with threshold numerator `num` is satisfied at cell `y` iff
  `occ(y) = 0` or `like(y) * OFF ≥ num * occ(y)`, where `OFF` is the
  neighbourhood size (the denominator of the threshold fraction) and
  `like/occ` count only occupied neighbours. On the 2D Moore board
  (OFF = 8) the 30% rule is `num = 3` and the 50% rule `num = 4`.
- A mover evaluates a candidate cell **as if it had already left**: a
  candidate next to the mover's current cell does not count the mover
  among its occupied/like neighbours.
- Randomness: one host RNG — a 31-bit LCG
  (`st = (1103515245·st + 12345) mod 2^31`, output
  `h = mix(st)`, `mix = xorshift15, ×668265261, xorshift13`) — seeded
  from the CLI seed. Draw order: the placement permutation, then per
  round a visit permutation over agents and a cell-order permutation.
  Permutations are built by sorting fresh draws as keys (stable, ties by
  original index) and inverting into ranks. Nothing random happens on
  the device.
- Dynamics: each round visits all agents in the round's seeded order. An
  unhappy agent moves to the empty cell with the **least rank in the
  round's cell order** among cells where it would be satisfied — uniform
  over the satisfying set (a random permutation restricted to a subset
  orders it uniformly), and `reduce via argmin`'s first-index tie law
  makes the pick identical on every route. If no satisfying empty cell
  exists the agent stays. The run stops after a round with no moves or
  at the round cap (reported).
- Counts update incrementally: each move touches exactly the neighbour
  rows of the two endpoints (`2·OFF` cells), never a board recount.
- Cascades: an agent unhappy at initialization roots a cascade named by
  its initial cell. Whenever a move makes a neighbouring occupant flip
  from satisfied to unsatisfied, that occupant inherits the mover's
  cascade id. The log records every move (destination, cascade id).

## Dimension sweep

`SCIENTIFIC_MODEL.md` holds the d = 2..6 Moore sweep (calibrated to a
15% initial unhappy share), the equal-neighbour-count controls (2D
radius-4 vs 4D Moore, 2D radius-13 vs 6D Moore) and the von Neumann
family, with verdicts on the briefing's predictions. Headline: holding
the initial share fixed drives the threshold to 48% at 6D, moves per
initially-unhappy agent grow 1.28 → 3.8, about half the population
relocates by d ≥ 4 - and the controls show the neighbour count, not the
dimension, is what drives cascade growth.

Usage (d, side, seed, mode, radius, num, cap; num 0 = calibrate):

```sh
target/release/faber run corpus/simulations/schelling-nd --device metal -- 4 16 71 0 0 0 40
```

## Results (the known 2D check)

L = 32, seeds 11/22, round cap 30, Metal route (all routes print the
same numbers for a seed):

| Rule | Final like share | Mean face-block | Largest block | Rounds |
| --- | ---: | ---: | ---: | ---: |
| 30% (3/8), seed 11 | 0.730 | 35.4 | 187 | 6 |
| 30% (3/8), seed 22 | 0.787 | 65.8 | 403 | 4 |
| 50% (4/8), seed 11 | 0.865 | 307.0 | 461 | 8 |
| 50% (4/8), seed 22 | 0.867 | 153.5 | 451 | 6 |

The classic result: the 30% rule settles near three-quarters like
neighbours (0.73–0.79 here), and the 50% rule is markedly sharper
(0.87, blocks several times larger). The dimension sweep builds on
exactly this fixture.

## Verification

`reference/oracle.py` is an independent Python implementation of the
model above (written from these rules, not from the Faber source). It
prints the same transcript format and compares any run cell for cell:

```sh
target/release/faber run corpus/simulations/schelling-nd --device <route> -- 2 8 42 0 0 3 20 > /tmp/t.txt
python3 corpus/simulations/schelling-nd/reference/oracle.py cmp 2 8 42 0 0 3 20 /tmp/t.txt
```

Verified: 12 configurations (L ∈ {8, 12} × rules {3, 4} × 6 seeds) on
each of the three routes — reference, cpu (4 threads), metal — all
`ORACLE PASS`, byte-identical transcripts. There is no float tolerance
anywhere: every device value is an exact integer in f32 or an i32.

The smoke package (`smoke/`) is the served `sim/schelling-nd` corpus
case: the 8×8 seed-42 30% fixture pinned as a `+++ text stdout` oracle,
identical on all three routes.

## Routes and shape

One source runs on `--device interpreter` (sequential oracle), `--device
cpu --threads N` and `--device metal`. The device ABI at this compiler
state admits only lane kernels writing their own coordinate (sequential
kernels: one mut buffer, no scatters — see GAPS.md), so a move is a
fixed sequence of small lane kernels — probe, mask priorities, argmin
pick, apply, counts, occupancy, cascade transfer/flip, satisfaction,
logs, position, counter — each mutating exactly one tensor, all inside
one `do device` region per visit with a per-round readback of the move
counter (the only scheduled sync). The initial counts pass and the
per-move mask/argmin passes are lane-parallel board sweeps (thread-scaling
material); the sequential visit order is the model's own.

Perf notes live in `performance/PATTERNS.md` (A12 and section 5 item 13 cite
this simulation); the timing receipts are under `receipts/`:

| workload | reference | cpu 1t | cpu 4t (best) | metal |
| --- | ---: | ---: | ---: | ---: |
| 2D, 57121 cells, ~9.8k moves | oracle only | 419 s | 302 s | **15 s** |
| 3D, 54872 cells, ~19k moves | oracle only | - | 435 s | **19 s** |

The engineering pass (coordinate adjacency, no neighbour table) trades
~1.4-1.6x of Metal time at these sizes for O(24 B/cell) memory — see
`receipts/big-boards-2026-11-08/` for the trade and the 5D side-12
block-forming runs it enables. The cpu columns are table-build
measurements (re-measuring the CPU device costs ~7 min per sample; the
launch-bound story is unchanged). Adjacency is now tested from
coordinates (six f32 tensors; wrapped per-axis deltas, Chebyshev or
the one-axis von Neumann test) — there is no neighbour table, and the
initial counts pass moved to the host.

Strict engine on every timed run (CPU engine line: clif-jit);
transcripts identical across routes and threads (the 3a contract). The
CPU device is launch-bound (16-17 small lane launches per visit; A12);
Metal pipelines them and holds the whole state resident with one
scheduled readback per round (9k submits / 100 waits per run, under 1%
of wall). Raw transcripts for every sweep run are committed under
`receipts/sweep-transcripts-2026-11-08/`; `reference/collect_stage2.py`
regenerates the SCIENTIFIC_MODEL tables from them.

## Usage

```sh
cargo build --release -p faber
target/release/faber run corpus/simulations/schelling-nd --device metal -- 2 32 11 0 0 3 30
# operands: d, side, seed, mode (0 Moore / 1 vN / 2 2D square), radius, num (0 = calibrate), rounds cap
```
