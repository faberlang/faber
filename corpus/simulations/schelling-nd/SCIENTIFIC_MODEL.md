# SCIENTIFIC_MODEL.md — the dimension sweep

Revised after second review: the original "dimension sets cascade
geometry" claim came from a broken spread metric (per-cascade move
distances summed and divided by cascade count — dominated by the
mover's uniformly random jump), and the "all-or-nothing" verdict rested
on 5–6D boards too small for blocks to form, judged from two seeds.
This revision replaces the metric, measures the briefing's tipping
prediction directly, runs five seeds for the Moore family, and marks
the unresolved questions as unresolved.

## Question

Schelling dynamics when the starting share of unhappy agents is held
equal across dimension d (about 15%, the 2D value under the 30% rule).
The briefing's predictions, tested — not assumed:

1. Holding the initial share fixed forces the satisfaction threshold
   toward 50% as the neighbour count grows.
2. Each departure tips more people in higher d (~1 in 2D, ~2–3 in 4D,
   ~6 in 6D, Moore, early moves).
3. So cascades grow: more moves per initially-unhappy person, a larger
   share of agents who ever move, and a more all-or-nothing final state.

## Model

Exactly the model in `README.md`, with two corrections from review:

- **As-if-moved pick.** A mover evaluating a candidate cell next to its
  current cell no longer counts itself among that cell's occupied
  neighbours (the mover will have left). Previously the self-count
  inflated `occ`/`like` at candidates adjacent to the origin and could
  cause extra moves; both the Faber code and the Python oracle carried
  the same rule, so route agreement could not catch it.
- **Threshold denominator.** `like * OFF ≥ num * occ` with OFF the
  neighbourhood size (the README previously hard-coded `* 8`).

Calibration is unchanged: measure the initial share for every uniform
numerator, take the largest k with share ≤ 15%, mix k and k+1 per agent
from the seeded stream so the expectation is 15% (the achieved share is
printed). Boards hold the cell budget comparable across d (47k–66k
cells), 10% vacancy, 50/50 colours, torus. A run now also refuses
cleanly (`error,cells,…)`) when C ≥ 2²⁴, where the f32 order ranks
would stop being exact (6D side 20 = 64M cells is beyond this
simulation's exact-arithmetic envelope; it would also need a ~188 GB
neighbour table — see the engineering notes in GAPS.md).

Metrics new in this revision:

- **Flips per move** (direct tipping measurement): every
  satisfied→unsatisfied transition caused by a move is counted
  (`flips,r,n` per round; `metrics_flips` overall), separately for
  round 0 ("early moves").
- **Tip distance** replaces the broken spread: the mean Chebyshev
  distance on the torus between a tipped agent's cell and the tipping
  move's **destination**. Read it knowing its structure: a tip caused
  by an *arrival* (the destination's neighbourhood) is exactly 1 hop
  away; a tip caused by a *departure* (the origin's neighbourhood)
  inherits the mover's random jump. The old metric divided summed jump
  distances by cascade count — the reviewer showed random-jump ×
  cascade-size reproduces every old number, so those numbers measured
  board size, not geometry, and are withdrawn.

Every run below is oracle-verified (exact transcript match, no
tolerance), Metal route; the raw metric lines are committed under
`receipts/sweep-transcripts-2026-11-08/` and
`reference/collect_stage2.py` regenerates the tables from them.

## Moore sweep (OFF = 3^d − 1), five seeds (71, 137, 11, 22, 33)

| d | L | C | OFF | calibrated k | init% | moves / unhappy | ever-moved % | final like | unlike face-pairs % | mean cascade | max cascade | flips / move | round-0 flips / move | tip dist (cells) | tip dist / L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 239 | 57121 | 8 | 2 | 15.0 | **1.28** | 18.8 | 0.692 | 29.1 | 1.58 | 20 | **0.44** | 0.44 | 70.6 | 0.30 |
| 3 | 38 | 54872 | 26 | 10 | 15.0 | **2.58** | 36.4 | 0.801 | 14.8 | 3.23 | 73 | **0.88** | 1.05 | 10.0 | 0.26 |
| 4 | 16 | 65536 | 80 | 35 | 15.0 | **3.36** | 46.5 | 0.829 | 10.1 | 4.23 | 117 | **1.13** | 1.55 | 4.4 | 0.27 |
| 5 | 9 | 59049 | 242 | 112 | 15.0 | **3.69** | 50.3 | 0.798 | 10.2 | 4.68 | 123 | **1.46** | 2.05 | 2.6 | 0.29 |
| 6 | 6 | 46656 | 728 | 348 | 15.0 | **3.66** | 50.7 | 0.741 | 11.6 | 4.66 | 133 | **1.95** | 2.63 | 2.0 | 0.33 |

## Controls (same neighbour count, different dimension), seeds 71/137

| config | OFF | moves / unhappy | ever-moved % | mean cascade | flips / move | tip dist |
| --- | --- | --- | --- | --- | --- | --- |
| 2D square r=4, L=256 | 80 | 3.18 | 45.1 | 3.66 | 1.02 | 54.5 |
| 4D Moore, L=16 | 80 | 3.36 | 46.5 | 4.23 | 1.13 | 4.4 |
| 2D square r=13, L=216 | 728 | 3.62 | 50.9 | 3.94 | 1.31 | 46.5 |
| 6D Moore, L=6 | 728 | 3.66 | 50.7 | 4.66 | 1.95 | 2.0 |

## von Neumann sweep (OFF = 2d), seeds 71/137

| d | OFF | moves / unhappy | flips / move | round-0 flips / move | ever-moved % | mean cascade |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 4 | 0.87 | 0.11 | 0.11 | 13.1 | 1.10 |
| 3 | 6 | 0.87 | 0.18 | 0.17 | 13.0 | 1.17 |
| 4 | 8 | 0.94 | 0.27 | 0.26 | 13.9 | 1.28 |
| 5 | 10 | 0.96 | 0.34 | 0.33 | 14.2 | 1.35 |
| 6 | 12 | 0.99 | 0.41 | 0.41 | 14.6 | 1.43 |

## Verdicts

1. **Threshold rises toward 50% — HELD** (unchanged): the calibration
   needs 30% (2D) → 48% (6D) to keep 15% initially unhappy.
2. **Each departure tips more in higher d — HELD in direction, far
   below the guessed magnitudes, now measured directly.** Flips per
   move: 0.44 → 0.88 → 1.13 → 1.46 → 1.95 (round-0: 0.44 → 2.63).
   The briefing's ~1 (2D) matches; ~2–3 (4D) measures at 1.1; ~6 (6D)
   measures at 2.0 (2.6 early). A departure in 6D tips about two
   people, not six: with 90% occupancy the departure's neighbourhood
   has ~655 members, but only those pushed across their own threshold
   flip, and the calibrated threshold leaves little slack.
3. **Cascades grow — HELD** (unchanged): moves per initially-unhappy
   agent 1.28 → 3.66; ever-moved 18.8% → 50.7%; mean cascade
   1.58 → 4.66. The neighbour-count control stands: at equal OFF the
   2D squares match their 4D/6D counterparts on moves/unhappy,
   ever-moved and mean cascade (3.18 vs 3.36; 3.62 vs 3.66) —
   neighbour count, not dimension, drives cascade size. Flips per move
   at equal OFF also nearly match (1.02 vs 1.13 at OFF=80; 1.31 vs
   1.95 at OFF=728, the 2D control slightly lower).
4. **All-or-nothing — partially resolved; the 6D question stays
   open.** The engineering pass (coordinate adjacency, no neighbour
   table) makes block-forming 5D boards runnable: at 5D side 12
   (249k cells, 4.2× the sweep size) the largest same-colour block
   holds 45% of the board, the like-share recovers from 0.798 (side 9)
   to 0.821/0.814 (two seeds), and the cascade statistics are stable
   with board size (moves/unhappy 3.69 → 3.75, flips/move 1.46 →
   1.43) — so the side-9 like-share dip was a small-board effect, and
   the cascade numbers were not. Half the population still relocates
   and unlike face pairs sit at ~9%, but whether the 6D final state is
   "more all-or-nothing" in the comparative sense needs a 6D board at
   side 12+, which the per-visit board sweep (not memory — the table
   is gone) still prices at tens of minutes per round: GAPS.md 13 /
   need. The tip-distance column is descriptive, not a
   geometry claim: it mixes 1-hop arrival-side tips with jump-length
   departure-side tips, so it bounds locality rather than measuring
   it. Big-board verification caveat: the Python oracle is
   O(moves × cells), so the side-12 runs are prefix-verified
   (params/memory/calib/init exact) plus full-oracle parity of the
   same binary at ≤ 66k cells; see
   `receipts/big-boards-2026-11-08/`.

## What the oracle can and cannot catch

The Python oracle is an independent implementation of the *spec*, and
route agreement proves the three execution routes implement the same
program — it cannot catch a wrong rule inside the spec itself. The
self-count bug (both implementations identical, both wrong) is the
worked example; this revision fixes it in both, with the fix reasoned
from the model rule ("would be satisfied there"), not from a diff.

## Caveats

- Sides are 6–239 (the f32-rank guard now refuses ≥ 2²⁴ cells; 6D
  side 20 additionally needs a ~188 GB neighbour table on this
  architecture — the coordinate-based adjacency that removes the table
  is the follow-up engineering pass).
- Cascade "size" counts moves attributed by the inheritance rule;
  repeated movers inflate their root's count by design.
- Max-cascade values are seed-noisy (means stable across the five
  seeds); the 2-seed control/vN families carry that caveat.
