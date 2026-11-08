# SCIENTIFIC_MODEL.md — the dimension sweep

## Question

Schelling dynamics when the starting share of unhappy agents is held
equal across dimension d (about 15%, the 2D value under the 30% rule):
what happens as d grows? The briefing's predictions, tested — not
assumed:

1. Holding the initial share fixed forces the satisfaction threshold
   toward 50% as the neighbour count grows.
2. Each departure tips more people in higher d (~1 in 2D, ~2–3 in 4D,
   ~6 in 6D, Moore, early moves).
3. So cascades grow: more moves per initially-unhappy person, a larger
   share of agents who ever move, and a more all-or-nothing final state.

## Model

Exactly the model in `README.md` (one host RNG; placement, per-round
visit order and per-round cell order by sorted draws; incremental
integer counts; moves to the least-rank satisfying empty cell; cascade
inheritance on satisfied→unsatisfied flips). For this stage the
threshold numerator is **calibrated** per configuration: the program
measures the initial unhappy share for every uniform numerator k
(1 ‥ OFF, monotone), takes the largest k with share ≤ 15%, and mixes k
and k+1 per agent — each agent's choice drawn from the same stream right
after placement, P(k+1) = q chosen so the expectation is 15%. The
`calib,k,k+1,share_k,share_k1,q` line records the mixture; `init,N` the
achieved share.

Boards keep the cell budget comparable across d (47k–66k cells), all on
a torus with 10% vacancy and 50/50 colours. Every run in the tables
below is oracle-verified (`reference/oracle.py`, exact transcript
match); sweeps ran on the Metal route, one CPU-device cross-check per
family (identical transcript).

## Moore sweep (OFF = 3^d − 1), seeds 71/137

| d | L | C | OFF | calibrated k/k+1 | threshold ≈ | init% | moves / unhappy | ever-moved % | final like | unlike face-pairs % | mean cascade | max cascade | spread / L |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 239 | 57121 | 8 | 2/3 (q .60) | 30% | 14.9 | **1.28** | 18.6 | 0.69 | 29.2 | 1.6 | 13 | 0.53 |
| 3 | 38 | 54872 | 26 | 10/11 (q .18) | 40% | 15.0 | **2.58** | 36.5 | 0.80 | 14.7 | 3.2 | 73 | 1.22 |
| 4 | 16 | 65536 | 80 | 35/36 (q .09) | 44% | 15.0 | **3.41** | 47.0 | 0.84 | 9.7 | 4.3 | 116 | 1.72 |
| 5 | 9 | 59049 | 242 | 112/113 (q .57) | 46% | 15.0 | **3.76** | 51.0 | 0.81 | 9.7 | 4.8 | 194 | 1.97 |
| 6 | 6 | 46656 | 728 | 349/350 (q .48) | 48% | 15.0 | **3.80** | 51.8 | 0.74 | 11.4 | 4.9 | 112 | 2.17 |

(spread = mean Chebyshev distance of a move from its cascade root,
normalized by the side; two-seed averages, both seeds verified)

## Controls (same neighbour count, different dimension)

| config | OFF | moves / unhappy | ever-moved % | mean cascade | spread (cells) |
| --- | --- | --- | --- | --- | --- |
| 2D square r=4, L=256 | 80 | 3.18 | 45.1 | 3.66 | 313 |
| 4D Moore, L=16 | 80 | 3.41 | 47.0 | 4.30 | 27 |
| 2D square r=13, L=216 | 728 | 3.62 | 51.0 | 3.94 | 286 |
| 6D Moore, L=6 | 728 | 3.80 | 51.8 | 4.88 | 13 |

## von Neumann sweep (OFF = 2d)

| d | OFF | moves / unhappy | ever-moved % | mean cascade |
| --- | --- | --- | --- | --- |
| 2 | 4 | 0.87 | 13.1 | 1.09 |
| 3 | 6 | 0.87 | 13.1 | 1.18 |
| 4 | 8 | 0.94 | 13.9 | 1.27 |
| 5 | 10 | 0.96 | 14.2 | 1.34 |
| 6 | 12 | 0.99 | 14.6 | 1.43 |

## Verdicts

1. **Threshold rises toward 50% — HELD.** The calibration needed
   30% (2D), 40% (3D), 44%, 46%, 48% (6D) to keep the initial share at
   15%: with 728 neighbours the initial like-share concentrates so
   tightly around 1/2 that only a near-half threshold leaves anyone
   unhappy.
2. **Each departure tips more in higher d — HELD, with saturation.**
   Moves per initially-unhappy agent: 1.28 → 2.58 → 3.4 → 3.8 → 3.8.
   The briefing's ~1 (2D) and ~2–3 (4D) are close (4D measures slightly
   above, 3.4); the ~6 guess for 6D overshoots — per-departure tipping
   saturates near 4–5 moves per root rather than 6, because a tipper
   quickly finds an already-satisfied destination in high d.
3. **Cascades grow — HELD.** Mean cascade size 1.6 → 4.9; the largest
   cascades grow from ~13 moves (2D) to ~100–320 (d ≥ 4, seed-noisy);
   ever-moved share 18.6% → 52%.
4. **More all-or-nothing — HELD.** In 2D the process touches under a
   fifth of the population and leaves 29% of face pairs unlike; by d ≥ 4
   about half of all agents relocate, unlike face pairs drop to ~10%,
   and the final like-share is set by a global reshuffle (0.74–0.84)
   rather than local patching. Normalized cascade reach (spread/L)
   grows 0.53 → 2.2: in higher d the cascade is simultaneously larger
   in moves and more local in geometry.

**New finding the briefing did not predict:** at equal neighbour count
the cascade statistics nearly coincide across dimension (3.18 vs 3.41
moves/unhappy at OFF=80; 3.62 vs 3.80 at OFF=728) — the neighbour
count, not the dimension, drives cascade growth. What the dimension
does set is the cascade's geometry: the 2D controls spread 286–313
cells to gather their moves, the 4D/6D boards gather the same moves
within 13–27 cells. The von Neumann family seals the point: with only
2d neighbours no dimension cascades at all (moves/unhappy ≤ 1 at every
d).

## Caveats

- Sides are 6–239, not 20–30 at 5–6D: the per-move board-wide lane
  passes that this compiler's device ABI admits (one-mut-buffer lane
  kernels, see GAPS.md) cost O(C·OFF) per move, so side 20 at 6D
  (64M cells × 728 neighbours) is not runnable on this base. The cell
  budget is held comparable (47k–66k) so the dimension comparison is
  internally consistent.
- Cascade "size" counts moves attributed by the inheritance rule
  (satisfied→unsatisfied neighbours of each move inherit the mover's
  root); repeated movers inflate their root's count by design.
- Two seeds per configuration; max-cascade values are seed-noisy (the
  means are stable).
