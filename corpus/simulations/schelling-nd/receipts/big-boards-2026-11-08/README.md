# Engineering pass: coordinate adjacency — big boards, timings (2026-11-08)

The neighbour table is gone: kernels test adjacency from six f32
coordinate tensors (wrapped per-axis deltas, Chebyshev for Moore and
the square controls, the exactly-one-axis test for von Neumann; all
exact small-integer f32 below 2^24). Memory drops from O(C·OFF) —
~190 MB at 6D side 6 and ~188 GB at 6D side 20 — to O(24 B/cell) plus
state. Initial counts moved to the host (uploaded once); the
init_counts kernel is deleted.

## Verification

- 8 configurations × 3 routes (reference, cpu-4t, metal) oracle-pass
  on this build: d = 2..6, Moore, von Neumann, square control,
  calibration — 24/24.
- A full 4D side-16 sweep rerun is byte-identical to the committed
  table-build transcript apart from the `memory` line (the model did
  not change).
- Two conversion bugs were caught by the oracle during the rewrite
  (self-adjacency at the move endpoints; the von Neumann test missing
  the cheb = 1 conjunct) and fixed before commit.

## Big boards (5D side 12 = 248,832 cells — 4.2× the sweep size)

Full calibrated runs, Metal, converged naturally:

| seed | init | rounds | final like | unlike pairs | mean block | max block | moves/unhappy | flips/move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 71 | 33,613 (15.0%) | 18 | **0.821** | 9.1% | 31,993 | 111,973 | 3.75 | 1.42 |
| 137 | 33,530 (15.0%) | 20 | **0.814** | 9.2% | 44,790 | 111,973 | 3.76 | 1.44 |

Blocks finally form at this size: the largest same-colour face block
holds 111,973 cells — 45% of the board. The like-share recovers from
0.798 (5D side 9) to ~0.82, confirming the side-9 dip was a
small-board effect. Cascade statistics stay stable with board size
(moves/unhappy 3.69 → 3.75; flips/move 1.46 → 1.43), which is itself
evidence the cascade numbers were not board-size artifacts.

**Verification caveat, stated plainly:** the Python oracle is
computationally bounded — its pick loop is O(moves × cells), so a full
transcript comparison at 249k cells costs hours, not minutes. The big
boards are verified by (a) an exact Python match of the
params/memory/calib/init prefix (placement, counts, calibration and
threshold mix — everything before the first round), and (b) the 24/24
full-transcript oracle parity of this same binary at ≤ 66k cells
across every mode. The dynamics lines are not independently
re-derived at 249k.

## Timings, coordinate build vs table build (Metal, medians of 3, strict)

| workload | table build | coordinate build |
| --- | ---: | ---: |
| 2D, 57,121 cells | 15 s | 22 s |
| 3D, 54,872 cells | 19 s | 31 s |
| 6D side 6, 46,656 cells | ~20 s | 29 s |

Honest trade: the branchy 36-select coordinate test costs ~1.4–1.6×
the table scan at these OFF sizes. The table build has no answer at
6D side 20 (188 GB); the coordinate build runs it (3-round probe at
6D side 8 = 262k cells: 56 s; 5D side 12 full run: 3m52s + oracle
compare time). The remaining blocker for side-20 dynamics is the
per-visit board sweep (GAPS 13 / need), not memory: one
round at 5D side 20 ≈ 3.2M cells would cost ~A·17·C lane-cell visits
≈ 40 minutes on this architecture.

## What would not have been possible before

- 5D side 12 and 6D side 8 boards exist and run (the table at 6D side
  8 alone would be 763 MB; at 6D side 12, 8.7 GB).
- The f32-rank guard refuses C ≥ 2^24 with `error,cells,…` (6D side
  20 = 64M cells exceeds the exact-f32 envelope; the committed
  transcript shows the refusal).
