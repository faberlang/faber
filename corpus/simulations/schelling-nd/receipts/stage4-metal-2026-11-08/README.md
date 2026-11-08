# Stage 4: Metal timings and route comparison — re-measured on the reviewed model

(2026-11-08, evening pass on the post-review build; the morning
numbers were 14 s / 18 s medians on the pre-fix build.)

Host: Apple M5 Max, AC power, GPU idle before the runs (no other GPU
workload during the session). Fresh processes, `--device metal
--strict-engine --stats-file`, same workloads as the CPU matrix, 3
interleaved reps each. All runs transcript-identical to the oracle and
to the CPU-device runs.

## Wall time (s), post-fix build

| workload | metal samples | metal median | cpu 1t | cpu 4t (best) | metal vs cpu 4t |
| --- | --- | ---: | ---: | ---: | ---: |
| 2D, 57121 cells, ~9.8k moves | 14, 15, 15 | 15 | 419 | 302 | 20.1x |
| 3D, 54872 cells, ~19k moves | 19, 19, 20 | 19 | - | 435 | 22.9x |

Metal stats (3D run): launch_count 9,234,809 (≈ visits × 17 — every
visit pays the full board sweep whether or not it moves); command
submits 9,032; blocking waits 100 (one per round readback, 176.8 ms
total — under 1% of wall); peak device allocation 22.7 MB. The board,
counts, occupancy, cascade and satisfaction state stays resident for
the whole run (P3); the host only uploads the per-round order tables
and reads the move counter and flip bookkeeping.

## Where each route wins

- Metal wins the dynamics everywhere: the per-visit launch sequence
  pipelines behind one command stream, and the board-wide lane passes
  run at GPU lane width. The 4D–6D sweeps (OFF 80–728) only run there.
- The CPU device wins nothing on time, but it carries the exactness
  parity claim: transcript-identical to reference at 1/4/8 threads
  (the 3a requirement).
- The reference runner is the oracle lane (interpreted; a 57k-cell run
  would take hours) — correctness only, never a perf row (A2/P9).
- Integer-only kernels: the f64 Metal restriction never applies —
  every kernel value is i32 or an exact-integer f32 below 2^24 (the
  program now refuses C ≥ 2^24 with `error,cells,…` rather than
  picking silently wrong ranks).

## Ceiling

Both routes pay the same architectural tax: ~visits × C lane-cell work
per run regardless of how few visits move, plus a C×OFF i32 neighbour
table (~190 MB at 6D side 6; ~188 GB at side 20). Removing that is
the coordinate-adjacency engineering pass; the missing device feature
(conditional launch / scatter to skip no-op visits) is GAPS.md 13.
