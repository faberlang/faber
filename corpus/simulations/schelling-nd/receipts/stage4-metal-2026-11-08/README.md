# Stage 4: Metal timings and route comparison (2026-11-08)

Host: Apple M5 Max, AC power, GPU idle before the runs (no other GPU
workload during the session). Fresh processes, `--strict-engine
--stats-file`, same workloads as the CPU matrix, 3 interleaved reps
each. All runs transcript-identical to the oracle and to the CPU runs.

## Wall time (s)

| workload | metal samples | metal median | cpu best (4 threads) | metal advantage |
| --- | --- | ---: | ---: | ---: |
| 2D, 57121 cells, ~9.8k moves | 14, 13, 14 | 14 | 279 | 19.9x |
| 3D, 54872 cells, ~19k moves | 18, 18, 18 | 18 | 375 | 20.8x |

Metal stats (3D run): launch_count 9,234,809; command submits 9,032;
blocking waits 100 (one per round readback, 296 ms total - 1.6% of the
18 s wall); peak device allocation 17.9 MB. The board, counts,
occupancy, cascade and satisfaction state stay resident for the whole
run (P3); the host touches the device only for the per-round counter
readback and the per-round order-table uploads.

## Where each route wins

- Metal wins the dynamics everywhere: the 16-launch per-visit sequence
  pipelines behind one command stream, and the board-wide lane passes
  (mask/prio, argmin, counts, cascade, satisfaction - each a whole-board
  sweep per move) run at GPU lane width. The 4D/5D/6D dimension sweeps
  (OFF 80-728) are only practical on Metal at this compiler state.
- The CPU device wins nothing here on time, but it holds the exactness
  contract: transcript-identical to reference at 1/2/4/8 threads, which
  is the 3a requirement, and it runs comfortably at corpus sizes.
- The reference runner is the oracle lane (interpreted; a 57k-cell run
  would take hours) - correctness only, never a perf row (A2/P9).
- Integer-only kernels mean the f64 Metal restriction (A10) never
  applies: confirmed - every kernel value is i32 or exact-integer f32
  (<= 2^24), and no kernel uses floats beyond exact multiplies/compares.
