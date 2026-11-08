# Stage 3: CPU-device thread scaling — re-measured on the reviewed model

(2026-11-08, evening pass. The morning matrix below measured the
pre-review build; after the model fixes — as-if-moved pick, flip
bookkeeping — every number was re-measured on the committed code so
these receipts and PATTERNS.md describe the same binary.)

Host: Apple M5 Max (6 P + 12 E cores), AC power throughout, powermode 2.
Every run: fresh process, `--device cpu --threads N --strict-engine
--stats-file`, engine line from the transcript: **`engine: clif-jit`**
(the JIT-compiled host half; `--strict-engine` exited 0 on every run,
so no MIR-interpreter fallback occurred — the ENGINE001/002 family
would have refused it). Every completed run is transcript-identical to
the Python oracle. Workloads: `2 239 71 0 0 0 40` (2D Moore, 57121
cells) and `3 38 71 0 0 0 40` (3D Moore, 54872 cells), interleaved.

## Wall time, 2D (57121 cells, ~9.8k moves), post-fix build

| threads | samples (s) | median (s) | vs 1 thread |
| ---: | --- | ---: | ---: |
| 1 | 431, 407 | 419 | 1.00x |
| 4 | 292, 312 | 302 | 1.39x |
| 8 | 363 | 363 | 1.16x |

(8 threads: single sample — see the morning matrix for a distribution
on the pre-fix build; both builds show the regression past 4.)

## Wall time, 3D (54872 cells, ~19k moves), post-fix build

| threads | samples (s) | median (s) |
| ---: | --- | ---: |
| 4 | 413, 457 | 435 |

## Morning matrix (pre-review build, superseded — kept for history)

2D: 1t {395, 398, 393} → 395; 2t {291, 297, 297} → 295 (1.34x);
4t {279, 291, 274} → 279 (1.41x); 8t {309, 377} → 343 (1.15x).
3D: 4t {377, 373} → 375; 8t {399, 406} → 402.
Two samples of that matrix were lost to an external deletion of the
worktree `target/` mid-run (rc 127); the binary was rebuilt and the
reps re-run — the same failure recurred in the evening sweep and was
handled the same way.

## Reading

The per-visit work is a fixed sequence of 16–17 small lane launches;
the lane bodies are microseconds, so worker count cannot amortize
dispatch, and 8 workers oversubscribe the 6 P-cores (A12). Results are
identical across 1/4/8 threads and the reference route (the 3a
contract). Note on counters: the CPU-device stats file reports
launch_count 0 with 149 submits/waits at 0 ns — JIT-host accounting,
not per-lane-launch counters (the PATTERNS §9 caveat); the
launch-count evidence in the stage-4 receipt comes from the Metal run.
