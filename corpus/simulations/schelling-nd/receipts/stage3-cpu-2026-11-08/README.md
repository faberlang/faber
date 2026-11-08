# Stage 3: CPU-device thread scaling (2026-11-08)

Host: Apple M5 Max (6 P + 12 E cores), AC power throughout, `powermode 2`.
Every run: fresh process, `--strict-engine --stats-file`, workload
`2 239 71 0 0 0 40` (2D Moore, 57121 cells) and `3 38 71 0 0 0 40`
(3D Moore, 54872 cells), interleaved reps. Every completed run is
transcript-identical to the Python oracle (no tolerance; exact integers).
One 8-thread rep-2 sample is missing: an external process deleted the
worktree `target/` mid-matrix (binary vanished, rc 127); the binary was
rebuilt and rep 3 re-run. Raw transcripts and stats JSONs in /tmp/st3
were consumed for the medians below; the summary is the receipt.

## Wall time, 2D (57121 cells, ~9.8k moves, 8 rounds)

| threads | samples (s) | median (s) | vs 1 thread |
| ---: | --- | ---: | ---: |
| 1 | 395, 398, 393 | 395 | 1.00x |
| 2 | 291, 297, 297 | 295 | 1.34x |
| 4 | 279, 291, 274 | 279 | 1.41x |
| 8 | 309, 377 | 343 | 1.15x |

## Wall time, 3D (54872 cells, ~19k moves, 11 rounds)

| threads | samples (s) | median (s) |
| ---: | --- | ---: |
| 4 | 377, 373 | 375 |
| 8 | 399, 406 | 402 |

(1/2-thread 3D runs exceed the 570 s single-command budget; not run -
the 2D family already shows the ceiling.)

## Reading

The per-visit work is a fixed sequence of 16 small lane kernels; the
lane bodies are microseconds, so worker count cannot amortize dispatch,
and 8 workers regress (oversubscribing 6 P-cores). This is the A7/A12
family: parallel *inside* each board-wide pass, launch-bound overall.
Stats files confirm the schedule discipline: ~103 submits with ~100
blocking waits for the 2D run - one per round counter readback,
`blocking_wait_ns` dominated by that scheduled sync. Results are
identical across 1/2/4/8 threads and the reference route (3a held).
