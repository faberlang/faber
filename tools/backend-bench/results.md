# Arithmetic backend measurements

These are investigation measurements from one shared host, with substantial
load variation. They are not performance thresholds. Each run starts at 17 and
executes 20,000,000 iterations. The independent oracle in `oracle.fab` gives
`199999990000017` for sum, `1138010821` for the modular recurrence, and
`10080003809` for each square/remainder form. Every timed process returned its
expected answer.

The table reports process wall time including startup. For each pair, the order
alternated by round; round zero was discarded as warmup and the remaining five
samples per executable were summarized by their median. The original source
baseline was `143f698fd2b5d07e65c3a28fbdbf1af34e079fec`.

| Backend and workload | Original median | Candidate median | Original executable / object bytes | Candidate executable / object bytes |
| --- | ---: | ---: | ---: | ---: |
| CLIF, combined squares | 18.426 s | 77.489 ms | 5,803,128 / 13,792 | 5,803,128 / 13,896 |
| Faber ISA, modular recurrence | 5.247 s | 247.540 ms | 5,547,528 / 14,512 | 5,547,528 / 14,576 |
| Faber ISA, combined squares | 5.597 s | 148.333 ms | 5,548,272 / 14,936 | 5,548,272 / 15,000 |

CLIF compares the original compiler with the candidate fast-store change. The
ISA comparisons use the original Faber emitter and the guarded candidate on the
same LIR. Both ISA executables are complete programs, manually linked from
objects emitted with `--arch aarch64-apple-darwin --opt basic` using the matching
`ISA_ENTRY_TRAMPOLINE_C` and CLIF runtime. This manual link does not establish
that the normal ISA CLI route works for these programs. The final CLIF object
was byte-identical to the timed candidate; the guarded ISA objects also matched
after integration.

To repeat the timing, build the two configurations from the same workload and
retain both executable and object, run `fsh tools/backend-bench/oracle.fab`,
then use `fsh tools/backend-bench/measure.fab WORKLOAD ORIGINAL CANDIDATE`.
Record raw samples, toolchain hashes, build flags, generated artifacts and
sizes as described in [README.md](README.md). Emission and build times are
separate from the process times above.
