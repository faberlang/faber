# Checked CLIF remainder store chain

The three square-sum forms have identical results for inputs where the typed
square store is valid. In the combined form, production MIR gives the product a
signed 128-bit type and the remainder by 1009 a `u16` type. The matcher rejected
that remainder because it accepted only signed-wide and `i64` arithmetic. The
unmatched wide product followed by narrow remainder entered the exact wide-limb
and arbitrary-precision runtime path on every iteration. A sample of the baseline
native executable showed time in `inf_binary`, `inf_release`, and conversions
between wide limbs and arbitrary-precision values.

The store matcher now admits a narrow trapping-integer remainder when its full
range fits the signed carrier. It explicitly checks that range before committing
any result and replays the original statements if it is violated. Signed carrier
overflow, an invalid divisor, a failed conversion, and an out-of-range final
store also take exact replay. Speculative dynamic division substitutes a safe
divisor before computing, including when an earlier overflow has corrupted it.
No range is inferred from the benchmark constants.

At baseline commit `143f698fd2b5d07e65c3a28fbdbf1af34e079fec`, temporary tracing
of the actual CLIF path captured the MIR and pre-optimization CLIF. The combined
MIR contains the wide product, narrow remainder, wide addition, and final store;
the typed-remainder form instead gives the remainder an `i64` type. After the
change, pre-optimization CLIF has checked multiply and add, the explicit `u16`
range test, and the original helper calls in a cold block. AArch64 object
inspection shows the corresponding native multiply, overflow checks and hot
remainder arithmetic, with a branch to cold replay. The trace and object
captures are local build artifacts under `target/`; tracing is not part of the
compiler. Post-optimization CLIF was not captured, so the object code is the
available evidence after optimization.

The 20-million-iteration native workload was measured with one warmup followed
by three recorded rounds for each executable. Baseline elapsed times were
53.148, 28.439, and 33.347 seconds; the candidate took 0.1092, 0.1064, and
0.1018 seconds. All six runs returned `10080003809`. The machine was busy with
other builds, so these are comparative observations rather than stable latency
claims. The candidate executable predates a structural refactor of the matched
step and range-check helper; the final source was rebuilt and its tests rerun.

`clif_store_probe.fab` checks the three forms, positive and negative divisors,
a product outside `i64`, cancellation, and an overflowed speculative divisor
that would otherwise become zero. `clif_store_overflow.fab` and
`clif_store_zero.fab` are executable failure probes; both must exit 70 and report
their respective integer overflow or division failure. These source-level
checks do not independently assert the emitted hot and cold paths; those were
inspected in the captures above.
