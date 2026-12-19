# Native integer costs

This report closes the measurement work for #399 and #413. The original
million-call reproductions now retain the loop and call and show a much smaller
u64 cliff. Wider fixed arithmetic still has measurable helper costs. The
results describe one AArch64 macOS host and do not establish portable timings.

## Builds and method

The baseline is the published rolling 1.40.0-edge compiler from
`4cb7eb6e9ba18b5f61805965a3b2050f90e0abc1`, SHA-256
`dca84f59ce71112f9c260591ff1be42ec7a0b33170d1fef406fcc3eddd5ee5bf`.
The integrated compiler was built with `cargo build --locked -p faber` at
`690923e3e5fecd6e3608600c86443aea3d332a3e`, SHA-256
`257f221add437965829eeee89b6e39246efced4279963bd12fdebb46d5998148`.
It contains the merged changes through `7d5b982d` and the range fix described
below. The compiler itself used the development profile. Both builds emitted
speed-optimized native CLIF objects and linked their embedded release runtime
archives. Compiler build time and JIT execution are outside the timing.

The paired driver alternates compiler order and rotates fixtures across rounds.
It discards one warmup and reports five measured process runs, including process
startup and output capture. JIT and every native output are checked. Host load
changed between the earlier separate runs, so the table uses the paired run.
The control checksums consume every result and add their own arithmetic cost.

| Fixture | Before ms | After ms | Before spread ms | After spread ms |
| --- | ---: | ---: | ---: | ---: |
| assert-u32 | 4.72 | 4.74 | 0.36 | 0.56 |
| assert-u64 | 424.98 | 6.70 | 3.33 | 0.87 |
| print-u32 | 4.86 | 4.98 | 1.29 | 0.29 |
| print-u64 | 416.83 | 8.70 | 9.51 | 1.53 |
| print-u128 | 506.87 | 29.26 | 23.73 | 2.33 |
| control-u32 | 644.98 | 26.02 | 2.74 | 1.07 |
| control-u64 | 1061.08 | 28.25 | 23.75 | 1.73 |
| control-u64-identity | 644.29 | 25.69 | 4.52 | 1.17 |
| control-wide-return | 923.14 | 27.52 | 6.92 | 1.51 |

[All paired samples](evidence-399/paired.json) include the warmup. The assertion
u64/u32 ratio changed from 90.0 to 1.41, and the printed ratio from 85.8 to
1.75. The u128 case still performs multiword work. The matched identity and
wide-return controls distinguish call and checksum overhead from addition and
the return conversion. These are whole-program measurements.

## Width boundaries

The boundary driver covers 63/64/65, 127/128/129, 255/256/257 and
511/512/513 bits, five operations, small and high inputs, and fixed and explicit
`inf` representations. Each case uses 1,001 iterations, one warmup and three
measured native runs. The timed loop includes two calls, XOR accumulation and
the loop counter. Setup and formatting occur outside the clock. Python integer
arithmetic supplies the expected forward and reverse results. The JSON files
contain every sample, median, spread, declared and actual widths, HIR widths,
and JIT status.

[Before](evidence-399/boundaries-before.json) and
[after](evidence-399/boundaries-after.json) each contain 240 successful cases.
All 120 fixed cases retained finite inferred operand and result widths, and all
120 explicit `inf` controls retained unbounded types. HIR widths matched
between builds. All 12 checked-store overflow probes passed on both JIT and
native for each build. The driver checks the exact overflow value and the
`checked` store identity. The table shows high-input fixed medians in
microseconds, before → after. The JSON also includes small and `inf` cases.
The two boundary runs were sequential, so host drift can affect their
comparison. The paired million-call results above provide the interleaved
comparison.

| Bits | Add | Multiply | Divide | Remainder | Store |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 63 | 6.3 → 4.2 | 3543.8 → 53.8 | 11.4 → 7.6 | 11.4 → 7.7 | 8.1 → 5.0 |
| 64 | 3514.8 → 54.4 | 1836.0 → 29.8 | 19.2 → 12.1 | 18.6 → 12.2 | 1359.2 → 6.6 |
| 65 | 2759.3 → 71.3 | 4591.5 → 1005.9 | 2870.8 → 72.7 | 2819.0 → 75.5 | 2808.9 → 71.8 |
| 127 | 948.6 → 47.0 | 4310.0 → 1011.3 | 2848.4 → 74.4 | 2788.0 → 73.1 | 2907.3 → 73.1 |
| 128 | 3484.3 → 995.5 | 2316.0 → 92.2 | 954.4 → 47.7 | 959.1 → 49.2 | 2190.5 → 69.9 |
| 129 | 3397.0 → 988.6 | 4367.5 → 1058.4 | 8333.4 → 1032.3 | 8066.2 → 1030.6 | 3412.0 → 995.6 |
| 255 | 1439.8 → 73.8 | 4297.8 → 1042.9 | 9953.8 → 1035.8 | 9650.0 → 1032.2 | 3344.4 → 1002.3 |
| 256 | 3486.8 → 1020.2 | 2383.6 → 113.7 | 7448.9 → 114.7 | 6991.7 → 116.5 | 2443.1 → 551.3 |
| 257 | 3669.4 → 1027.9 | 4608.3 → 1134.8 | 8680.1 → 1067.0 | 8061.9 → 1068.5 | 3490.9 → 1022.0 |
| 511 | 1494.9 → 83.5 | 4436.8 → 1117.1 | 9819.2 → 1039.9 | 9522.3 → 1042.5 | 3462.0 → 1036.9 |
| 512 | 3603.7 → 1082.6 | 2483.0 → 159.4 | 7436.2 → 131.7 | 8892.9 → 133.7 | 2575.6 → 560.0 |
| 513 | 3889.2 → 1050.5 | 4749.5 → 1269.2 | 8715.8 → 1104.0 | 8195.4 → 1087.1 | 3676.7 → 1064.3 |

The remaining costs include multiword storage, copying, division and
remainder, and explicit unbounded arithmetic. The cost of formatting and
process startup is excluded from the boundary clock. Small-input and high-input
paths can differ substantially. Width changes also alter inferred result
widths, so adjacent rows do not isolate one machine instruction.

## Lowering and cost

On the inspected assertion u32 object, the compute function has a 16-byte
saved-register frame and no wide-limb calls. For the u64 assertion, the
compute function reserves 112 bytes plus 80 bytes of saved registers in both
builds. The baseline calls `wide_limbs_from_i128` twice, `wide_limbs_binop`,
`wide_limbs_copy` and `wide_limbs_to_narrow_store` on the arithmetic path.
The integrated success path uses native add and carry checks. The original
limb path remains in the function as a cold fallback. The object therefore
still references those helpers. A symbol list alone cannot establish which
path executes.

The baseline linked `wide_limbs_binop` prologue reserves 0xe000 through 4 KiB
page probes, plus 0x150 and 0x60 bytes of saved registers, for 57,776 bytes
in that frame. The integrated helper reserves 0x80 bytes before calls to
its bounded helpers. Those callees have their own frames. The u64 product
object uses native product halves without a `wide_limbs_binop` reference.
The 129-bit divide object still calls it. The 128-bit-input printed sum
also retains a wide binary call. These observations are static and do not
measure heap allocations.

The existing `bounded_integer_operations_do_not_allocate` test counts zero
heap allocations for its six 512-bit shift, bitwise and power helper calls
with caller-owned slots. This does not measure allocation counts for the
complete programs or every arithmetic path. No end-to-end allocation profiler
was used.

The assertion cost reports retain C0 conversion sites. The integrated report
also lists the u32 + u32 → u64 and u64 + u64 → 128-bit arithmetic widths.
The latter route is conditional and the generated success path can fuse
the return store. The label does not promise a helper call. The
[arithmetic probes](cost-probes.fab) also show a 64-bit product, a fixed
129-bit division and an explicit `inf` operation. Both JIT and native pass
their assertions.

`faber cost` fails with E1741 on the printed and timed boundary programs
because their console/time projections do not resolve to a local value in
the cost lowering path. This occurred on both builds. The arithmetic-only
probe permits inspection of those operations independently. Supporting
these projections in cost remains a follow-up. The conditional route
labels also cannot describe every fusion or cold branch.

## Correctness and limits

The integrated matrix preserves the baseline HIR widths and verifies all
outputs. Additional signed and unsigned boundary controls compare JIT and
native results, exit status, error identities and the order of effectful
arguments. Fourteen add/sub cases and one intermediate-returning-to-range
case matched across the 1.40.0-edge baseline and integrated build, in both
JIT and native execution. The checked-store
probes exercise recovery and overflow separately. Division by zero retains
ERR032.

The existing [store recovery](../../behavior/exact-integer/narrow-failable-default-store-overflow/main.fab),
[division recovery](../../behavior/exact-integer/narrow-failable-division-default/main.fab)
and [store identity](../../behavior/exact-integer/traps-at-the-store-with-the-store-identity-1/main.fab)
fixtures also produced matching JIT and native outcomes on the integrated build.

The #287 saturating chain returns 18446744073709551611 on both integrated
backends. The release baseline traps with ERR033. The correction predates
this epic in #367, commit `5ece25a3`. It is an existing semantic ruling.

The first integrated development compiler panicked on ten fixed 127-bit
cases and the corresponding overflow probe. The pre-existing
`integer_range` calculation shifted into the sign bit and then subtracted
one. The fix computes the same inclusive bound without signed overflow.
An independent unsigned oracle checks every width through 127 and the
128-bit boundary remains outside the i128 range API. The published
integrated results above were rerun after this fix.

## Reproduce

From the repository root, use the pinned baseline and integrated compiler
binaries identified above. Substitute their paths for `BEFORE` and `AFTER`.

```sh
python3 scripta/bench-integer-compare.py \
  --before "$BEFORE" --before-revision 4cb7eb6e9ba18b5f61805965a3b2050f90e0abc1 \
  --after "$AFTER" --after-revision 690923e3e5fecd6e3608600c86443aea3d332a3e
python3 scripta/bench-integer-boundaries.py --compiler "$BEFORE" \
  --revision 4cb7eb6e9ba18b5f61805965a3b2050f90e0abc1 --iterations 1001 --runs 3 --jit
python3 scripta/bench-integer-boundaries.py --compiler "$AFTER" \
  --revision 690923e3e5fecd6e3608600c86443aea3d332a3e --iterations 1001 --runs 3 --jit
"$AFTER" cost --json corpus/bench/integer-width/assert-u64.fab
"$AFTER" cost --json corpus/bench/integer-width/cost-probes.fab
out=$(mktemp -d)
"$AFTER" build -t clif corpus/bench/integer-width/assert-u64.fab -o "$out"
llvm-objdump -d -r "$out/assert-u64.o"
llvm-objdump --disassemble-symbols=___faber_clif_v1_wide_limbs_binop -d "$out/assert-u64"
cargo test --locked -p faber-host-clif bounded_integer_operations_do_not_allocate
```

Use `--evidence-dir` on the boundary driver to retain source, HIR, object
disassembly and symbols. Symbol spellings and disassembly tools vary by
platform. Timing is opt-in and has no CI threshold.
