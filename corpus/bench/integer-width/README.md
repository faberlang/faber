# Integer width benchmarks

The [#399 report](report-399.md) includes integrated measurements, native
code inspection and the remaining limitations. To interleave two compiler
builds in the same timing session, run

```sh
python3 scripta/bench-integer-compare.py \
  --before "$BEFORE" --before-revision "$BEFORE_REVISION" \
  --after "$AFTER" --after-revision "$AFTER_REVISION"
python3 scripta/bench-integer-compare-test.py
```

The assertion and print pairs reproduce the inferred-width cliff in #399.
Each original runs one million calls. The print cases emit `1000006` and
the assertion cases check that value. The controls sum every result and print
the checksum, so earlier iterations contribute to the observable output.

| Control | Purpose |
| --- | --- |
| `control-u32` | u32 parameters, u64 return |
| `control-u64` | u64 parameters, u64 return, with a wide sum before the return store |
| `control-u64-identity` | Same u64 parameter and return signature without addition |
| `control-wide-return` | Same u64 parameters, u128 return |

All controls use the same u128 checksum. The checksum itself has a cost,
so these are matched whole-program controls, not isolated operation timings.
The original pair also changes the conversion of the u32 loop argument.
The u64 addition has a wider intermediate even when its destination is u64.

## Run

From the repository root, supply a compiler and its source revision or
other precise build identity:

```sh
python3 scripta/bench-integer-width.py --compiler "$(command -v faber)" --revision YOUR_REVISION --jit
python3 scripta/bench-integer-width-test.py
```

The driver checks JIT output before timing when `--jit` is supplied. It builds
each native executable in a separate temporary directory, then interleaves
one warmup and five measured process runs by default. Compilation and JIT
are excluded. Process startup and output capture are included. Each run's
output is checked. `--runs` changes the measured count. JSON reports all
samples in milliseconds, with the warmup first, and the median and
max-minus-min spread of measured runs. Timing is opt-in and has no CI threshold.

To inspect a native object on macOS, for example,

```sh
out=$(mktemp -d)
faber build -t clif corpus/bench/integer-width/assert-u64.fab -o "$out"
otool -rv "$out/assert-u64.o"
llvm-objdump --macho --disassemble --symbolize-operands "$out/assert-u64"
faber cost corpus/bench/integer-width/assert-u64.fab
```

## Baseline

[baseline-1.40.0.json](baseline-1.40.0.json) records the interleaved run on
aarch64-apple-darwin using the 1.40.0-edge rolling compiler. The binary reports `faber 1.40.0`. It includes the
source revision, compiler SHA-256 and all samples. The release predates
the optimization work. Results are platform dependent.

The inspected `assert-u64` object retains the loop and the call to
`compute`. Its relocations reference `wide_limbs_from_i128`,
`wide_limbs_binop`, `wide_limbs_copy` and
`wide_limbs_to_narrow_store`. The linked binary's wide binary helper
reserves 0xe000 bytes through 4 KiB probes, plus 0x150 bytes and 0x60 bytes
of saved registers. Its scalar conversion and 128-bit arithmetic branch
occurs after that prologue. Other branches contain 0x2008- and
0x2010-byte copies. The presence of these copies does not establish that
every copy executes on the scalar branch. The evidence does not establish
heap allocation as the cause of the slowdown.

The static cost report for both assertion variants lists C0 conversion
sites. These relative classes do not measure elapsed time or account for
all native arithmetic costs in this compiler revision.

## Boundary controls

The separate opt-in driver generates English source for widths 63/64/65,
127/128/129, 255/256/257 and 511/512/513. Each width has add, multiply,
floor-divide, remainder and checked-store cases, with small and high-limb
inputs. The matching `inf` cases use the same numeric inputs with unbounded
operands and results. The `inf` store control has no bounded destination.
The fixed store case adds two operands before a checked store to the original
width. A separate untimed overflow case verifies the exact value and store
diagnostic for each selected fixed-store width.

```sh
python3 scripta/bench-integer-boundaries.py \
  --compiler "$(command -v faber)" --revision YOUR_REVISION \
  --width 65 --width 129 --operation add --operation store \
  --input high --jit --evidence-dir "$(mktemp -d)"
python3 scripta/bench-integer-boundaries-test.py
```

Omit the width, operation, input and representation filters to run the full
matrix. Repeat `--representation fixed` or `--representation inf` to select
a representation. Use the same filters, iteration count and run count for
before/after comparisons. Compilation and optional JIT verification occur
outside the timed region. Each executable initializes its inputs before
starting the monotonic clock and formats its results after stopping it.
The measured loop includes two calls, two XOR accumulations and the loop
counter per iteration. Forward and reverse results are checked against
Python integer arithmetic. An odd iteration count keeps both results
observable in the XOR checksums. The calls use the same inputs on each
iteration, so inspect generated code before interpreting timings as operation
costs. The timings include the checksum and loop overhead.

JSON contains each warmup and measured nanosecond sample, the measured median
and range, input and result bit lengths, declared widths and the compiler's
inferred operand and result widths when its debug HIR is available. Expression
bounds are mathematical bounds for the unsigned operands. With `--evidence-dir`, the driver saves source,
HIR, native object disassembly and symbols. Where a wide binary helper is
referenced and available, it also disassembles the linked helper. Inspect
the HIR type table and object relocations for actual inferred types and calls.
The linked helper's prologue can show stack reservation and probes. Static
disassembly alone cannot establish per-path heap allocation counts. Use a
platform profiler for allocation measurements. Missing inspection tools are
reported in the evidence metadata. Compiler or execution failures are
reported in the JSON and make the driver exit nonzero. No timing threshold
is applied.

### Pinned boundary baseline

[baseline-boundaries-1.40.0.json](baseline-boundaries-1.40.0.json) records
all 240 cases and 12 checked-store overflow probes on Darwin arm64. The
compiler identity and hash are in the file. The run used 1001 iterations,
one warmup and three measured native samples per case, with separate JIT
correctness checks. HIR widths were collected in a separate pass from the
same compiler and generated source. Reproduce with the pinned compiler and

```sh
python3 scripta/bench-integer-boundaries.py --compiler /path/to/faber \
  --revision 4cb7eb6e9ba18b5f61805965a3b2050f90e0abc1 \
  --iterations 1001 --runs 3 --jit
```

For example, the 513-bit fixed divide has 513-bit operands and a 1024-bit
inferred expression in the pinned HIR. The object references
`wide_limbs_binop`. On this platform the linked helper's prologue probes
14 pages of 4 KiB, then reserves another 0x150 bytes in addition to 0x60
bytes of saved registers. This is a static stack observation. It does not
establish heap allocation counts or which later branches execute. The
evidence option can reproduce the source, HIR and disassembly for inspection.
