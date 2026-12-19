# Integer width benchmarks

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
