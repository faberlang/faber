# Grouped tensor sums over contiguous rows

The optimization in #4813 targets returned, computed f32 sums whose group keys
are exactly an in-order prefix of a concrete tensor's coordinates. A lane owns
one result and reads the corresponding contiguous range. Its outer coordinates
come from the row ordinal. Its inner coordinates come from the offset in that
range. A group such as `per [i,k]` on a rank-three source still uses the general
grouped algorithm.

The row kernel computes the same partials as the staged version. It intersects
each row with the original global chunks and combines those partials in order.
For [1024,256] the chunk length is 64. For [1025,256] it is 65. Squaring 4096
and adding two unit terms at columns 64 and 65 distinguishes those cases in
binary32. The first sum is 16777218 and the second is 16777216.
[The rounding fixture](../../corpus/behavior/device-programs/grouped-sum-row-rounding/main.fab)
also covers misaligned rows and exceptional inputs.

## Reproduce

Build `faber-thin` with the Metal provider on the parent of #4820 and on the
version under test. Use the [same driver](grouped-row-sums.fab) from this
revision with both executables and the same standard library.

```sh
cargo build --locked -p faber-bundle --no-default-features --features emit-rust,emit-metal --bin faber-thin
target/debug/faber-thin run --no-ir-cache --library-home native --device cpu docs/verification/grouped-row-sums.fab
target/debug/faber-thin run --no-ir-cache --library-home native --device metal docs/verification/grouped-row-sums.fab
target/debug/faber-thin emit --no-ir-cache --library-home native -t metal docs/verification/grouped-row-sums.fab
```

Each output line reports rows, width, round, grouped nanoseconds and explicit
loop nanoseconds. Divide each duration by ten for one call. The driver checks
all rows against the explicit loop and the analytic answer before timing.
Inputs repeat 0 through 7, shifted by row, against a vector of ones. Each
eight columns contribute 92. Every timed call reads and checks one output.

## Observations

The comparison used two debug compiler builds with CLIF JIT. For each build
and backend, two processes each ran one untimed call per form and five batches
of ten calls per shape. The second pass reversed build order. Results are
median milliseconds per call over ten batch means, with the observed range.
The grouped API returns a tensor on both builds. The explicit reference writes
into an existing buffer, so it is a separate comparison. These end-to-end
measurements include dispatch, synchronization and readback. Compilation is
outside the timed loop. All output checks passed.

| Backend | Shape | Original grouped | New grouped | Explicit loop on new build | New route |
| --- | --- | ---: | ---: | ---: | --- |
| CPU KIR | 1024 × 256 | 86.102 (66.613–89.901) | 0.124 (0.101–0.201) | 0.070 | Row |
| CPU KIR | 4096 × 16 | 105.475 (97.592–109.302) | 0.172 (0.141–0.194) | 0.059 | Row |
| CPU KIR | 16 × 4096 | 1.141 (1.012–1.512) | 0.074 (0.070–0.087) | 0.073 | Row |
| CPU KIR | 1 × 65536 | 0.190 (0.159–0.243) | 0.073 (0.069–0.090) | 0.074 | Row |
| Metal | 1024 × 256 | 1.330 (1.121–3.264) | 0.514 (0.195–0.645) | 0.324 | Row |
| Metal | 4096 × 16 | 0.550 (0.500–0.695) | 0.208 (0.180–0.658) | 0.182 | Row |
| Metal | 16 × 4096 | 0.431 (0.336–0.592) | 0.712 (0.331–0.995) | 0.453 | Staged |
| Metal | 1 × 65536 | 0.250 (0.234–0.801) | 0.269 (0.237–0.844) | 1.877 | Staged |

At 1024 × 256 the original three stages initialize, populate and combine
4096 × 1024 f32 partials (16 MiB). The new route has one stage, scalar reads
and no global partials. The CPU gap reflects the original implementation's
large scratch traversal on these shapes. It is not a general CPU speedup.
Device-only time and sustained bandwidth were not isolated. Research hardware
efficiency remains unrated without a verified ceiling at the measured boundary.

A separate exploratory Metal sweep at 65,536 inputs found that the unguarded
row path was slower at 2 × 32768, 4 × 16384 and 8 × 8192. At 32 × 2048 it
was faster. A single row of 65,536 elements also lost parallelism. The current
heuristic retains chunk parallelism on Metal for fewer than 32 rows with width
at least 4096. This threshold is provisional. The two staged controls above
show substantial timing variation even without a change in algorithm.

The [rank-three fixture](../../corpus/device/grouped-rank3-prefix/src/main.fab)
and its KIR test exercise both retained prefix lengths and a strided control.
Check the emitted stages and scratch as well as numerical output when changing
the selection rule.
