# AArch64 wide-remainder probes

`edge.fab` exercises positive and negative operands, a signed minimum,
power-of-two and other divisors, and products or divisors outside i64.
`zero.fab` exercises the division-by-zero error. These are focused probes,
not a complete i128 oracle or an ISA ownership-cutover proof.

Run the co-located arithmetic assertions with:

```sh
faber test tools/backend-bench/isa-edges/edge.fab
```

To exercise the pure-Faber emitter on macOS/AArch64, build it from the desired
revision and compile both probes. `TRAMPOLINE` is a file containing the
unchanged `ISA_ENTRY_TRAMPOLINE_C` from `crates/faber/src/package/clif_build.rs`;
`RUNTIME` is the matching Faber CLIF runtime archive. Supply both paths from
the compiler build being tested. The runtime link is necessary for the full
Faber program and its diagnostics.

```sh
(cd emitters/isa && faber build --target clif --out-dir target .)
mkdir -p target/isa-edges
for name in edge zero; do
  faber emit -t lir "tools/backend-bench/isa-edges/$name.fab" -o "target/isa-edges/$name.lir"
  emitters/isa/target/faber-emit-isa emit --arch aarch64-apple-darwin --opt basic \
    < "target/isa-edges/$name.lir" > "target/isa-edges/$name.o"
  clang -O3 "$TRAMPOLINE" "target/isa-edges/$name.o" "$RUNTIME" \
    -Wl,-dead_strip -framework Security -framework CoreFoundation -o "target/isa-edges/$name"
done
target/isa-edges/edge
target/isa-edges/zero
```

The first program prints `1`, `2`, `-2`, `-1`, `0`, `0`, `2`, `-2`, `7`,
`-7`, one per line, and exits zero. The second exits 70 with the runtime's
integer-division error. Inspect the object with `otool -tvV` to verify the
native `sdiv` and the retained 128-step fallback.
