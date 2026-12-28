## Source-to-execution ISA comparison

`source-isa.fab` compares two bundled compilers on the same source and a
standalone emitter on canonical LIR lowered from that source by the control
compiler. Run from the repository root with a matching CLIF runtime archive.
Supply an existing scratch parent, the host target triple, and any platform
linker flags. The expected file contains the exact bytes the program prints.
For example, on Apple Silicon:

```sh
printf '10080003809\n' > /tmp/squares-expected
fsh tools/backend-bench/bootstrap/source-isa.fab \
  /absolute/generated-faber-full /absolute/control-faber-full /absolute/faber-emit-isa \
  tools/backend-bench/workloads/squares.fab /tmp/squares-expected \
  /absolute/libfaber_rt_clif.a aarch64-apple-darwin /tmp /usr/bin/cc \
  -framework Security -framework CoreFoundation
```

The script checks that both compilers reject malformed source with matching
status and diagnostics, and that the standalone CLI refuses malformed LIR. It
retains raw output, diagnostics, command receipts, the LIR, objects, adapter,
and executables in a unique directory. All three objects use the unchanged
compiler entry adapter and the same runtime and linker. Successful compiler
diagnostics must match, and each executable must return zero and print the
exact expected bytes. Object byte equality is reported, not required; differing
machine code can have the same behavior. Sizes and single wall-clock samples
include process startup and are observations, not statistical benchmarks. Use
`measure.fab` on the retained executables for repeated, rotated samples. This
manual common link checks execution but does not test each provider's own
build/link route. The standalone route uses control-produced LIR, so it does
not independently check source lowering.

Set `FABER_ISA_REQUIRE_GENERATED_MATCH=1` to require byte-identical objects
from the generated bundled implementation and standalone emitter when they
represent the same implementation and options. Leave it unset when comparing
different implementations, including a Rust-versus-Rust baseline against a
Faber standalone emitter. All three pairwise object comparisons are reported.
