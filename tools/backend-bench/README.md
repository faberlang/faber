# Backend arithmetic probes

These opt-in workloads reproduce three original inputs and two storage variants.
Each executable prints one decimal answer for seed 17 and 20,000,000 iterations.
`squares`, `residue`, and `split` differ only in where the square or remainder
is stored. The expressions in these programs are the experiment: preserve their
shape when comparing compiler changes.

`fsh tools/backend-bench/oracle.fab` computes the three expected answers using
independent arithmetic: a triangular-number formula, modular exponentiation
using repeated addition, and a full period of squared residues. Small tests
are in each source; run `faber test FILE` for each workload and each harness
module. No large timing run is part of those tests.

Create an output directory for each configuration, then record emission, build,
provenance and measurements separately. For example, from the repository root:

```sh
mkdir -p target/backend-bench/sum
fsh tools/backend-bench/command.fab target/backend-bench/sum/emit faber emit -t lir --no-ir-cache tools/backend-bench/workloads/sum.fab
fsh tools/backend-bench/command.fab target/backend-bench/sum/build faber build tools/backend-bench/workloads/sum.fab -t clif --no-ir-cache -o target/backend-bench/sum
fsh tools/backend-bench/capture.fab target/backend-bench/sum/full clif-full /absolute/path/to/faber otool target/backend-bench/sum/sum tools/backend-bench/workloads/sum.fab target/backend-bench/sum/emit.stdout target/backend-bench/sum/sum.o
fsh tools/backend-bench/measure.fab sum target/backend-bench/sum/sum target/backend-bench/sum/sum > target/backend-bench/sum/process.tsv
```

The command runner saves argv, status, elapsed wall-clock time, stdout and stderr.
Use it for text emission and build commands; its process capture decodes text,
so binary outputs must be written by the command to a file, not stdout. Include
those generated files, tool binaries and configuration files in the capture
arguments. Capture records their byte sizes and SHA-256 hashes, compiler version,
host, revision, working-tree status and disassembly (`otool` on macOS or
`objdump` on Linux). It does not infer plugin identity, flags, dependencies or
configuration: record those explicitly, including each provider binary and its
version. Preserve generated artifacts and receipts with the results. Emission
time includes process startup; compare the same operation and cache settings.

Pass distinct executable paths for an actual comparison. The measurement runner
checks status and exact output, rotates executable order for six rounds, and
emits elapsed wall-clock nanoseconds as TSV; discard round 0 as warmup. These
are process times including startup, not CPU times. Save raw samples and report
medians rather than treating any one run as a threshold. Label a complete ISA
binary separately from a minimal driver. A direct Blood arithmetic control is
valid only for its bounded benchmark inputs and does not establish correctness
for arbitrary inputs.

Faber 1.42's `format --common` reports E0049 on the workloads' original `print`
entry point, including when the test section is removed. Keep that entry point
for the frozen LIR comparison; the helper modules format normally. Formatting the
workloads requires a compiler with that formatter defect fixed.

For Blood correctness, reuse the existing small numeric and edge fixtures in
`emitters/blood/tests/fixtures` and their independent expected outputs in
`emitters/blood/tests/verify.fab`. Follow `emitters/blood/tests/README.md` to
run the integration suite with matching compiler, emitter and Blood toolchain;
benchmark timing does not replace those correctness and refusal checks.
