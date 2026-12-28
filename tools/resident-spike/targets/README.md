# Resident target validation experiment

This macOS probe compares serial CLI, language server and compiler API diagnostics on the same emitted C and Go. A separate pass checks real behavior on both targets and CLIF-JIT. Use only trusted short fixtures. This is an experiment with a shared stdout oracle. It does not implement the full corpus runner or judge target-specific policy. In particular, the selected inputs may carry a C diagnostic expectation. Rows record that flag independently.

## Reproduce

Run at the Faber repository root with an installed Faber supporting both emitters, GNU awk, Go with cgo, Xcode command line tools and one LLVM installation supplying clang, clangd, llvm-config and libclang. Use a fresh output directory per source revision. The setup writes ignored files under target/services. Never run competing probes against the same output paths.

```sh
set -eu
p=tools/resident-spike/targets
d=target/services
bash "$p/setup"
GOBIN="$PWD/$d/bin" go install golang.org/x/tools/gopls@v0.25.0
bash "$p/build"
b="$d/bin/probe"
# Single pass from original sources. No prior emission or language server required.
"$b" c run 64 fresh >"$d/fresh64.tsv" 2>"$d/fresh64.log"
# For a comparison, stage every source once. Source paths and IDs come from the same list.
"$b" c stage 1622 all >"$d/staged.tsv"
for lang in c go; do
    for n in 64 800; do
        for mode in cli lsp api; do
            out="$d/$lang-$mode-$n"
            "$b" "$lang" "$mode" "$n" pair >"$out.tsv" 2>"$out.log"
        done
    done
done
"$b" go grouped 800 pair >"$d/go-grouped-800.tsv" 2>"$d/go-grouped-800.log"
bash "$p/batch"
"$b" c run 1622 staged >"$d/joint.tsv" 2>"$d/joint.log"
bash "$p/report"
```

The counts in the comparison and report target this experiment's fixed cohort. Regenerate the set and review coverage before using other revisions. The selector orders short behavior programs by checksum, excluding special expectation and invocation sections. Empty staged files mark unsuccessful emissions. A fresh run emits independently in each target job. A staged run requires matching pre-existing files. Both run modes always include all three targets. A paired check selects only inputs where both translations exist.

## Interpretation

- The C CLI uses syntax-only mode and a precompiled runtime header. The optional cold mode omits that header cache. libclang shares an index and PCH with a fresh unsaved translation unit per call. clangd maintains its own preamble. Consecutive byte-identical updates reuse the previous result only within this fixed document and configuration.
- The Go CLI writes a compiled archive using a prepared import map. The API shares an export importer and checks each file in its own package scope. gopls answers one diagnostic request at a time on a single document. Grouped mode sorts by the exact import block, including sort time. It preserves the source bytes and original IDs.
- Serial check TSV fields are zero-based ID, accepted flag and elapsed microseconds. Wall time includes service startup, checking and reporting. It excludes staging, setup, input preload, shutdown and the three injected error/repair controls. The controls require a known passing first input. Only errors count as rejections. These are different levels of compiler work.
- The execution TSV contains ID, C, Go, CLIF, C-pin flag, source path, C API and Go API. Each worker owns its checkers and reusable output slots. A static rejection never suppresses the real build. Native execution has a three-second timeout. CLIF runs through the CLI with a combined twelve-second limit. Nonzero includes compiler refusals from that CLI. Failure details live under obj. Run writes all outcomes and exits normally on completed measurement, including mismatches. Report checks identity, coverage and static agreement. Neither command is a correctness gate.
