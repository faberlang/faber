# Corpus Triage (Iterative Root-Cause Analysis)

Use this workflow when debugging corpus failures locally or from `corpus.yml`
artifacts. Classify failures, locate root causes in `crates/` (or `emitters/` /
`emitters-rs/`), deduplicate against open issues, and file actionable issues
rather than making ad-hoc fixes during triage.

## 1. Locate the Binary and Run Core Suites

1. Check the build version and commit (via `faber --version --verify`,
   `faber update --edge`, or the pinned `corpus.yml` artifact):
   - Binary: an installed `faber` (`faber-edge` / `faber-danger-zone`) or a
     local `target/debug/faber-full`.
2. Run the core CPU suites from the repository root, redirecting JSONL output
   to files for parsing (pass `--no-ir-cache` when isolating IR cache issues or
   confirming clean cold behavior):
   ```bash
   faber corpus corpus/reference --target clif-jit --device cpu > reference.jsonl
   faber corpus corpus/product   --target clif-jit --device cpu > product.jsonl
   faber corpus corpus/behavior  --target clif-jit --device cpu > behavior.jsonl
   ```
3. For multi-target comparisons or diagnostic lookups:
   ```bash
   faber corpus search --diagnostic E0877          # locate embedded cases exercising a code
   ./scripta/corpus-legs --suite corpus/reference clif-jit roundtrip
   python3 scripta/corpus-legs-compare.py <base-dir> <cand-dir>
   faber test --library-home native <file-or-pkg>  # run co-located +++ faber test sections
   ```

## 2. Group Failures into Broad Buckets

Parse the JSONL (`type == "case"` and `status` is `"fail"` or `"error"`) and
bucket by failure mode before drilling into individual cases:

1. **Language Syntax / Surface Drift** — Removed or deprecated syntax, such as
   `W0064` deprecated I/O polluting empty `+++ text stderr`, `E0374` `∴` scope,
   `E0381` ASCII `==`, or retired keywords.
2. **Test Oracle / Diagnostic Code Drift** — The compiler rejects for the right
   reason, but the expected error code or `stderr_contains` fragment changed.
3. **Codegen Failures (`E0002`)** — Cranelift / ISLE rejections or target
   declines (`Decline::new(...)`).
4. **MIR / LIR / AIR / KIR Validation Failures** — IR type, intrinsic,
   `proven_range`, return-type, or reverse-AD companion validation mismatches.
5. **Runtime Trap / Exit Code Mismatches** — An expected nonzero trap exits `0`
   (missing range, overflow, shift, or conversion trap), or an expected `0` hits
   a runtime trap (`ERR017`, `E0479`, exit `70`).
6. **Runtime Output (`stdout`/`stderr`) & Remaining Analysis Errors** — Output
   mismatches, IR cache staleness (re-verify with `--no-ir-cache`), or analysis
   refusals.

These are starting buckets, not fixed diagnoses: confirm the current compiler
behavior and fixture before classifying a failure.

## 3. Drill Down Serially, Bucket by Bucket

Work one bucket at a time:

1. **Reproduce directly:** Corpus JSONL omits runtime stderr on exit mismatches.
   Run `faber run --target clif-jit --device cpu <path/to/main.fab>` (or
   `faber check --lower`, `faber test --library-home native`, or
   `faber debug mir|air|device-kernels`) to capture the exact diagnostic or
   runtime error. Re-run with `--no-ir-cache` if a failure disappears on second
   run or looks stale.
2. **Locate the compiler site:** Search `crates/` (or `emitters/` /
   `emitters-rs/`) for the diagnostic code, `Decline::new` message, or IR
   validator error to distinguish a compiler regression from a stale oracle.
3. **Deduplicate against open issues:** Search open `faberlang/faber` issues
   (`gh issue list --repo faberlang/faber --state open --search ...`) by case
   name, diagnostic code, or message before filing.
4. **File cohesive, actionable issues:** Group related failures into focused
   issues containing:
   - Exact failing case paths and binary commit/version
   - Observed error, exit code, or diff (including whether `--no-ir-cache`
     changed the result)
   - Pointer to the relevant source file and line
   - Concrete suggested fix (compiler/emitter change vs. fixture/oracle update)
