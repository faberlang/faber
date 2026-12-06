# Corpus Triage (Iterative Root-Cause Analysis)

Use this workflow when debugging corpus failures locally, for example on `hub` using a cached build. Classify failures, locate root causes in `crates/`, deduplicate against open issues, and file actionable `status:triage` issues rather than making ad-hoc fixes during triage. Follow the applicable session rules: suite sweeps and running `faber` are prohibited in agent PR sessions.

## 1. Locate the Binary and Run Core Suites

1. Check the latest cached build and its commit/version:
   - Binary: `/vivi/cache/faber-builds/lean/current/faber` (or `/vivi/cache/faber-builds/full/current/faber`)
   - Metadata: `/vivi/cache/faber-builds/lean/current/meta.json` (or the corresponding `full` metadata)
2. Outside restricted sessions, run the core CPU suites from the `radix` root, saving JSONL output for parsing. Use the selected cached binary as `faber`:
   ```bash
   faber corpus corpus/reference --target clif-jit --device cpu > reference.jsonl
   faber corpus corpus/product   --target clif-jit --device cpu > product.jsonl
   faber corpus corpus/behavior  --target clif-jit --device cpu > behavior.jsonl
   ```

## 2. Group Failures into Broad Buckets

Parse the JSONL (`type == "case"` and `status` is `"fail"` or `"error"`) and bucket by failure mode before drilling into individual cases:

1. **Language Syntax / Surface Drift** — Removed or deprecated syntax, such as `W0064` deprecated I/O polluting empty `+++ text stderr`, `E0508` parenthesized `print (...)`, `E0374` `∴` scope, `E0381` ASCII `==`, or `E0510` removed keywords.
2. **Test Oracle / Diagnostic Code Drift** — The compiler still rejects for the right reason, but the expected error code (such as `E0141`, `E0877`, or `E0547`) or `stderr_contains` fragment changed.
3. **Codegen Failures (`E0002`)** — Cranelift / ISLE rejections (such as unsupported `smax.i128`) or `clif` target declines (`Decline::new(...)`).
4. **MIR / AD Validation Failures (`E0470 mir`)** — MIR type, intrinsic, or return-type mismatches, or AIR reverse-AD companion failures.
5. **Runtime Trap / Exit Code Mismatches** — An expected nonzero trap exits `0` (missing range, overflow, shift, or conversion traps), or an expected `0` hits runtime traps (`ERR017`, `E0479`, exit `70`).
6. **Runtime Output (`stdout`/`stderr`) & Remaining Analysis Errors** — `stdout mismatch` and remaining analysis refusals such as `E0877` or `E0679`.

These are examples, not fixed diagnoses: confirm the current compiler behavior and fixture before classifying a failure.

## 3. Drill Down Serially, Bucket by Bucket

Work one bucket at a time:

1. **Reproduce runtime failures directly:** Corpus JSONL omits runtime stderr on exit mismatches. Outside restricted sessions, run `faber run --target clif-jit --device cpu <path/to/main.fab>` to capture the exact runtime error or output; filter `info[W0064]` noise when needed.
2. **Locate the compiler site in `crates/`:** Search for the exact diagnostic code, `Decline::new` string, or MIR validator message to distinguish a compiler regression from a stale test oracle.
3. **Deduplicate against open issues:** When the workflow permits issue-tracker access, search open `faberlang/radix` issues with `gh issue list --repo faberlang/radix --state open --search ...` for the case name, error code, or message before filing.
4. **File cohesive, pipeline-ready issues:** Group related failures into one or a small handful of issues labeled `priority:p1`, `regression`, and `status:triage`, containing:
   - Exact failing case paths and binary commit/version
   - Observed error, exit, or diff
   - Pointer to the relevant `crates/` file and line
   - Concrete suggested fix (compiler change vs fixture/oracle update)
