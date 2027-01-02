# Verification Probes

Opt-in local developer verification probes for Faber. This suite runs bounded, repeatable checks over existing on-disk corpus fixtures and writes JSONL receipts under `target/verification-probes/`.

CI workflows, check policy, existing baselines, shared runner source, and existing scripts remain untouched.

## Modules

| Module | Role |
| --- | --- |
| [`src/receipt.fab`](src/receipt.fab) | Canonical 6-field `ResultKey`, `RunMetadata`, `ProbeResult`, `Receipt`, strict JSONL serialization/parsing, and key-set diffing |
| [`src/covering.fab`](src/covering.fab) | Deterministic pairwise (`t=2`) covering array generator, bounded-universe selector, and independent pair verifier |
| [`src/compare.fab`](src/compare.fab) | Report-only baseline-vs-candidate receipt comparator separating current candidate failures from deltas |
| [`src/reject_identity.fab`](src/reject_identity.fab) | Cross-locale reject diagnostic identity probe over core locales in `locale/registry.toml` |
| [`src/feature_pairs.fab`](src/feature_pairs.fab) | Pairwise `feature × mode × target` probe over on-disk `corpus/reference` and `corpus/product` fixtures |
| [`run.fab`](run.fab) | `fsh` CLI entry point providing `--smoke`, `--compare`, and `--corrupt` |

## Usage

### Bounded smoke run

Writes the canonical JSONL receipt to `target/verification-probes/smoke-latest.jsonl` by default:

```sh
fsh tools/verification-probes/run.fab --smoke
```

Override output path, compiler binary, or repository root with `--out`, `--faber`, and `--root`:

```sh
fsh tools/verification-probes/run.fab --smoke --out target/verification-probes/smoke-run1.jsonl
```

### Two smoke runs and unchanged comparison

```sh
fsh tools/verification-probes/run.fab --smoke --out target/verification-probes/smoke-run1.jsonl
fsh tools/verification-probes/run.fab --smoke --out target/verification-probes/smoke-run2.jsonl
fsh tools/verification-probes/run.fab --compare target/verification-probes/smoke-run1.jsonl target/verification-probes/smoke-run2.jsonl
```

Pass `--json` to `--compare` for machine-readable JSON output.

### Deliberately corrupted receipt comparison

Generates a semantically corrupted receipt (first `pass` → `refused` with `E9999`/`parse`, second `pass` → `compile_failure` with `fault_count=2`, and last row dropped when ≥ 3 rows exist) and compares it against the clean baseline:

```sh
fsh tools/verification-probes/run.fab --corrupt target/verification-probes/smoke-run1.jsonl target/verification-probes/smoke-corrupt.jsonl
fsh tools/verification-probes/run.fab --compare target/verification-probes/smoke-run1.jsonl target/verification-probes/smoke-corrupt.jsonl
```

### Per-module tests

Run the co-located `+++ faber test` suite for every module:

```sh
faber test --library-home native tools/verification-probes/src/receipt.fab
faber test --library-home native tools/verification-probes/src/covering.fab
faber test --library-home native tools/verification-probes/src/compare.fab
faber test --library-home native tools/verification-probes/src/reject_identity.fab
faber test --library-home native tools/verification-probes/src/feature_pairs.fab
faber test --library-home native tools/verification-probes/run.fab
```

## Limits

- **Pairwise (`t=2`) only:** `covering.fab` and `feature_pairs.fab` verify 2-way parameter interactions and make no claim of exhaustiveness beyond pairs.
- **Documented corpus universe only:** The `feature_pairs` smoke and default universes are restricted to documented combinations with on-disk corpus fixtures (`package × roundtrip` is excluded as not-applicable per `corpus/product/corpus.toml`, and `generics × package` has no registered fixture).
- **Report-only comparator:** `--compare` exits `0` for valid receipts and introduces no new acceptance or CI gate (malformed/duplicate-key receipts exit `1`; invalid CLI arguments exit `64`).
- **Toolchain/plugin-dependent providers:** Target availability is queried live from `faber targets`; for example, `wasm` reports `unsupported_provider` on `faber 1.45.0-danger-zone` due to `E1933` (HIR schema `169` vs host `173`).
- **Gitignored receipts:** All generated receipts belong under `target/verification-probes/` and are never committed.

## Observed Smoke Run & Wall Time

| Item | Measured Observation |
| --- | --- |
| Toolchain revision | `faber 1.45.0-danger-zone` |
| Provider | `clif-jit+faber-corpus` |
| Run 1 (`smoke-run1.jsonl`) | `3241 ms` |
| Run 2 (`smoke-run2.jsonl`) | `2832 ms` |
| Default run (`smoke-latest.jsonl`) | `2907 ms` |
| Row counts & coverage | `23` rows (`reject_identity=8`, `feature_pairs=15`; `pass=19`, `refused=1`, `unsupported_provider=3`); `30/30` pairs covered (`missing_combinations=3`) |
| Unchanged compare (`smoke-run1` vs `smoke-run2`) | `0` current failures, `0` metadata/option diffs, `0` pass-to-refusal, `0` status changes, `0` diagnostic identity changes, `0` growing fault counts, `0` missing rows, `0` extra rows |
| Corrupted compare (`smoke-run1` vs `smoke-corrupt`) | `1` current absolute failure (`compile_failure`, `E9998`, `codegen`, `faults=2`), `1` pass-to-refusal (`pass -> refused`), `2` status changes (`pass_to_refusal`, `regression`), `2` diagnostic identity changes (`(-, -) -> (E9999, parse)` and `(-, run) -> (E9998, codegen)`), `1` growing fault count (`0 -> 2 (+2)`), `1` missing row |
| `faber test --library-home native` (`receipt.fab`) | `8 passed; 0 failed; 0 blocked; 0 skipped` |
| `faber test --library-home native` (`covering.fab`) | `6 passed; 0 failed; 0 blocked; 0 skipped` |
| `faber test --library-home native` (`compare.fab`) | `7 passed; 0 failed; 0 blocked; 0 skipped` |
| `faber test --library-home native` (`reject_identity.fab`) | `7 passed; 0 failed; 0 blocked; 0 skipped` |
| `faber test --library-home native` (`feature_pairs.fab`) | `4 passed; 0 failed; 0 blocked; 0 skipped` |
| `faber test --library-home native` (`run.fab`) | `3 passed; 0 failed; 0 blocked; 0 skipped` |
