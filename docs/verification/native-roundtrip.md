# Native Frontend Roundtrip Census (`corpus/reference`, Rust Reference Frontend)

This report publishes the first full, two-replay, content-addressed census of
single-file `corpus/reference` on the **Rust reference frontend**
(`faberlang/faber#5000`, part of epic `#23`, phase `#4988`).

It uses the deterministic harness implemented in A1 (`#5054`), A2 (`#5057`),
A3 (`#5066`), A4 (`#5065`), and A5 (`#5074`), with deterministic subprocess
sharding (`--jobs`), the `compare` CLI subcommand, and absolute-path scrubbing
for `failure.reason` added on this branch (`d6c4a5039571092ba0fb129d2c7daa6fabab0798`).

Companion machine-readable digest:
[`native-roundtrip-summary.json`](native-roundtrip-summary.json) (48 KB; all
bulky `manifest.jsonl`, `results.jsonl`, and `blobs/` stay untracked under
`target/native-roundtrip/`).

---

## Status & Phase B Eligibility Verdict

- **Verdict:** **`diagnostic_only_red`**
- **Byte-for-byte replay stability:** **PASS** (two independent full replays
  produced identical `manifest.jsonl`, `results.jsonl`, `snapshot.json`, and
  all `3,501` content-addressed blobs; zero absolute path leaks).
- **Phase B gate:** **Blocked.** This snapshot must **not** be used as a green
  Phase B migration baseline until the 79 discrepant cases below are resolved
  or explicitly adjudicated:
  - `22 infrastructure_failure case(s)` (13 `E0046`, 9 `E0049`)
  - `38 unexpected_accept case(s)` (21 `post-eval` `E1069`, 5 generic
    monomorphization, 10 target-bound `[build].target`, 2 contradictory
    frontmatter `E1438`)
  - `19 unexpected_reject case(s)` (1 test-section synthetic-self import
    `E0578`, 18 diagnostic phase mismatches)

No files under `corpus/reference/**` were edited, filtered, or suppressed to
produce this census.

---

## Pinned Provenance

| Field | Value |
| --- | --- |
| `git_revision` | `d6c4a5039571092ba0fb129d2c7daa6fabab0798` |
| `git_dirty` | `false` |
| `suite` | `corpus/reference` |
| `suite_revision` | `85379bbc4defac2e3cfc8a645e2ff72bbab98e63` |
| `bootstrap.toml` SHA-256 | `5b9b1e1e257826296681f88dec457e6d83c469a65efa5a467b879be4020088e8` |
| `bootstrap_pin_version` | `1.42.0` |
| `toolchain` | `rustc 1.99.1 (58cf8f9c3 2026-10-13) (Homebrew)` |
| `platform` | `macos` / `aarch64` |
| `cargo_features` | `device`, `device-runtime`, `hir-faber`, `hir-fhir`, `kir`, `mir-clif`, `mir-metal`, `prebuilt-clif-runtime`, `run`, `test-device` |
| `options` | `route = "faber"`, `canonical_style = "canonical"`, `width = null`, `translate = false` |
| `library_home` | `native` |
| `runner_binary_sha256` | `ea537fd54b2edb421516c39ad57193ebadd15fc26c2e2ec188f4bccbe0ef5f55` |
| `formatter_binary_sha256` | `ea537fd54b2edb421516c39ad57193ebadd15fc26c2e2ec188f4bccbe0ef5f55` |
| `locale_content_sha256` | `1f9239d945402f4dff3fa46d0f7b64a2425a1cd684ec28b057302276f03583c1` |
| `library_content_sha256` | `27b46b535bd2f3acc8e99ac05d955315ce77893afc3e7bb66492ac33323941bd` |
| `manifest_sha256` | `5712e8a1d7a0b70a802c5e5b34b2c7debdf22d77622fb818f0bf211035b2fe19` |
| `results_sha256` | `427177ae032eb1e1f1d48414b5a11e300c115eebcdd25f07343f6523a177f41b` |
| `canonical_corpus_sha256` | `bde7b4386fcb42cb55a947c5e9c656648f5fbd79804fc1378b5427baed21094a` |
| Unique blobs (`blobs/sha256/`) | `3501` |

---

## Inventory Reconciliation

| Metric | Count |
| --- | ---: |
| Filesystem `.fab` files | `2,338` |
| Discovered corpus cases | `2,338` |
| Inventoried rows (`manifest.jsonl`) | `2,338` |
| Reconciliation discrepancies | `0` |
| Locale `en` | `2,084` |
| Locale `la` | `254` |
| Cases with `+++ faber test` section | `8` |
| Test-only cases (no program body) | `4` |

---

## Census Counts

### By Outcome

| Outcome | Count | Share |
| --- | ---: | ---: |
| `emitted` | `1,392` | `59.54%` |
| `expected_reject` | `867` | `37.08%` |
| `unexpected_accept` | `38` | `1.63%` |
| `infrastructure_failure` | `22` | `0.94%` |
| `unexpected_reject` | `19` | `0.81%` |
| **Total** | **`2,338`** | **`100.00%`** |

### By Locale × Outcome

| Locale | `emitted` | `expected_reject` | `infrastructure_failure` | `unexpected_accept` | `unexpected_reject` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `1,285` | `731` | `20` | `37` | `11` | `2,084` |
| `la` | `107` | `136` | `2` | `1` | `8` | `254` |
| **Total** | **`1,392`** | **`867`** | **`22`** | **`38`** | **`19`** | **`2,338`** |

### By Reference Stage

| Stage | Count | Notes |
| --- | ---: | --- |
| `complete` | `1,447` | Raw emit passed (`1,388` emitted, `38` unexpected_accept, `21` canonicalize-time `infrastructure_failure`) |
| `source_analysis` | `885` | `866` expected_reject + `19` unexpected_reject |
| `test_only` | `4` | All `4` test-only cases emitted and canonicalized cleanly |
| `prepare` | `1` | `reject/importa/import-unknown-norma-module-reject.fab` (`expected_reject`) |
| `revalidate` | `1` | `method/tensor/axis-int-mean.fab` (`infrastructure_failure`, raw `E0049`) |

*(Exact accounting: `1,447` + `885` + `4` + `1` + `1` = `2,338`. In `complete`,
`1,388` program-bearing emitted + `38` unexpected_accept + `21` canonicalize-time
`infrastructure_failure` = `1,447`; the remaining `4` emitted rows are in
`test_only`.)*

---

## Replay Stability & Timing

Both replays ran sequentially on a clean tree (`git_dirty: false`) using the
same debug binary (`--jobs 16` deterministic stride sharding across isolated
child processes so process-global library-home state cannot race).

| Check | Result |
| --- | --- |
| Run 1 elapsed (`target/native-roundtrip/census-run-1`) | `61,620 ms` (`61.6 s`) |
| Run 2 elapsed (`target/native-roundtrip/census-run-2`) | `65,150 ms` (`65.2 s`) |
| Per-case elapsed (Run 1: min / median / p95 / max / sum) | `4 ms` / `450 ms` / `924 ms` / `2,426 ms` / `883,824 ms` |
| `verify --baseline census-run-1` (online) | OK (`2,338` cases, `3,501` blobs) |
| `verify --baseline census-run-2` (online) | OK (`2,338` cases, `3,501` blobs) |
| `compare --a census-run-1 --b census-run-2` | OK (all metadata + `3,501` blobs byte-identical) |
| `cmp -s manifest.jsonl` | IDENTICAL |
| `cmp -s results.jsonl` | IDENTICAL |
| `cmp -s snapshot.json` | IDENTICAL |
| Absolute path leak scan (home prefix, lane dir name) | `0` hits across `manifest.jsonl`, `results.jsonl`, `snapshot.json` |

---

## Exact Reproduction Instructions

```bash
# 1. Check out the exact immutable commit used for this census.
git checkout d6c4a5039571092ba0fb129d2c7daa6fabab0798
git status --short  # must be empty (git_dirty: false)

# 2. Ensure Stage-0 generated artifacts are present and build the harness.
./scripta/regen-fab-crates
cargo build --locked -p faber-corpus --example native_roundtrip

BIN=target/debug/examples/native_roundtrip

# 3. Capture two fresh full-suite replays into distinct directories.
$BIN baseline --suite corpus/reference --out target/native-roundtrip/census-run-1 --jobs 16
$BIN baseline --suite corpus/reference --out target/native-roundtrip/census-run-2 --jobs 16

# 4. Verify integrity and live environment provenance on both snapshots.
$BIN verify --baseline target/native-roundtrip/census-run-1
$BIN verify --baseline target/native-roundtrip/census-run-2

# 5. Assert byte-for-byte identity across metadata and all content-addressed blobs.
$BIN compare --a target/native-roundtrip/census-run-1 --b target/native-roundtrip/census-run-2
cmp -s target/native-roundtrip/census-run-1/manifest.jsonl target/native-roundtrip/census-run-2/manifest.jsonl
cmp -s target/native-roundtrip/census-run-1/results.jsonl  target/native-roundtrip/census-run-2/results.jsonl
cmp -s target/native-roundtrip/census-run-1/snapshot.json  target/native-roundtrip/census-run-2/snapshot.json
```

To inspect any case's persisted `raw_program`, `raw_test`, `reconstructed`, or
`canonical` bytes, look up its row in
`target/native-roundtrip/census-run-1/results.jsonl` and read the referenced
`blobs/sha256/<ab>/<sha256>.fab` file directly inside the snapshot directory
(each `BlobRef` records `sha256`, `bytes`, and `blob`).

---

## Discrepancy Inventory & Root-Cause Isolation (79 Cases)

### 1. `infrastructure_failure` — `E0046` `HirMeaningDiverged` during Canonical Revalidation (13 cases)

All 13 cases pass raw section emission and reconstruction, then fail when
`canonicalize_document` re-emits and re-validates HIR (`crates/radix-format/src/compile.rs`,
`DiagnosticId::HirMeaningDiverged`).

#### 1a. `Literal(Int)` type drift (`Signed` vs `Int`, `BoundedArray` vs `Array`) — 2 cases

- `[en]` `concept/mutabilitas/alias-copy-containers.fab`
- `[en]` `existing-home/copia/filter-map.fab`

Representative reproducer: `corpus/reference/concept/mutabilitas/alias-copy-containers.fab`.
Canonical re-emission drops/alters integer literal container typing on the
re-parsed array literal (`Literal(Int)` typed as `Int`/`BoundedArray` instead of
`Signed`/`Array`).

#### 1b. `ExpressionAxis` `HirId` numbering shift — 5 cases

- `[en]` `concept/tensor-affine-dimensions/affine-dimensions.fab`
- `[en]` `kernel/stepped-size-generics/stepped-size-generics.fab`
- `[en]` `kernel/wrapping-u32-lane-hash.fab`
- `[la]` `operator-group/conversion/octeti-tensor-size-param-la.fab`
- `[en]` `operator-group/conversion/octeti-tensor-size-param.fab`

Representative reproducer: `corpus/reference/operator-group/conversion/octeti-tensor-size-param.fab`.
The `HirMeaningDiverged` structural comparison reports shifted raw numeric
`ExpressionAxis { expression: N, axis: ... }` IDs (e.g., `25` vs `24`, `29` vs
`28`, `65` vs `64`, `158` vs `156`) between the raw-emitted and canonically
re-emitted HIR.

#### 1c. `Option(Func(...))` unwrapped to `Func(...)` on `question-paren` chains — 2 cases

- `[en]` `operator-group/question-paren/chain-call-order.fab`
- `[en]` `operator-group/question-paren/chain-call.fab`

Representative reproducer: `corpus/reference/operator-group/question-paren/chain-call.fab`.
Re-emitting optional-call chains changes the callee expression type from
`Option(Func(...))` to `Func(...)`.

#### 1d. `Conversion` wrapped in `ConversionAssign` on ranged floats — 4 cases

- `[en]` `operator-group/saturating-w-lo-dot-dot-hi/ranged-float-saturating.fab`
- `[en]` `operator-group/trapping-w-lo-dot-dot-hi/ranged-float-conversion-trap.fab`
- `[en]` `operator-group/trapping-w-lo-dot-dot-hi/ranged-float-text-conversion-trap.fab`
- `[en]` `operator-group/trapping-w-lo-dot-dot-hi/ranged-float-trapping.fab`

Representative reproducer: `corpus/reference/operator-group/trapping-w-lo-dot-dot-hi/ranged-float-conversion-trap.fab`.
Canonical re-emission inserts an extra `ConversionAssign { target: Path(...) }`
inside `Conversion { source: ... }`, altering HIR shape and `DefId` numbering.

---

### 2. `infrastructure_failure` — `E0049` `VariantPathSpellingReanalysisFailed` (9 cases)

Re-analysis of emitted output fails in `crates/radix-format/src/compile.rs`
(`DiagnosticId::VariantPathSpellingReanalysisFailed`, lines 1425–1461).

#### 2a. Canonical-mode revalidation failure — 8 cases

- `[la]` `annotation/cape/receptio-air.fab` (`expected_count = 0`)
- `[en]` `annotation/cli/cli.fab` (`expected_count = 0`)
- `[en]` `concept/host-lane-launch/computed-source.fab` (`expected_count = 0`)
- `[en]` `concept/host-lane-launch/tensor-map.fab` (`expected_count = 0`)
- `[en]` `conversio/ordo-conversio/ordo-conversio.fab` (`expected_count = 8`)
- `[en]` `keyword/itera-filum-control-flow/filum-control-flow.fab` (`expected_count = 0`)
- `[en]` `keyword/itera/apud-filum.fab` (`expected_count = 0`)
- `[en]` `keyword/itera/filum-nested.fab` (`expected_count = 0`)

Representative reproducer: `corpus/reference/annotation/cli/cli.fab`. All 8 pass
initial raw emission and fail only when canonical re-emission is re-analyzed.

#### 2b. Raw reference revalidation failure — 1 case

- `[en]` `method/tensor/axis-int-mean.fab` (`expected_count = 0`, `reference_stage = revalidate`)

Representative reproducer: `corpus/reference/method/tensor/axis-int-mean.fab`.
Fails immediately during raw `reemit_faber_staged` re-analysis before
canonicalization is attempted.

---

### 3. `unexpected_reject` — Test-Section Synthetic-Self Import (`E0578`) (1 case)

- `[en]` `keyword/spatium/space-in-test-section.fab` (`has_test_section = true`,
  `analysis:E0578` for member `ChipSweep` on `./__faber_convert_self`)

Root cause: `corpus/reference/keyword/spatium/space-in-test-section.fab`
declares `@ public space ChipSweep` in the program section and references it
from `+++ faber test`. When re-emitting the test section against the synthetic
`./__faber_convert_self` module, analysis cannot resolve the space member
`ChipSweep` (`E0578`).

---

### 4. `unexpected_reject` — Diagnostic Phase Mismatches (18 cases)

In all 18 cases, the frontend rejects the input with the **exact expected error
code**, but the emitted diagnostic phase differs from the phase expected by
the diagnostic registry/catalog.

#### 4a. `E0350` (`KernelFragmentModeRetired`) — actual `parse`, expected `semantic` (7 cases)

- `[en]` `reject/nucleum/fragment-braced-reject-en.fab`
- `[la]` `reject/nucleum/fragment-braced-reject.fab`
- `[en]` `reject/nucleum/fragment-head-reject-en.fab`
- `[la]` `reject/nucleum/fragment-head-reject.fab`
- `[en]` `reject/nucleum/fragment-sugar-reject-en.fab`
- `[la]` `reject/nucleum/fragment-sugar-reject.fab`
- `[en]` `reject/nucleum/tier-fragment-reject.fab`

#### 4b. `E0194` (`LockstepAndRetired`) — actual `parse`, expected `semantic` (6 cases)

- `[en]` `reject/lockstep-and-retired/loop-en.fab`
- `[la]` `reject/lockstep-and-retired/loop-la.fab`
- `[en]` `reject/lockstep-and-retired/reduce-bodyless-en.fab`
- `[la]` `reject/lockstep-and-retired/reduce-bodyless-la.fab`
- `[en]` `reject/lockstep-and-retired/reduce-en.fab`
- `[la]` `reject/lockstep-and-retired/reduce-la.fab`

#### 4c. `E0392` (`ConversionViaMissingHint`) — actual `parse`, expected `semantic` (4 cases)

- `[en]` `reject/conversion-via-glyph-assign-en/main.fab`
- `[la]` `reject/conversion-via-glyph-assign-la/main.fab`
- `[en]` `reject/conversion-via-glyph-value-en/main.fab`
- `[la]` `reject/conversion-via-glyph-value-la/main.fab`

#### 4d. `E1439` (`NondumFunctionForTarget`) — actual `analysis`, expected `codegen` (1 case)

- `[en]` `reject/nondum/nondum-call-reject.fab`

Root cause: Either the emitting pass (`radix-parser` / `radix-semantic*`) or
the diagnostic catalog/phase expectation needs alignment so the phase contract
matches reality across all 4 codes.

---

### 5. `unexpected_accept` — Post-HIR `comptime` Store-Policy Checks (`E1069`) (21 cases)

Expected `E1069` (`StoreConstantOutOfRange`), `bound_target = None`:

- `[en]` `reject/const-store-policy/post-eval-assignment.fab`
- `[en]` `reject/const-store-policy/post-eval-binary.fab`
- `[en]` `reject/const-store-policy/post-eval-element.fab`
- `[en]` `reject/const-store-policy/post-eval-field-saturating-fact.fab`
- `[en]` `reject/const-store-policy/post-eval-field-store.fab`
- `[en]` `reject/const-store-policy/post-eval-field.fab`
- `[en]` `reject/const-store-policy/post-eval-import-dependent.fab`
- `[en]` `reject/const-store-policy/post-eval-import-nan.fab`
- `[en]` `reject/const-store-policy/post-eval-import.fab`
- `[en]` `reject/const-store-policy/post-eval-infinity-fact.fab`
- `[en]` `reject/const-store-policy/post-eval-infinity-trapping.fab`
- `[en]` `reject/const-store-policy/post-eval-local.fab`
- `[en]` `reject/const-store-policy/post-eval-nan-saturating.fab`
- `[en]` `reject/const-store-policy/post-eval-nan-trapping.fab`
- `[en]` `reject/const-store-policy/post-eval-ranged-arrow.fab`
- `[en]` `reject/const-store-policy/post-eval-remainder-finite.fab`
- `[en]` `reject/const-store-policy/post-eval-remainder-saturating.fab`
- `[en]` `reject/const-store-policy/post-eval-remainder-trapping.fab`
- `[en]` `reject/const-store-policy/post-eval-saturating-fact.fab`
- `[en]` `reject/const-store-policy/post-eval-trapping-overflow.fab`
- `[en]` `reject/const-store-policy/post-eval-unary.fab`

Root cause: `semantic::passes::statics::post_eval_float_store::check(...)` is
invoked in `crates/radix-module/src/driver/praefixum.rs:258` (the post-HIR
compile-time evaluation driver), **not** inside `reemit_faber_staged`'s
HIR-only `source_analysis`.

---

### 6. `unexpected_accept` — Generic-Instance Monomorphization Checks (5 cases)

`bound_target = None`:

- `[en]` `reject/bits-param/instance-conversion-width.fab` (expected `E1347` `BitsConversionWidthMismatch`)
- `[en]` `reject/bits-param/instance-literal-out-of-range.fab` (expected `E0843` `BitsLiteralOutOfRange`)
- `[en]` `reject/signed-param/instance-constant-out-of-range.fab` (expected `E1069` `StoreConstantOutOfRange`)
- `[en]` `reject/conversion-policy-param/en/main.fab` (expected `E1360` `ConversionViaPolicyParamMismatch`)
- `[la]` `reject/conversion-policy-param/la/main.fab` (expected `E1360` `ConversionViaPolicyParamMismatch`)

Root cause: Each generic body is polymorphic and valid in HIR; the error fires
only when concrete call-site instances are monomorphized (`radix-mir-monomorphize`
/ `radix-mir-lower`), which `source_analysis` does not execute.

---

### 7. `unexpected_accept` — Target-Bound `[build].target` Refusals (10 cases)

These files pin a non-`faber` build target in `[build] target = "..."`:

| `bound_target` | Expected code | `case_id` |
| --- | --- | --- |
| `rust` | `E1765` | `[en]` `reject/typed-handled-conversion-refusal/main.fab` |
| `rust` | `E1765` | `[en]` `reject/typed-handled-decimal-conversion-refusal/main.fab` |
| `rust` | `E1761` | `[en]` `reject/typed-handled-decimal-parse-refusal/main.fab` |
| `rust` | `E1761` | `[en]` `reject/typed-handled-parse-refusal/main.fab` |
| `go` | `E1438` | `[en]` `concept/go-import-target-bound/go-import-target-bound.fab` |
| `go` | `E1759` | `[en]` `reject/go-bare-conversio-failable/go-bare-conversio-failable.fab` |
| `go` | `E1760` | `[en]` `reject/go-size-value-unbound/go-size-value-unbound.fab` |
| `clif` | `E0734` | `[en]` `reject/reducta/reducta-lockstep-range-source.fab` |
| `clif` | `E0734` | `[en]` `reject/reducta/reducta-lockstep-unsupported.fab` |
| `ts` | `E1438` | `[en]` `concept/ts-import-target-bound/ts-import-target-bound.fab` |

Root cause: `crates/faber-corpus/src/native_roundtrip/outcome.rs`
(`resolve_source_expectations`) intentionally clears `bound_target` when
calling `resolve_case` on the `"faber"` frontend route, so backend/target-bound
refusal tokens remain active as source-frontend expectations even though the
frontend correctly admits the source.

---

### 8. `unexpected_accept` — Contradictory Corpus Frontmatter (`E1438`) (2 cases)

- `[en]` `concept/python-import-impossible-coercion/python-import-impossible-coercion.fab` (expected `E1438`)
- `[en]` `concept/ts-import-impossible-coercion/ts-import-impossible-coercion.fab` (expected `E1438`)

Root cause: Both files' own summary and inline comments state that the checker
intentionally admits the store and the impossible coercion fails at the target
runtime ("No checker refusal can or should catch this"), yet their `+++ toml`
headers declare `no_expected = "rejects"` and `diagnostic = "E1438"`.

---

## Scope Boundary

This census covers **single-file `corpus/reference` on the Rust reference
frontend only** (same-locale HIR re-emission, section reconstruction, and
frozen `canonical` re-emission). It makes **no claims** about:

- Other corpus suites (`corpus/behavior`, `corpus/product`, `corpus/device`,
  `corpus/norma`).
- Cross-locale translation (`translate = true`).
- Target codegen/execution backends (`clif`, `llvm`, `isa`, `rust`, `go`, `ts`,
  `python`, `metal`, `cuda`, `amd`, `wasm`).
- Any migrated native Faber frontend code.
