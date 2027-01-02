# Native Frontend Roundtrip Census (`corpus/reference`, Rust Reference Frontend)

This report publishes the remediated, two-replay, content-addressed census of
single-file `corpus/reference` on the **Rust reference frontend**
(`faberlang/faber#4988`, part of epic `#23`), superseding the initial A6 census
(`#5078`, `d6c4a5039571092ba0fb129d2c7daa6fabab0798`).

It runs on the remediated verification harness and reference frontend at
`61f88b797ad366e7e15a5f428f0693c190bbde99`, incorporating:

- **Harness & verification remediation (Part 1):**
  - `#5090` — Authoritative diagnostic phase mapping (`catalog_syntax` /
    `catalog_semantic` + verified emit sites), fail-closed unmapped phase
    handling (`TokenMatchStatus::UnmappedPhase`), and volatile diagnostic
    argument stripping (`binding_start`/`binding_end`, `E1792` `reason`).
  - `#5092` — Suite-root containment for `cases_dir`, truthful
    `generator_invoked` / `generator_substituted` instrumentation under
    sentinel probes, fail-closed `BatchReconstructError::MissingEmittedBody`,
    documented full-section canonical formatter contract, and same-input CLI
    parity tests.
  - `#5096` — Full snapshot completeness and reconciliation enforcement,
    per-row `judge_case_outcome` re-derivation during `verify`, exact-buffer
    input SHA-256 enforcement across sequential and sharded workers, and
    pinned `formatter_mode = "in_process"` provenance.
- **Reference compiler, formatter, and phase-table remediation (Part 2):**
  - `#5114` — Skip redundant `RangedFloat` store wrapping on `ConversionAssign`
    in `radix-semantic-typecheck` (`4` cases) and recognize fresh
    list-to-tensor `ConversionAssign` local initializers in
    `radix-semantic-kernel` (`5` cases).
  - `#5117` — Merge checked sibling `FileExportKind::Space` exports in
    `radix-format/src/test_section.rs` (`1` case), renumber
    `RuntimeExtentId` expression `HirId`s in `radix-format/src/meaning.rs`
    (`5` cases), and align `Closure` `Option(Func)` vs `Func` types in
    `meaning.rs` (`2` cases).
  - `#5118` — Peel `ShapedConversion` and `Widen` wrappers for axis `mean`
    sugar (`1` case), preserve empty `{}` on canonical `@ cli` entries
    (`1` case), and guard non-preserve `↤` collapse against inferred
    constructors (`2` cases), `HirConversionRoute::Enum` (`1` case), and
    AIR-lane bodies (`1` case).
  - `#5129` — Correct three swapped lex/parse phase table entries surfaced by
    the fail-closed phase judge (`E0085` → `lex`; `E0396`, `E0404` → `parse`).

Companion machine-readable digest:
[`native-roundtrip-summary.json`](native-roundtrip-summary.json) (all bulky
`manifest.jsonl`, `results.jsonl`, and `blobs/` stay untracked under
`target/native-roundtrip/`).

---

## Status & Phase B Eligibility Verdict

- **Verdict:** **`diagnostic_only_red`**
- **Byte-for-byte replay stability:** **PASS** (two independent full replays
  produced identical `manifest.jsonl`, `results.jsonl`, `snapshot.json`, and
  all `3,539` content-addressed blobs; zero absolute path leaks; both passed
  online `verify`).
- **Compiler/formatter failures:** **`0` `infrastructure_failure`**,
  **`0` `unexpected_reject`** (all `23` reference implementation failures and
  all `18` A6 phase mismatches are resolved).
- **Phase B gate:** **Blocked (`38 unexpected_accept case(s)`).** Every
  remaining discrepancy is a route-boundary / target-qualification difference
  between concrete compiling targets and `Target::HirFaber` authored-form
  frontend analysis:
  - `21` post-HIR `comptime` float store-policy checks (`E1069` in
    `crates/radix-module/src/driver/praefixum.rs`)
  - `5` semantic numeric specialization checks (`E1347`, `E0843`, `E1069`,
    `E1360` in `crates/radix-semantic-passes/src/passes/numeric_specialize.rs`,
    skipped when `keeps_authored_form(target)`)
  - `10` target-bound `[build].target` refusals (`rust`, `go`, `clif`, `ts`)
  - `2` target-bound import qualification checks (`E1438` `ImportTargetBound`
    on `import python` / `import ts`, deferred under
    `keeps_authored_form(target)`)

No files under `corpus/reference/**` were edited, filtered, or suppressed to
produce this census.

---

## Pinned Provenance

| Field | Value |
| --- | --- |
| `git_revision` | `61f88b797ad366e7e15a5f428f0693c190bbde99` |
| `git_dirty` | `false` |
| `suite` | `corpus/reference` |
| `suite_revision` | `fe3beaddaa340dd62d62efb7edf674928fc3b716` |
| `bootstrap.toml` SHA-256 | `5b9b1e1e257826296681f88dec457e6d83c469a65efa5a467b879be4020088e8` |
| `bootstrap_pin_version` | `1.42.0` |
| `toolchain` | `rustc 1.99.1 (58cf8f9c3 2026-10-13) (Homebrew)` |
| `platform` | `macos` / `aarch64` |
| `cargo_features` | `device`, `device-runtime`, `hir-faber`, `hir-fhir`, `kir`, `mir-clif`, `mir-metal`, `prebuilt-clif-runtime`, `run`, `test-device` |
| `options` | `route = "faber"`, `canonical_style = "canonical"`, `width = null`, `translate = false`, `formatter_mode = "in_process"` |
| `library_home` | `native` |
| `runner_binary_sha256` | `e4b03bccd0d0477cc28450be68d411b31ff43131628bc70510cab9916d429184` |
| `formatter_binary_sha256` | `e4b03bccd0d0477cc28450be68d411b31ff43131628bc70510cab9916d429184` |
| `locale_content_sha256` | `abed1bc0cc6c1cd0d93f27b4a76eb6ed803e6a0f73ca48c3d17ad1a61bb98e14` |
| `library_content_sha256` | `f76ba0455dfa91ad629a2d08682b4bbc81a6008935e5348843b868ab43b63c32` |
| `manifest_sha256` | `14df68cfaa0ba12497db424da5ba8a4b2333e24784917da56378b1521bb7bea2` |
| `results_sha256` | `53246d2a9b89b7dcc26b1231f841e60940fcdfb2523d41407f97adba6c36cf06` |
| `canonical_corpus_sha256` | `ab7e677a350891be1b0b949ef0c20909daa286697511514a58687c50dbc695ef` |
| Unique blobs (`blobs/sha256/`) | `3,539` |

---

## Inventory Reconciliation

| Metric | Count |
| --- | ---: |
| Filesystem `.fab` files | `2,342` |
| Discovered corpus cases | `2,342` |
| Inventoried rows (`manifest.jsonl`) | `2,342` |
| Reconciliation discrepancies | `0` |
| Locale `en` | `2,087` |
| Locale `la` | `255` |
| Cases with `+++ faber test` section | `8` |
| Test-only cases (no program body) | `4` |

---

## Census Counts

### By Outcome

| Outcome | Count | Share |
| --- | ---: | ---: |
| `emitted` | `1,420` | `60.63%` |
| `expected_reject` | `884` | `37.75%` |
| `unexpected_accept` | `38` | `1.62%` |
| `infrastructure_failure` | `0` | `0.00%` |
| `unexpected_reject` | `0` | `0.00%` |
| **Total** | **`2,342`** | **`100.00%`** |

### By Locale × Outcome

| Locale | `emitted` | `expected_reject` | `infrastructure_failure` | `unexpected_accept` | `unexpected_reject` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `1,310` | `740` | `0` | `37` | `0` | `2,087` |
| `la` | `110` | `144` | `0` | `1` | `0` | `255` |
| **Total** | **`1,420`** | **`884`** | **`0`** | **`38`** | **`0`** | **`2,342`** |

### By Reference Stage

| Stage | Count | Notes |
| --- | ---: | --- |
| `complete` | `1,454` | Raw emit passed (`1,416` program-bearing emitted + `38` unexpected_accept; `0` canonicalize-time failures) |
| `source_analysis` | `883` | All `883` judged `expected_reject` (`0` unexpected_reject) |
| `test_only` | `4` | All `4` test-only cases emitted and canonicalized cleanly |
| `prepare` | `1` | `reject/importa/import-unknown-norma-module-reject.fab` (`expected_reject`) |

*(Exact accounting: `1,454` + `883` + `4` + `1` = `2,342`. In `complete`,
`1,416` program-bearing emitted + `4` `test_only` emitted = `1,420` total
`emitted`; `883` `source_analysis` + `1` `prepare` = `884` total
`expected_reject`.)*

### Negative-Corpus Judge Audit (`884` `expected_reject` Cases)

| Metric | A6 (`#5078`, `N = 867`) | Remediated (`N = 884`) |
| --- | ---: | ---: |
| Required tokens with no inferred phase | `572` | `0` |
| Required tokens with `unmapped_phase` | — | `0` |
| Equality keys carrying volatile `binding_start`/`binding_end` offsets | `16` | `0` |
| Equality keys carrying volatile `E1792` prose `reason` | `3` | `0` |
| Cases emitting additional source error codes beyond declared tokens | `181` | `192` |

*(Additional error codes beyond declared tokens are recorded explicitly in
`source_errors` and preserved for Phase B native parity comparison.)*

---

## Replay Stability & Timing

Both replays ran sequentially on a clean tree (`git_dirty: false`) using the
same debug binary (`--jobs 16` deterministic stride sharding across isolated
child processes so process-global library-home state cannot race).

| Check | Result |
| --- | --- |
| Run 1 elapsed (`target/native-roundtrip/census-v2-run-1`) | `57,651 ms` (`57.7 s`) |
| Run 2 elapsed (`target/native-roundtrip/census-v2-run-2`) | `64,054 ms` (`64.1 s`) |
| `verify --baseline census-v2-run-1` (online) | OK (`2,342` cases, `3,539` blobs) |
| `verify --baseline census-v2-run-2` (online) | OK (`2,342` cases, `3,539` blobs) |
| `compare --a census-v2-run-1 --b census-v2-run-2` | OK (all metadata + `3,539` blobs byte-identical) |
| `cmp -s manifest.jsonl` | IDENTICAL |
| `cmp -s results.jsonl` | IDENTICAL |
| `cmp -s snapshot.json` | IDENTICAL |
| Absolute path leak scan | `0` hits across `manifest.jsonl`, `results.jsonl`, `snapshot.json` |

---

## Exact Reproduction Instructions

```bash
# 1. Check out the exact immutable commit used for this census.
git checkout 61f88b797ad366e7e15a5f428f0693c190bbde99
git status --short  # must be empty (git_dirty: false)

# 2. Ensure Stage-0 generated artifacts are present and build the harness.
./scripta/regen-fab-crates
cargo build --locked -p faber-corpus --example native_roundtrip

BIN=target/debug/examples/native_roundtrip

# 3. Capture two fresh full-suite replays into distinct directories.
$BIN baseline --suite corpus/reference --out target/native-roundtrip/census-v2-run-1 --jobs 16
$BIN baseline --suite corpus/reference --out target/native-roundtrip/census-v2-run-2 --jobs 16

# 4. Verify integrity and live environment provenance on both snapshots.
$BIN verify --baseline target/native-roundtrip/census-v2-run-1
$BIN verify --baseline target/native-roundtrip/census-v2-run-2

# 5. Assert byte-for-byte identity across metadata and all content-addressed blobs.
$BIN compare --a target/native-roundtrip/census-v2-run-1 --b target/native-roundtrip/census-v2-run-2
cmp -s target/native-roundtrip/census-v2-run-1/manifest.jsonl target/native-roundtrip/census-v2-run-2/manifest.jsonl
cmp -s target/native-roundtrip/census-v2-run-1/results.jsonl  target/native-roundtrip/census-v2-run-2/results.jsonl
cmp -s target/native-roundtrip/census-v2-run-1/snapshot.json  target/native-roundtrip/census-v2-run-2/snapshot.json
```

---

## Case-Level Reconciliation vs Original A6 Census (`#5078`)

### Aggregate Accounting (`2,338` → `2,342`, zero residual)

| Outcome | A6 (`d6c4a5039`) | Remediated (`61f88b797`) | Delta | Exact Accounting |
| --- | ---: | ---: | ---: | --- |
| `emitted` | `1,392` | `1,420` | `+28` | `+22` fixed `infrastructure_failure` + `+1` fixed `E0578` (`space-in-test-section.fab`) + `+4` new `main` corpus cases + `+1` graduated fixture (`reverse-membership-pending.fab`) |
| `expected_reject` | `867` | `884` | `+17` | `+18` fixed A6 diagnostic phase mismatches (`#5090`) − `1` graduated fixture (`reverse-membership-pending.fab`) |
| `infrastructure_failure` | `22` | `0` | `-22` | All `22` (`13` `E0046` + `9` `E0049`) resolved (`#5114`, `#5117`, `#5118`) |
| `unexpected_reject` | `19` | `0` | `-19` | `1` `E0578` (`#5117`) + `18` phase mismatches (`#5090`); plus `4` lex/parse cases caught by strict R2 judge and resolved in `#5129` |
| `unexpected_accept` | `38` | `38` | `0` | Identical `38` route-boundary / target-qualification cases |
| **Total** | **`2,338`** | **`2,342`** | **`+4`** | `4` new corpus cases added on `main` between `85379bbc4d` and `fe3beaddaa` |

### Resolved A6 Reference Implementation Failures (`23` Cases → `emitted`)

| `case_id` | Locale | A6 Outcome | Remediated | Fix PR | Root Cause Fixed |
| --- | --- | --- | --- | --- | --- |
| `keyword/spatium/space-in-test-section.fab` | `en` | `unexpected_reject` (`E0578`) | `emitted` | `#5117` | Merge checked sibling `FileExportKind::Space` exports in `radix-format/src/test_section.rs` |
| `concept/tensor-affine-dimensions/affine-dimensions.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5117` | Wrap raw `u32` `RuntimeExtentId` expression IDs as `HirId(n)` in `meaning.rs` |
| `kernel/stepped-size-generics/stepped-size-generics.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5117` | Wrap raw `u32` `RuntimeExtentId` expression IDs as `HirId(n)` in `meaning.rs` |
| `kernel/wrapping-u32-lane-hash.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5117` | Wrap raw `u32` `RuntimeExtentId` expression IDs as `HirId(n)` in `meaning.rs` |
| `operator-group/conversion/octeti-tensor-size-param-la.fab` | `la` | `infrastructure_failure` (`E0046`) | `emitted` | `#5117` | Wrap raw `u32` `RuntimeExtentId` expression IDs as `HirId(n)` in `meaning.rs` |
| `operator-group/conversion/octeti-tensor-size-param.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5117` | Wrap raw `u32` `RuntimeExtentId` expression IDs as `HirId(n)` in `meaning.rs` |
| `operator-group/question-paren/chain-call-order.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5117` | Align `Closure` `Option(Func)` vs `Func` type in `ClosureBodyCanonicalizer` |
| `operator-group/question-paren/chain-call.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5117` | Align `Closure` `Option(Func)` vs `Func` type in `ClosureBodyCanonicalizer` |
| `method/tensor/axis-int-mean.fab` | `en` | `infrastructure_failure` (`E0049` raw) | `emitted` | `#5118` | Peel `ShapedConversion` and `Widen` wrappers in `strip_conversion_wrappers` |
| `annotation/cli/cli.fab` | `en` | `infrastructure_failure` (`E0049`) | `emitted` | `#5118` | Preserve empty `{}` on canonical `@ cli` entry (avoid `E0816`) |
| `concept/mutabilitas/alias-copy-containers.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5118` | Guard `↤` collapse against `ExprWitnessFlags::INFERRED_CONSTRUCTOR` set literals |
| `existing-home/copia/filter-map.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5118` | Guard `↤` collapse against `ExprWitnessFlags::INFERRED_CONSTRUCTOR` set literals |
| `conversio/ordo-conversio/ordo-conversio.fab` | `en` | `infrastructure_failure` (`E0049`) | `emitted` | `#5118` | Guard `↤` collapse against `HirConversionRoute::Enum` (`E1355`) |
| `annotation/cape/receptio-air.fab` | `la` | `infrastructure_failure` (`E0049`) | `emitted` | `#5118` | Protect `@ radix` / `@ faber` `lane = "air"` bodies from `↤` collapse (`E1583`) |
| `operator-group/saturating-w-lo-dot-dot-hi/ranged-float-saturating.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5114` | Skip redundant `RangedFloat` store wrap on `ConversionAssign` in `store.rs` |
| `operator-group/trapping-w-lo-dot-dot-hi/ranged-float-conversion-trap.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5114` | Skip redundant `RangedFloat` store wrap on `ConversionAssign` in `store.rs` |
| `operator-group/trapping-w-lo-dot-dot-hi/ranged-float-text-conversion-trap.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5114` | Skip redundant `RangedFloat` store wrap on `ConversionAssign` in `store.rs` |
| `operator-group/trapping-w-lo-dot-dot-hi/ranged-float-trapping.fab` | `en` | `infrastructure_failure` (`E0046`) | `emitted` | `#5114` | Skip redundant `RangedFloat` store wrap on `ConversionAssign` in `store.rs` |
| `concept/host-lane-launch/computed-source.fab` | `en` | `infrastructure_failure` (`E0049`) | `emitted` | `#5114` | Recognize fresh list-to-tensor `ConversionAssign` local init in `thread_independence.rs` |
| `concept/host-lane-launch/tensor-map.fab` | `en` | `infrastructure_failure` (`E0049`) | `emitted` | `#5114` | Recognize fresh list-to-tensor `ConversionAssign` local init in `thread_independence.rs` |
| `keyword/itera-filum-control-flow/filum-control-flow.fab` | `en` | `infrastructure_failure` (`E0049`) | `emitted` | `#5114` | Recognize fresh list-to-tensor `ConversionAssign` local init in `thread_independence.rs` |
| `keyword/itera/apud-filum.fab` | `en` | `infrastructure_failure` (`E0049`) | `emitted` | `#5114` | Recognize fresh list-to-tensor `ConversionAssign` local init in `thread_independence.rs` |
| `keyword/itera/filum-nested.fab` | `en` | `infrastructure_failure` (`E0049`) | `emitted` | `#5114` | Recognize fresh list-to-tensor `ConversionAssign` local init in `thread_independence.rs` |

### Resolved A6 Diagnostic Phase Mismatches (`18` Cases → `expected_reject`, PR `#5090`)

- `E0350` (`KernelFragmentModeRetired`, `parse` phase — `7` cases):
  - `[en]` `reject/nucleum/fragment-braced-reject-en.fab`
  - `[la]` `reject/nucleum/fragment-braced-reject.fab`
  - `[en]` `reject/nucleum/fragment-head-reject-en.fab`
  - `[la]` `reject/nucleum/fragment-head-reject.fab`
  - `[en]` `reject/nucleum/fragment-sugar-reject-en.fab`
  - `[la]` `reject/nucleum/fragment-sugar-reject.fab`
  - `[en]` `reject/nucleum/tier-fragment-reject.fab`
- `E0194` (`LockstepAndRetired`, `parse` phase — `6` cases):
  - `[en]` `reject/lockstep-and-retired/loop-en.fab`
  - `[la]` `reject/lockstep-and-retired/loop-la.fab`
  - `[en]` `reject/lockstep-and-retired/reduce-bodyless-en.fab`
  - `[la]` `reject/lockstep-and-retired/reduce-bodyless-la.fab`
  - `[en]` `reject/lockstep-and-retired/reduce-en.fab`
  - `[la]` `reject/lockstep-and-retired/reduce-la.fab`
- `E0392` (`ConversionViaMissingHint`, `parse` phase — `4` cases):
  - `[en]` `reject/conversion-via-glyph-assign-en/main.fab`
  - `[la]` `reject/conversion-via-glyph-assign-la/main.fab`
  - `[en]` `reject/conversion-via-glyph-value-en/main.fab`
  - `[la]` `reject/conversion-via-glyph-value-la/main.fab`
- `E1439` (`NondumFunctionForTarget`, `semantic` phase — `1` case):
  - `[en]` `reject/nondum/nondum-call-reject.fab`

*(In addition, after `#5090` replaced A4's permissive unknown-phase fallback
with fail-closed phase verification across all negative fixtures, four cases
using `E0085`, `E0396`, and `E0404` surfaced three swapped `LEX_DIAGNOSTIC_IDS`
/ `PARSE_DIAGNOSTIC_IDS` entries in `outcome.rs`; `#5129` aligned all three to
their actual emit sites so all four judge cleanly as `expected_reject`.)*

### Corpus Changes on `main` Between `85379bbc4d` (A6) and `fe3beaddaa` (`5` Cases)

| `case_id` | Locale | A6 Outcome | Remediated | Reason |
| --- | --- | --- | --- | --- |
| `concept/labeled-at-clause/labeled-at-clause.fab` | `en` | *(added)* | `emitted` | New corpus fixture added on `main` after A6 |
| `concept/reducta-pro-named-en/reducta-pro-named-en.fab` | `en` | *(added)* | `emitted` | New corpus fixture added on `main` after A6 |
| `concept/reducta-pro-named-la/reducta-pro-named-la.fab` | `la` | *(added)* | `emitted` | New corpus fixture added on `main` after A6 |
| `concept/space-opt-1-2/space-opt-1-2.fab` | `en` | *(added)* | `emitted` | New corpus fixture added on `main` after A6 |
| `operator-group/element-of/reverse-membership-pending.fab` | `en` | `expected_reject` (`E2064`) | `emitted` | Text reverse-membership landed on `main`; fixture graduated from `E2064` reject to `exit = 0` |

---

## Remaining Discrepancy Inventory (`38` `unexpected_accept` Cases)

All `38` remaining discrepancies are `unexpected_accept` rows caused by
deliberate scope boundaries between `Target::HirFaber` authored-form frontend
re-emission (`keeps_authored_form(target) == true`,
`keep_authored_constants == true`) and concrete compiling target qualification
/ post-HIR evaluation.

### 1. Post-HIR `comptime` Store-Policy Checks (`E1069`) — `21` cases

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

Root cause: `semantic::passes::statics::post_eval_float_store::check(...)` runs
in `crates/radix-module/src/driver/praefixum.rs` (post-HIR compile-time
evaluation), which `reemit_faber_staged` intentionally skips because
`session.config.target = Target::HirFaber` and
`session.config.keep_authored_constants = true` preserve authored `comptime`
bodies for Faber-to-Faber re-emission.

---

### 2. Semantic Numeric Specialization Checks — `5` cases

`bound_target = None`:

- `[en]` `reject/bits-param/instance-conversion-width.fab` (expected `E1347` `BitsConversionWidthMismatch`)
- `[en]` `reject/bits-param/instance-literal-out-of-range.fab` (expected `E0843` `BitsLiteralOutOfRange`)
- `[en]` `reject/signed-param/instance-constant-out-of-range.fab` (expected `E1069` `StoreConstantOutOfRange`)
- `[en]` `reject/conversion-policy-param/en/main.fab` (expected `E1360` `ConversionViaPolicyParamMismatch`)
- `[la]` `reject/conversion-policy-param/la/main.fab` (expected `E1360` `ConversionViaPolicyParamMismatch`)

Root cause *(corrected from A6)*: These diagnostics are emitted by **semantic
numeric specialization**
(`crates/radix-semantic-passes/src/passes/numeric_specialize.rs`), NOT MIR
monomorphization. In `crates/radix-module/src/driver/qualify.rs:250`,
`numeric_specialize::specialize_with_options_and_locale` is gated on
`if !keeps_authored_form(target)`, so authored-form `Target::HirFaber`
re-emission preserves the polymorphic templates without specializing call-site
instances.

---

### 3. Target-Bound `[build].target` Refusals — `10` cases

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
(`resolve_source_expectations`) clears `bound_target` when resolving the
`"faber"` frontend route, so concrete-backend refusal tokens stay active as
source expectations even though `Target::HirFaber` admits the source.

---

### 4. Target-Bound Import Qualification (`E1438`) — `2` cases

- `[en]` `concept/python-import-impossible-coercion/python-import-impossible-coercion.fab` (expected `E1438`)
- `[en]` `concept/ts-import-impossible-coercion/ts-import-impossible-coercion.fab` (expected `E1438`)

Root cause *(corrected from A6)*: These headers are not contradictory. Both
fixtures demonstrate that an `import python` / `import ts` store is admitted by
the typechecker (failing only at the target runtime) while declaring
`check_only = true` and `diagnostic = "E1438"` (`ImportTargetBound`) because
non-matching concrete targets refuse foreign target-native imports via
`crates/radix-semantic-core/src/passes/import_target.rs`. On the authored-form
`Target::HirFaber` route, `crates/radix-module/src/driver/qualify.rs:376`
(`if keeps_authored_form(target)`) intentionally defers `import_target::check`
so target-native imports re-emit verbatim, creating a route-specific
expectation applicability mismatch with the suite-wide `E1438` token.

---

## Scope Boundary

- This report documents the remediated Rust reference baseline under `#4988`
  without weakening verification or editing any file under `corpus/reference/**`.
- Phase A (`#4988`) remains open until the operator decides whether to
  adjudicate the `38` route-boundary / target-qualification `unexpected_accept`
  cases or adopt this verified snapshot directly as the Phase B comparison
  reference.
