# C and Go Execution Disagreements Ledger After Static Acceptance

Fixture-level verification ledger for `#3008` under Epic `#2980` (*Resolve cross-target corpus execution and lowering discrepancies*), reproducing both the original `#2975` baseline (`98a27e25c`) and the current tree (`cb077e50d`) via `tools/resident-spike/targets/` after landing the `#2980` C, Go, ISA, KIR, and MIR fixes (`#2981`–`#2986`, `#3009`–`#3013`, `#3015`–`#3017`, `#3408`).

## Environment, Revisions & Toolchains

- **Original baseline:** `98a27e25c` (`#2975`, `1,622`-fixture cohort, measured with prebuilt `faber 1.43.0`; historical runaway OOM cases `#2981` and `#2982` guarded during baseline replay)
- **Current revision:** `cb077e50d` (`main`, `faber 1.45.0` built as `target/release/faber-full` with `all-emitters,prebuilt-clif-runtime`, in-process `faber-emit-c`, `faber-emit-go`, `faber-gen-isa`, and `clif-jit`)
- **Toolchains:**
  - `clang`: `Homebrew clang version 23.1.5`
  - `libclang` / `llvm-config`: `23.1.5`
  - `go`: `go version go1.27.3 darwin/arm64`
- **Platform:** macOS arm64 (`aarch64-apple-darwin`)
- **Guards:** per-target native execution deadline `3 s`, C/Go compile/link deadline `12 s`, CLIF-JIT deadline `12 s`, per-worker private output slots under `target/services/obj/`.
- **Commands:**
  ```sh
  export FABER_BIN="$PWD/target/release/faber-full"
  bash tools/resident-spike/targets/setup
  bash tools/resident-spike/targets/build
  n=$(wc -l < target/services/list)
  target/services/bin/probe c stage "$n" all >target/services/staged.tsv 2>target/services/staged.log
  target/services/bin/probe c api 800 pair >target/services/c-api-800.tsv 2>target/services/c-api-800.log
  target/services/bin/probe go api 800 pair >target/services/go-api-800.tsv 2>target/services/go-api-800.log
  target/services/bin/probe c run "$n" staged >target/services/joint.tsv 2>target/services/joint.log
  ```

## Baseline (`98a27e25c`) vs. Current (`cb077e50d`) Cohort Comparison

| Metric | Baseline (`98a27e25c`) | Current (`cb077e50d`) | Exact Reconciliation |
| --- | ---: | ---: | --- |
| Full selected cohort | 1,622 | **1,606** | `1,622 - 32 excluded + 16 newly eligible = 1,606` |
| Paired static-checked cohort | 800 | **800** | First 800 checksum-ordered fixtures where both C & Go emitted |
| C static API rejections (`800` pair) | 8 | **8** | `790.2 ms` wall (`controls passed`) |
| Go static API rejections (`800` pair) | 129 | **121** | `65.7 ms` wall (`controls passed`); `105/217` Go compile errors across full `1,606` cohort match `#2834` (`int` vs `int64`) |
| Passed both C & Go static checks (`800` pair) | 664 | **672** | `+8` statically accepted |
| Both static + CLIF passed (`800` pair) | 661 | **669** | `+8` eligible for execution parity |
| **Execution disagreements (both static + CLIF pass)** | **78** | **54** | **`23` fixed + `1` now explicitly Go-refused + `54` still failing = `78`; `0` newly entered** |
| — C only failed | 36 | **26** | `36 - 10 fixed = 26` |
| — Go only failed | 31 | **22** | `31 - 9 fixed - 1 now Go-refused + 1 moved from Both (#2985) = 22` |
| — Both C & Go failed | 11 | **6** | `11 - 4 fixed (#3015) - 1 moved to Go-only (#2985) = 6` |
| Disagreements carrying `[case.targets.c]` pin | 77 / 78 | **53 / 54** | Only `1` unpinned case (`id=1450`, `caught-regex-error-text`) |
| Additional both-static + CLIF disagreements outside `800` pair | 0 | **0** | `0` extra disagreements across remaining cohort entries |
| Full cohort independent run (`matched_all`, wall) | 583 (`66.14 s`) | **618** (`59.57 s`) | C: `pass=804`, `no-source=751`, `nonzero=22`, `wrong=20`, `build=9`; Go: `pass=941`, `no-source=394`, `compile=217`, `wrong=31`, `nonzero=23`; CLIF: `pass=1591`, `nonzero=15` |

## Shared Pass (`#2977` / `#2998`) vs. Independent Invocation Cross-Check

Every row of `target/services/joint.tsv` (`1,606` independent `faber-full` invocations at `cb077e50d`) was compared against `target/four/all/matrix.tsv` (`four-way` shared single-analysis pass at `a474dad53`, `#2998`):

- **Shared vs. independent discrepancies across all `1,606` fixtures (C, Go, and CLIF):** **`0`**
- **Attribution conclusion:** None of the `54` remaining disagreements originate in the shared frontend analysis or HIR handoff. Every remaining failure is an emitter-local (C or Go) lowering, formatting, or runtime issue.

## Exact Reconciliation of All `78` Baseline Disagreements (`23` Fixed + `1` Refused + `54` Still Failing = `78`)

### Resolved Baseline Disagreements (`24` of `78`: `23` Fixed to All-Pass + `1` Now Cleanly Go-Refused)

| Base ID | Cur ID | Baseline (`C` / `Go` / `CLIF`) | Current (`C` / `Go` / `CLIF`) | Disposition & Fix / Owner | Fixture |
| ---: | ---: | --- | --- | --- | --- |
| 88 | 85 | `nonzero` / `pass` / `pass` | `pass` / `pass` / `pass` | Fixed (`#2981` / `#2983`, `#3424`/`#3429`) | `corpus/behavior/register-lane/runner-traps-a-vector-lane-scalar-add/main.fab` |
| 98 | 95 | `pass` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3013`, `#3428`) | `corpus/behavior/optional/list-multiarg-call-result-alias/main.fab` |
| 119 | 116 | `wrong` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3015`, `#3498`) | `corpus/behavior/float-bit-patterns/a-non-canonical-f32-pattern-survives-the-byte-round-trip/main.fab` |
| 190 | 186 | `pass` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3013`, `#3428`) | `corpus/behavior/optional/list-alias-selector-sync/main.fab` |
| 246 | 243 | `pass` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3013`, `#3428`) | `corpus/behavior/optional/list-nested-coalesced-optional-peer/main.fab` |
| 292 | 289 | `wrong` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3015`, `#3498`) | `corpus/behavior/float-bit-patterns/a-quiet-nan-payload-and-negative-zero-survive/main.fab` |
| 318 | 316 | `nonzero` / `pass` / `pass` | `pass` / `pass` / `pass` | Fixed (`#2981` / `#2983`, `#3424`/`#3429`) | `corpus/behavior/register-lane/runner-traps-a-vector-lane-scalar-mul/main.fab` |
| 396 | 391 | `pass` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3013`, `#3428`) | `corpus/behavior/optional/list-coalesced-selector-peer/main.fab` |
| 447 | 440 | `nonzero` / `pass` / `pass` | `pass` / `pass` / `pass` | Fixed (`#2985`, `#3486`) | `corpus/behavior/textus-conversio/textus-to-sized-numerus-at-lower-boundary/main.fab` |
| 513 | 507 | `nonzero` / `pass` / `pass` | `pass` / `pass` / `pass` | Fixed (`#2981` / `#2984`, `#3424`/`#3480`) | `corpus/behavior/vector-coordinates/reads/main.fab` |
| 523 | 517 | `nonzero-timeout` (RSS OOM) / `pass` / `pass` | `pass` / `pass` / `pass` | Fixed (`#2981`, `#3424`) | `corpus/behavior/empty-dense/empty-vector-and-matrix-run-as-their-typed-zeros/main.fab` |
| 638 | 632 | `pass` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3013`, `#3428`) | `corpus/behavior/optional/list-coalesced-selector-siblings/main.fab` |
| 656 | 650 | `nonzero` / `pass` / `pass` | `pass` / `pass` / `pass` | Fixed (`#2981` / `#2983`, `#3424`/`#3429`) | `corpus/behavior/register-lane/runner-keeps-in-range-integer-vector-lanes-exact/main.fab` |
| 691 | 685 | `pass` / `wrong` / `pass` | `pass` / `no-source` / `pass` | Now explicitly refused at Go emit instead of silently miscompiling (`#3013` / `#3534`) | `corpus/behavior/optional/list-selector-copy-loop-provenance/main.fab` |
| 695 | 689 | `pass` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3013`, `#3428`) | `corpus/behavior/optional/list-call-result-alias-mutation/main.fab` |
| 770 | 763 | `wrong` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3015`, `#3498`) | `corpus/behavior/float-bit-patterns/a-signaling-f32-nan-keeps-its-payload/main.fab` |
| 849 | 840 | `nonzero` / `pass` / `pass` | `pass` / `pass` / `pass` | Fixed (`#2981` / `#2984`, `#3424`/`#3480`) | `corpus/behavior/matrix-display/a-non-square-float-matrix-prints-nested-rows/main.fab` |
| 896 | 886 | `nonzero` / `pass` / `pass` | `pass` / `pass` / `pass` | Fixed (`#2981` / `#2983`, `#3424`/`#3429`) | `corpus/behavior/register-lane/runner-traps-a-vector-lane-scalar-sub/main.fab` |
| 1105 | 1093 | `nonzero` / `pass` / `pass` | `pass` / `pass` / `pass` | Fixed (`#2981` / `#2983`, `#3424`/`#3429`) | `corpus/behavior/register-lane/runner-traps-a-vector-lane-scalar-mul-reversed/main.fab` |
| 1154 | 1141 | `pass` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3013`, `#3428`) | `corpus/behavior/optional/list-nested-selector-provenance/main.fab` |
| 1157 | 1144 | `pass` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3013`, `#3428`) | `corpus/behavior/optional/list-coalesced-optional-peer/main.fab` |
| 1351 | 1337 | `wrong` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3015`, `#3498`) | `corpus/behavior/float-bit-patterns/an-f64-signaling-nan-and-infinity-survive/main.fab` |
| 1371 | 1357 | `wrong` / `pass` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3015`, `#3498`) | `corpus/behavior/bits-ops/bits-shift-round-trip-clears-the-high-bits-at-the-width/main.fab` |
| 1388 | 1374 | `pass` / `wrong` / `pass` | `pass` / `pass` / `pass` | Fixed (`#3013`, `#3428`) | `corpus/behavior/optional/list-conditional-selection/main.fab` |

### Additional `#2980` C/Go Fixes Outside the Baseline `661` Both-Static Set

These fixtures were rejected by Go static checks at `98a27e25c` (so they were not inside the `78` both-static disagreements) and were fixed in `#2980`:

| Fix Issue (PR) | Cur ID | Baseline (`C` / `Go` / `CLIF`) | Current (`C` / `Go` / `CLIF`) | Fixture |
| --- | ---: | --- | --- | --- |
| `#2982` (`#3426`) | 1567 | `nonzero` (RSS OOM) / `compile` / `pass` | `pass` / `compile` / `pass` | `corpus/behavior/text-get/text-get-is-an-optional-character/main.fab` |
| `#3016` (`#3495`) & `#3017` (`#3481`) | 9 | `wrong` / `compile` (missing `strconv`) / `pass` | `pass` / `pass` / `pass` | `corpus/behavior/c-hazards/recovery-effects-sequence-with-sibling-argument/main.fab` |

## Cohort Changes Between `98a27e25c` (`1,622`) and `cb077e50d` (`1,606`)

None of the `78` baseline disagreements were excluded (`0` of `78`). The full cohort moved from `1,622` to `1,606` via `32` excluded and `16` newly eligible fixtures (`1,622 - 32 + 16 = 1,606`):

### Excluded (`32` fixtures removed by `#3404`'s `kernel`/`comptime`/`thread` selector fix)

| # | Exclusion Reason | Fixture |
| ---: | --- | --- |
| 1 | `kernel` / device program | `corpus/behavior/ad-activation/cross-entropy-primal-companion/main.fab` |
| 2 | `kernel` / device program (fixed on Metal in `#3408`) | `corpus/behavior/cross-entropy-batch-precision/main.fab` |
| 3 | `kernel` / device program | `corpus/behavior/cross-entropy-extreme/main.fab` |
| 4 | `kernel` / device program | `corpus/behavior/device-math/elementwise-tensor-tanh-tracks-the-precise-value/main.fab` |
| 5 | `kernel` / device program | `corpus/behavior/device-math/f64-sin-cos-track-the-precise-value-across-both-reductions/main.fab` |
| 6 | `kernel` / device program | `corpus/behavior/device-programs/empty-attention-runtime/main.fab` |
| 7 | `kernel` / device program | `corpus/behavior/device-programs/empty-attention/main.fab` |
| 8 | `kernel` / device program | `corpus/behavior/device-programs/empty-batched-matmul/main.fab` |
| 9 | `kernel` / device program | `corpus/behavior/device-programs/empty-literal-rope/main.fab` |
| 10 | `kernel` / device program | `corpus/behavior/device-programs/empty-literal-shared-gemv/main.fab` |
| 11 | `kernel` / device program | `corpus/behavior/device-programs/empty-matmul/main.fab` |
| 12 | `kernel` / device program | `corpus/behavior/device-programs/empty-runtime-rope/main.fab` |
| 13 | `kernel` / device program (checked independently in `#2998`) | `corpus/behavior/device-programs/exact-axis-sum/main.fab` |
| 14 | `kernel` / device program (checked independently in `#2998`) | `corpus/behavior/device-programs/generic-axis-extrema/main.fab` |
| 15 | `kernel` / device program | `corpus/behavior/device-programs/runtime-rope-half-kernel-dispatches-on-cpu-kir/main.fab` |
| 16 | `kernel` / device program | `corpus/behavior/device-programs/runtime-rope-kernel-dispatches-on-cpu-kir/main.fab` |
| 17 | `kernel` / device program | `corpus/behavior/device-programs/runtime-shaped-product-is-refused-before-any-cpu-launch/main.fab` |
| 18 | `kernel` / device program | `corpus/behavior/device-programs/runtime-shaped-product-launches-through-the-cpu-kir-dispatch/main.fab` |
| 19 | `kernel` / device program | `corpus/behavior/device-scatter-add/scatter-add-backward-accumulates-repeated-ids/main.fab` |
| 20 | `kernel` / `thread` program | `corpus/behavior/generic-params/policy-generic-scan-via-la/main.fab` |
| 21 | `kernel` / device program | `corpus/behavior/host-kernel/shaped-sign/main.fab` |
| 22 | `kernel` / device program | `corpus/behavior/kernel-call-default/single-lane-vector-two/main.fab` |
| 23 | `kernel` / device program | `corpus/behavior/kernel-launch/scalar-entry-return-with-independent-outputs/main.fab` |
| 24 | `kernel` / device program | `corpus/behavior/kernel-launch/three-sums-distinct-shapes/main.fab` |
| 25 | `kernel` / device program | `corpus/behavior/kernel-launch/two-whole-tensor-outputs-run-one-kernel-per-output/main.fab` |
| 26 | `kernel` / device program | `corpus/behavior/kernel-launch/u32-scalar-entry-return/main.fab` |
| 27 | `kernel` / device program | `corpus/behavior/kernel-size-arithmetic/runtime-size-binding-feeds-kernel-i64-size-arithmetic/main.fab` |
| 28 | `comptime` keyword (previously leaked via `\b` awk bug) | `corpus/behavior/policy-float/comptime-saturating-clamps/main.fab` |
| 29 | `kernel` / device program | `corpus/behavior/set-key-carriers/typed-set-keys-feed-tensor-indices/main.fab` |
| 30 | `kernel` / device program | `corpus/behavior/tensor-shift/span-stencil-four-point/main.fab` |
| 31 | `kernel` / device program | `corpus/behavior/tensor-shift/static-empty-whole-tensor/main.fab` |
| 32 | `thread` / `kernel` collectives | `corpus/behavior/thread-ordered/la-collectives/main.fab` |

### Newly Included (`16` fixtures added or eligible after `98a27e25c`, `0` disagreements)

| # | Status | Fixture |
| ---: | --- | --- |
| 1 | Eligible after `faber:console` selector support (`#3404`) | `corpus/behavior/console-selective-import/members-bind-under-aliases/main.fab` |
| 2 | Added after `98a27e25c` | `corpus/behavior/copy-duplicate/collection-intrinsic-copy-arg-duplicates-deeply/main.fab` |
| 3 | Eligible after `faber:console` selector support | `corpus/behavior/faber-stdlib/dual-faber-and-norma-import/main.fab` |
| 4 | Eligible after `faber:console` / prelude updates | `corpus/behavior/fault-prelude/conversion-fault-constructs-and-matches-en/main.fab` |
| 5 | Eligible after `faber:console` / prelude updates | `corpus/behavior/fault-prelude/conversion-fault-constructs-and-matches-without-import/main.fab` |
| 6 | Eligible after `faber:console` selector support | `corpus/behavior/getting-started-readme/public-1/main.fab` |
| 7 | Eligible after `faber:console` selector support | `corpus/behavior/getting-started-readme/public-3/main.fab` |
| 8 | Eligible after `faber:console` selector support | `corpus/behavior/getting-started-readme/public-4/main.fab` |
| 9 | Eligible after `faber:console` selector support | `corpus/behavior/getting-started-readme/public-8/main.fab` |
| 10 | Added after `98a27e25c` | `corpus/behavior/json-genus/missing-fields-use-declared-defaults/main.fab` |
| 11 | Eligible after `faber:console` selector support | `corpus/behavior/non-native-ints/accept-packed-word-and-byte-conversions/main.fab` |
| 12 | Eligible after `faber:console` selector support | `corpus/behavior/regex-consentit/regex-consentit-handles-wave3-lint-pattern-shapes/main.fab` |
| 13 | Eligible after `faber:console` selector support | `corpus/behavior/reserved-target-names/go-keywords-and-packages-as-faber-names/main.fab` |
| 14 | Eligible after `faber:console` selector support | `corpus/behavior/reserved-target-names/package-names-in-text-and-comments/main.fab` |
| 15 | Added after `98a27e25c` | `corpus/behavior/tensor/dense-f64-loop/main.fab` |
| 16 | Added after `98a27e25c` | `corpus/behavior/tensor/dense-f64-rmw-nonfinite/main.fab` |

## Unstable Case (`1 / 54`) & Pin Breakdown

- **Unstable (`1`):** `id=1431` (`corpus/behavior/template-holes/a-repeated-numbered-hole-reads-one-argument/main.fab`) flips between C `nonzero` (`exit 70`, `error: invalid Unicode scalar`) and C `wrong` (garbage UTF-8 output) across runs of byte-identical C source due to ASLR on a `(uint32_t)(const char *)` cast in `emitters-rs/c/src/text.rs` (tracked by `#3527`).
- **Pinned vs. unpinned:** `53` of the `54` remaining disagreements declare a `[case.targets.c]` diagnostic pin (`diagnostics = ["E1765"]`) independent of the shared stdout oracle; `1` case (`id=1450`, `corpus/behavior/regex-conversio-failable/caught-regex-error-text/main.fab`) carries no C pin (`#3530`).

## Owner-Specific Failure Groups (`54 / 54` Linked)

| Group | Side | Count | Owner Issue | Root Cause Summary |
| --- | --- | ---: | --- | --- |
| C-1a | C | 1 | `#3014` (`am:needs-human`) | Escaped Unicode scalar text exits `70` (`invalid Unicode scalar`) |
| C-1b | C | 6 | `#3527` | Single-char string literals (`Ty::Char` / `Value::Text`) cast pointer to `uint32_t` in `text.rs` (`invalid Unicode scalar` / ASLR UB) |
| C-2 | C | 9 | `#3528` | Shallow copy on nested records, spreads, and copied optional lists |
| C-3 | C | 4 | `#3529` | Wrapping, bits-switch, local-constant, and `d64` wide-carrier integer overflow exits `70` |
| C-4 | C | 4 | `#3530` | Regex display/error text (`atomic_group`, incl. sole unpinned `id=1450`), empty template OOM, and record-field `bN` decimal display |
| C-5 | C | 2 | `#3531` | `lista → tensor` count-mismatch error omits expected/actual counts |
| G-1 | Go | 8 | `#3532` | `f32` round-once, no-contraction, float-slot constant, wide-scalar, and `d64` wide-carrier arithmetic precision |
| G-2 + B-1 | Go (6) + Both (2) | 8 | `#3533` | `ConversioFault` (`*strconv.NumError` interface panic), tensor-slice bounds panic, and uncaught `exit65` conversion/JSON/loop handlers |
| G-3..G-5 | Go | 8 | `#3534` | Left-to-right operand evaluation order (3), remaining list alias forwarding (3), `alias-index` numeric code-point display (2) |
| B-2 | Both | 4 | `#3535` | Backslash JSON wire keys, bounded-list sink capacity reporting, int→enum error channel, and runtime affine/division shape guards |

## Still-Failing Baseline Disagreements (`54` of `78`)

Every row below failed in both `98a27e25c` and `cb077e50d` after passing C (`libclang`) and Go (`go/types`) static API checks and CLIF-JIT execution, matched identically in the `#2977`/`#2998` shared `four-way` pass, and is linked to an owner-specific regression issue (`id=1239` partially resolved on C via `#2985`, moving from `Both` to `Go-only`):

| ID | Side | Baseline (`C` / `Go` / `CLIF`) | Current (`C` / `Go` / `CLIF`) | `C-pin` | `four-way` (`ISA/CLIF/C/Go`) | Owner | Fixture |
| ---: | --- | --- | --- | :---: | --- | --- | --- |
| 25 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3014` | `corpus/behavior/textus/unicode-scalar-escape-prints-the-scalar/main.fab` |
| 27 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3530` | `corpus/behavior/conversio-runtime/textus-to-regex-produces-a-regex-value/main.fab` |
| 52 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3529` | `corpus/behavior/bits-ops/switch-integer-cases/main.fab` |
| 82 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/copy-with-changes/inherited-shared-fields-copy-independently/main.fab` |
| 202 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/host-float-round-once/f32-math-call-computes-in-f64/main.fab` |
| 212 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-acquisition/marked-named-spread-accept/main.fab` |
| 228 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/host-float-round-once/f32-chain-rounds-once-at-the-store/main.fab` |
| 329 | Both | `nonzero` (65) / `nonzero` (2) / `pass` | `nonzero` (65) / `nonzero` (2) / `pass` | yes | `pass/pass/exit65/exit2` | `#3533` | `corpus/behavior/conversio-error-sites/scalar-errors-caught/main.fab` |
| 353 | Go | `pass` / `nonzero` (65) / `pass` | `pass` / `nonzero` (65) / `pass` | yes | `pass/pass/pass/exit65` | `#3533` | `corpus/behavior/failable-call/console-conversion-propagation/main.fab` |
| 372 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/optional/list-selector-local-forwarding/main.fab` |
| 374 | Both | `nonzero` (70) / `nonzero` (65) / `pass` | `nonzero` (70) / `nonzero` (65) / `pass` | yes | `pass/pass/exit70/exit65` | `#3535` | `corpus/behavior/json-genus/backslash-wire-key-keeps-one-backslash/main.fab` |
| 399 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/d64-wide-carriers/division-keeps-the-exact-product-until-the-store/main.fab` |
| 423 | Both | `nonzero` (70) / `nonzero` (70) / `pass` | `nonzero` (70) / `nonzero` (70) / `pass` | yes | `pass/pass/exit70/exit70` | `#3535` | `corpus/behavior/sink-into/the-sink-method-reports-a-full-bounded-list/main.fab` |
| 444 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/c-hazards/effectful-receiver-then-callback-factory/main.fab` |
| 448 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3530` | `corpus/behavior/scriptum-template/empty-template-prints-an-empty-line/main.fab` |
| 475 | Go | `pass` / `nonzero` (2) / `pass` | `pass` / `nonzero` (2) / `pass` | yes | `lir/pass/pass/exit2` | `#3533` | `corpus/behavior/tensor/tensor-slice-out-of-range-reaches-catch/main.fab` |
| 479 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/textus/computed-range-window-reads-the-substring/main.fab` |
| 541 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/emit-gap-exec/alias-helper-stores-one-argument-into-another/main.fab` |
| 554 | Go | `pass` / `nonzero` (65) / `pass` | `pass` / `nonzero` (65) / `pass` | yes | `pass/pass/pass/exit65` | `#3533` | `corpus/behavior/handled-conversion-recovery/main.fab` |
| 600 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3529` | `corpus/behavior/store-policy/plain-wide-wrapping-multiply/main.fab` |
| 602 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/alias-index/ascii-alias-indexes-by-character/main.fab` |
| 664 | Go | `pass` / `nonzero` (65) / `pass` | `pass` / `nonzero` (65) / `pass` | yes | `pass/pass/pass/exit65` | `#3533` | `corpus/behavior/json-genus/valor-to-genus-fills-missing-primitives-with-natural-defaults/main.fab` |
| 759 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-acquisition/copy-then-own-nested/main.fab` |
| 770 | Both | `nonzero` (70) / `nonzero` (70) / `pass` | `nonzero` (70) / `nonzero` (70) / `pass` | yes | `pass/pass/exit70/exit70` | `#3535` | `corpus/behavior/ordo/integer-to-enum-failure-propagates-through-the-channel/main.fab` |
| 773 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-acquisition/copy-nested-store-independent/main.fab` |
| 823 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/reduction/a-sum-below-the-cap-returns/main.fab` |
| 856 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/optional/list-reference-recursive-roots/main.fab` |
| 858 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/optional/list-copied-optional-forwarding/main.fab` |
| 865 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/float-slot-constant/an-integer-constant-expression-into-a-float-cell-prints-as-a-float/main.fab` |
| 871 | Both | `nonzero` (65) / `nonzero` (2) / `pass` | `nonzero` (65) / `nonzero` (2) / `pass` | yes | `pass/pass/exit65/exit2` | `#3533` | `corpus/behavior/conversio-error-sites/text-to-number-failures-at-several-sites-reach-the-catch/main.fab` |
| 910 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/exact-integer/bitnot-of-u64-max-overflows/main.fab` |
| 1058 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3531` | `corpus/behavior/lista-tensor-conversio/declared-error-channel-carries-count-mismatch-to-the-caller/main.fab` |
| 1064 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-acquisition/copy-nested-independent/main.fab` |
| 1065 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-value/nested-copy-bidirectional/main.fab` |
| 1085 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/range-step/ascending-range-with-positive-step-counts-up/main.fab` |
| 1149 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-value/nested-copy-with-changes/main.fab` |
| 1180 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3530` | `corpus/behavior/bits-ops/bits-print-as-hex-at-the-full-width/main.fab` |
| 1191 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/tensor-lift/a-wide-scalar-rounds-to-the-element-width-before-the-operation/main.fab` |
| 1194 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/range-step/descending-range-with-positive-step-counts-down/main.fab` |
| 1203 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/float-int-compare/call-operands-evaluate-in-source-order/main.fab` |
| 1239 | Go *(was Both)* | `nonzero` / `nonzero` / `pass` | `pass` / `nonzero` (2) / `pass` | yes | `pass/pass/pass/exit2` | `#3533` | `corpus/behavior/conversio-runtime/textus-numerus-width-overflow-is-a-catchable-conversio-error/main.fab` |
| 1265 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3529` | `corpus/behavior/local-constants/named-fact-store-policy/main.fab` |
| 1328 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3533` | `corpus/behavior/handled-loop-control/nested-routes-and-return/main.fab` |
| 1343 | Both | `wrong` / `wrong` / `pass` | `wrong` / `wrong` / `pass` | yes | `exit70/pass/wrong/wrong` | `#3535` | `corpus/behavior/shape-guard/affine-and-division-relations-are-checked-at-run-time/main.fab` |
| 1387 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3531` | `corpus/behavior/lista-tensor-conversio/runtime-count-mismatch-caught-locally/main.fab` |
| 1414 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/host-float-round-once/f32-stores-round-once-at-every-site/main.fab` |
| 1431 | C | `nonzero` (70, ASLR) / `pass` / `pass` | `nonzero` (70, ASLR) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/template-holes/a-repeated-numbered-hole-reads-one-argument/main.fab` |
| 1450 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | **no** | `pass/pass/wrong/pass` | `#3530` | `corpus/behavior/regex-conversio-failable/caught-regex-error-text/main.fab` |
| 1472 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/membership/range-operands-evaluate-left-to-right-and-once/main.fab` |
| 1486 | C | `nonzero` (70) / `pass` / `pass` | `nonzero` (70) / `pass` / `pass` | yes | `pass/pass/exit70/pass` | `#3529` | `corpus/behavior/d64-wide-carriers/comparison-beyond-the-carrier-dominates-by-sign/main.fab` |
| 1506 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/host-no-contraction/f32-computes-wide-and-f64-products-round-before-the-subtract/main.fab` |
| 1552 | C | `wrong` / `pass` / `pass` | `wrong` / `pass` / `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-value/nested-copy-with-changes-override/main.fab` |
| 1555 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/alias-index/text-alias-indexes-by-scalar-value/main.fab` |
| 1584 | Go | `pass` / `wrong` / `pass` | `pass` / `wrong` / `pass` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/host-float-round-once/f32-comparison-compares-the-unrounded-value/main.fab` |
