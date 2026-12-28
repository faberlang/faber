# C and Go Execution Disagreements Ledger After Static Acceptance

Fixture-level verification ledger for `#3008` under Epic `#2980` (*Resolve cross-target corpus execution and lowering discrepancies*), reproducing the paired C/Go/CLIF cohort via `tools/resident-spike/targets/` after landing the `#2980` C, Go, ISA, KIR, and MIR fixes (`#2981`–`#2986`, `#3009`–`#3013`, `#3015`–`#3017`, `#3408`).

## Environment, Revision & Toolchains

- **Compiler revision:** `cb077e50d` (`main`, `faber 1.45.0` built as `target/release/faber-full` with `all-emitters,prebuilt-clif-runtime`, in-process `faber-emit-c`, `faber-emit-go`, `faber-gen-isa`, and `clif-jit`)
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

## Baseline vs. Current Cohort Comparison

| Metric | Original `#2975` Baseline | Current (`cb077e50d`) | Delta / Notes |
| --- | ---: | ---: | --- |
| Full selected cohort | 1,622 | **1,606** | `-16` leaked `kernel`/`comptime` fixtures excluded in `#3404` |
| Paired static-checked cohort | 800 | **800** | Checksum-ordered first 800 fixtures where both C & Go emitted |
| C static API rejections (`800` pair) | — | **8** | `790.2 ms` wall (`controls passed`) |
| Go static API rejections (`800` pair) | — | **121** | `65.7 ms` wall (`controls passed`); `105/217` Go compile errors across full `1,606` cohort match `#2834` (`int` vs `int64`) |
| Passed both C & Go static checks (`800` pair) | 664 | **672** | `+8` statically accepted |
| Both static + CLIF passed (`800` pair) | 661 | **669** | `+8` eligible for execution parity |
| **Execution disagreements (both static + CLIF pass)** | **78** | **54** | **`-24` eliminated (`30.8%` reduction)** |
| — C only failed | 36 | **26** | `-10` (fixed by `#2981`, `#2982`, `#2983`, `#2984`, `#2985`, `#3015`, `#3016`) |
| — Go only failed | 31 | **22** | `-9` (fixed by `#3013`, `#3015`, `#3017`, plus `int`/import/emission fixes) |
| — Both C & Go failed | 11 | **6** | `-5` (fixed by `#3015`, `#3016`/`#3017`, and `#2981`–`#2985`) |
| Disagreements carrying `[case.targets.c]` pin | — | **53 / 54** | Only `1` unpinned case (`id=1450`, `caught-regex-error-text`) |
| Additional both-static + CLIF disagreements outside `800` pair | — | **0** | `0` extra disagreements across the remaining `806` cohort entries |
| Full `1,606` independent run (`matched_all`, wall) | — | **618** (`59.57 s`) | C: `pass=804`, `no-source=751`, `nonzero=22`, `wrong=20`, `build=9`; Go: `pass=941`, `no-source=394`, `compile=217`, `wrong=31`, `nonzero=23`; CLIF: `pass=1591`, `nonzero=15` |

## Shared Pass (`#2977` / `#2998`) vs. Independent Invocation Cross-Check

Every row of `target/services/joint.tsv` (`1,606` independent `faber-full` invocations at `cb077e50d`) was compared against `target/four/all/matrix.tsv` (`four-way` shared single-analysis pass at `a474dad53`, `#2998`):

- **Shared vs. independent discrepancies across all `1,606` fixtures (C, Go, and CLIF):** **`0`**
- **Attribution conclusion:** None of the `54` remaining disagreements originate in the shared frontend analysis or HIR handoff. Every remaining failure is an emitter-local (C or Go) lowering, formatting, or runtime issue.

## Accounting Summary: Excluded, Fixed, Unstable, Pinned & Still Failing

- **Excluded (`16`):** `kernel` and `comptime` fixtures leaked by the earlier GNU-awk `\b` regex in `tools/resident-spike/select` were excluded in `#3404` (`1,622 → 1,606`).
- **Fixed (`-24` disagreements resolved since `#2975`):**
  - C memory/crash & display fixes: `#2981` (`#3424`), `#2982` (`#3426`), `#2983` (`#3429`), `#2984` (`#3480`), `#2985` (`#3486`), `#3015` (`#3498`), `#3016` (`#3495`).
  - Go alias, import & display fixes: `#3013` (`#3428`), `#3015` (`#3498`), `#3017` (`#3481`).
  - Static compile-time Go rejections (`int` vs `int64` loop locals): `105` of `217` Go compile failures across the `1,606` cohort remain tracked by `#2834`.
- **Unstable (`1` of `54`):** `id=1431` (`corpus/behavior/template-holes/a-repeated-numbered-hole-reads-one-argument/main.fab`) flips between C `exit70` (`error: invalid Unicode scalar`) and C `wrong` (garbage UTF-8) depending on ASLR because `emitters-rs/c/src/text.rs` casts a `const char *` pointer to `uint32_t` (`#3527`).
- **Fixture pins vs. unpinned:** `53` of the `54` remaining disagreements declare a `[case.targets.c]` diagnostic pin (`E1765` or target refusal) independent of the shared stdout oracle; `1` case (`id=1450`, `corpus/behavior/regex-conversio-failable/caught-regex-error-text/main.fab`) is unpinned (`#3530`).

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

## Complete Fixture-Level Ledger (`54` Remaining Disagreements)

Every row below passed both C (`libclang`) and Go (`go/types`) static API checks and passed CLIF-JIT execution, matched identically in the `#2977`/`#2998` shared `four-way` pass, and disagreed on C and/or Go runtime execution:

| ID | Side | C | Go | `C-pin` | `four-way` (`ISA/CLIF/C/Go`) | Owner | Fixture |
| ---: | --- | --- | --- | :---: | --- | --- | --- |
| 25 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3014` | `corpus/behavior/textus/unicode-scalar-escape-prints-the-scalar/main.fab` |
| 27 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3530` | `corpus/behavior/conversio-runtime/textus-to-regex-produces-a-regex-value/main.fab` |
| 52 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3529` | `corpus/behavior/bits-ops/switch-integer-cases/main.fab` |
| 82 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/copy-with-changes/inherited-shared-fields-copy-independently/main.fab` |
| 202 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/host-float-round-once/f32-math-call-computes-in-f64/main.fab` |
| 212 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-acquisition/marked-named-spread-accept/main.fab` |
| 228 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/host-float-round-once/f32-chain-rounds-once-at-the-store/main.fab` |
| 329 | Both | `nonzero` (65) | `nonzero` (2) | yes | `pass/pass/exit65/exit2` | `#3533` | `corpus/behavior/conversio-error-sites/scalar-errors-caught/main.fab` |
| 353 | Go | `pass` | `nonzero` (65) | yes | `pass/pass/pass/exit65` | `#3533` | `corpus/behavior/failable-call/console-conversion-propagation/main.fab` |
| 372 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/optional/list-selector-local-forwarding/main.fab` |
| 374 | Both | `nonzero` (70) | `nonzero` (65) | yes | `pass/pass/exit70/exit65` | `#3535` | `corpus/behavior/json-genus/backslash-wire-key-keeps-one-backslash/main.fab` |
| 399 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/d64-wide-carriers/division-keeps-the-exact-product-until-the-store/main.fab` |
| 423 | Both | `nonzero` (70) | `nonzero` (70) | yes | `pass/pass/exit70/exit70` | `#3535` | `corpus/behavior/sink-into/the-sink-method-reports-a-full-bounded-list/main.fab` |
| 444 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/c-hazards/effectful-receiver-then-callback-factory/main.fab` |
| 448 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3530` | `corpus/behavior/scriptum-template/empty-template-prints-an-empty-line/main.fab` |
| 475 | Go | `pass` | `nonzero` (2) | yes | `lir/pass/pass/exit2` | `#3533` | `corpus/behavior/tensor/tensor-slice-out-of-range-reaches-catch/main.fab` |
| 479 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/textus/computed-range-window-reads-the-substring/main.fab` |
| 541 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/emit-gap-exec/alias-helper-stores-one-argument-into-another/main.fab` |
| 554 | Go | `pass` | `nonzero` (65) | yes | `pass/pass/pass/exit65` | `#3533` | `corpus/behavior/handled-conversion-recovery/main.fab` |
| 600 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3529` | `corpus/behavior/store-policy/plain-wide-wrapping-multiply/main.fab` |
| 602 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/alias-index/ascii-alias-indexes-by-character/main.fab` |
| 664 | Go | `pass` | `nonzero` (65) | yes | `pass/pass/pass/exit65` | `#3533` | `corpus/behavior/json-genus/valor-to-genus-fills-missing-primitives-with-natural-defaults/main.fab` |
| 759 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-acquisition/copy-then-own-nested/main.fab` |
| 770 | Both | `nonzero` (70) | `nonzero` (70) | yes | `pass/pass/exit70/exit70` | `#3535` | `corpus/behavior/ordo/integer-to-enum-failure-propagates-through-the-channel/main.fab` |
| 773 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-acquisition/copy-nested-store-independent/main.fab` |
| 823 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/reduction/a-sum-below-the-cap-returns/main.fab` |
| 856 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/optional/list-reference-recursive-roots/main.fab` |
| 858 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/optional/list-copied-optional-forwarding/main.fab` |
| 865 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/float-slot-constant/an-integer-constant-expression-into-a-float-cell-prints-as-a-float/main.fab` |
| 871 | Both | `nonzero` (65) | `nonzero` (2) | yes | `pass/pass/exit65/exit2` | `#3533` | `corpus/behavior/conversio-error-sites/text-to-number-failures-at-several-sites-reach-the-catch/main.fab` |
| 910 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/exact-integer/bitnot-of-u64-max-overflows/main.fab` |
| 1058 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3531` | `corpus/behavior/lista-tensor-conversio/declared-error-channel-carries-count-mismatch-to-the-caller/main.fab` |
| 1064 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-acquisition/copy-nested-independent/main.fab` |
| 1065 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-value/nested-copy-bidirectional/main.fab` |
| 1085 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/range-step/ascending-range-with-positive-step-counts-up/main.fab` |
| 1149 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-value/nested-copy-with-changes/main.fab` |
| 1180 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3530` | `corpus/behavior/bits-ops/bits-print-as-hex-at-the-full-width/main.fab` |
| 1191 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/tensor-lift/a-wide-scalar-rounds-to-the-element-width-before-the-operation/main.fab` |
| 1194 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/range-step/descending-range-with-positive-step-counts-down/main.fab` |
| 1203 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/float-int-compare/call-operands-evaluate-in-source-order/main.fab` |
| 1239 | Go | `pass` | `nonzero` (2) | yes | `pass/pass/pass/exit2` | `#3533` | `corpus/behavior/conversio-runtime/textus-numerus-width-overflow-is-a-catchable-conversio-error/main.fab` |
| 1265 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3529` | `corpus/behavior/local-constants/named-fact-store-policy/main.fab` |
| 1328 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3533` | `corpus/behavior/handled-loop-control/nested-routes-and-return/main.fab` |
| 1343 | Both | `wrong` | `wrong` | yes | `exit70/pass/wrong/wrong` | `#3535` | `corpus/behavior/shape-guard/affine-and-division-relations-are-checked-at-run-time/main.fab` |
| 1387 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3531` | `corpus/behavior/lista-tensor-conversio/runtime-count-mismatch-caught-locally/main.fab` |
| 1414 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/host-float-round-once/f32-stores-round-once-at-every-site/main.fab` |
| 1431 | C | `nonzero` (70, ASLR) | `pass` | yes | `pass/pass/exit70/pass` | `#3527` | `corpus/behavior/template-holes/a-repeated-numbered-hole-reads-one-argument/main.fab` |
| 1450 | C | `wrong` | `pass` | **no** | `pass/pass/wrong/pass` | `#3530` | `corpus/behavior/regex-conversio-failable/caught-regex-error-text/main.fab` |
| 1472 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/membership/range-operands-evaluate-left-to-right-and-once/main.fab` |
| 1486 | C | `nonzero` (70) | `pass` | yes | `pass/pass/exit70/pass` | `#3529` | `corpus/behavior/d64-wide-carriers/comparison-beyond-the-carrier-dominates-by-sign/main.fab` |
| 1506 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/host-no-contraction/f32-computes-wide-and-f64-products-round-before-the-subtract/main.fab` |
| 1552 | C | `wrong` | `pass` | yes | `pass/pass/wrong/pass` | `#3528` | `corpus/behavior/bounded-value/nested-copy-with-changes-override/main.fab` |
| 1555 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3534` | `corpus/behavior/alias-index/text-alias-indexes-by-scalar-value/main.fab` |
| 1584 | Go | `pass` | `wrong` | yes | `pass/pass/pass/wrong` | `#3532` | `corpus/behavior/host-float-round-once/f32-comparison-compares-the-unrounded-value/main.fab` |
