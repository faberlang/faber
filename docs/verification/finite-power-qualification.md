# Finite mapping and numeric power qualification (#4691)

> **Evidence posture:** This page records **measured** qualification evidence for [`faberlang/faber#4691`](https://github.com/faberlang/faber/issues/4691) (P5 of `#4656`), covering the shared `.power(n)` intrinsic and Unicode superscript integer power spelling (`x²`, `evolve¹⁰`, `r⁻¹`) after P1 (`#4687`), P2 (`#4688`), P3 (`#4689`), and P4 (`#4690`). It separates **frontend**, **host execution**, **emitted source**, and **device / KIR** evidence, and lists unsupported cases by route without claiming hardware execution from lowering alone. Derived **orbit** and **fixed-state** conformance remain out of scope and belong to `#4668`.

## Compiler and verification scope

- **Build tested:** local `faber-bare 1.46.0` (`target/debug/faber-bare`, built from `main` `8801bb7ca` with P1–P4 included) using `--library-home native`.
- **Built-in targets in `faber-bare`:** `faber`, `metal`, `fhir`, and `clif` (`clif-jit` for `run`). External source emitters (`c`, `go`, `python`, `rust`, `swift`, `ts`) are not bundled in `faber-bare`.
- **Host oracle reused:** `direct_step` in [`crates/radix-mir-lower/src/lower/space_mapping_power_test.rs`](../../crates/radix-mir-lower/src/lower/space_mapping_power_test.rs) (extended with `mapping_power_superscript_matches_direct_step_oracle_and_method_on_clif_jit`).

## Conformance fixtures

| Fixture | Locale / Shape | Key coverage |
| --- | --- | --- |
| [`corpus/behavior/finite-mapping-power/main.fab`](../../corpus/behavior/finite-mapping-power/main.fab) | `en` single-file (`exit = 0`) | Three-spelling parity (direct superscript `f²(pt)`, bound powered point `let point<Endo> b2 ← f²`, explicit method `f.power(2)(pt)`) against `direct_step` oracle; `Bit` 2-cycle (`flip¹ ≢ id`, `flip² ≡ id`, `flip¹⁰`, `flip.power(11)`), closure-backed 2-cycle, `State` disjoint 2-cycles (ordinal `78`: `swap¹.ordinal() = 78`, `swap².ordinal() = 27`), `State` 4-cycle (ordinal `108`), tail-into-fixed-point (ordinal `111`); iteration laws (`f.power(a + b) ≡ f²(f³)`, `(f²)³ ≡ f⁶`, `f.power(2).power(3) ≡ f.power(6)`); double-digit exponent (`¹⁰` / `.power(10)`); numeric parity for `signed`, `f64`, and `d64` (including `r⁻¹ ≡ r.power(-1) ≡ 0.5`). Expected stdout: `swap1=78 swap2=27 cyc6=177 cyc10=177 x10=59049 r_inv=0.5`. |
| [`corpus/behavior/finite-mapping-power-la/main.fab`](../../corpus/behavior/finite-mapping-power-la/main.fab) | `la` single-file (`exit = 0`) | Paired Latin reader-locale spelling (`spatium`, `punctum`, `longitudo`/`ordinalis`, `adfirma`, `signatus`, `fractus`, `d64`) verifying `Bit` 2-cycle, `Status` 4-cycle (`108`), bound powered points, chained `(cyc²)³ ≡ cyc⁶`, `¹⁰`, and numeric parity (`x⁰`, `x²`, `x¹⁰`, `r⁻¹`, `d²`, `d¹⁰`). |
| [`corpus/product/finite-mapping-power-import/`](../../corpus/product/finite-mapping-power-import/main.fab) ([`domain.fab`](../../corpus/product/finite-mapping-power-import/domain.fab), [`faber.toml`](../../corpus/product/finite-mapping-power-import/faber.toml)) | `en` cross-module package (`exit = 0`) | Imports `State`, `Endo`, `Bit`, `BitEndo` across `./domain`; checks `flip¹ ≢ id`, `flip² ≡ id`, bound `cyc¹⁰`, `cyc²(cyc³(pt)) ≡ cyc.power(exp_two + exp_three)(pt)`, `(cyc²)³ ≡ cyc⁶`, and numeric `base¹⁰`/`ratio⁻¹`. Used for cold/warm `target/faber/ir/v2` cache reload vs `--no-ir-cache`. Expected stdout: `flip2=1 cyc10=177 base10=59049 ratio_inv=0.5`. |
| [`corpus/behavior/finite-mapping-power-device-reject/main.fab`](../../corpus/behavior/finite-mapping-power-device-reject/main.fab) | `en` device refusal (`check_only = true`, `E1741`) | Pins explicit `E1741` refusal on `let point<Endo> g ← f²` inside `@ public kernel` for both `metal` and `clif-jit`. |

Note: `corpus/reference/operator-group/superscript-power/superscript-power.fab` (P1) remains the compact reference exemplar for numeric superscript powers (`x²`, `r⁻¹`).

## Evidence matrix by route

### 1. Frontend (lex, parse, typecheck, locales, imports, formatting, cache)

| Check / Route | Observed status | Exact evidence |
| --- | --- | --- |
| Semantic check (`--deny W0046`) | **Pass** | `faber-bare check --library-home native --deny W0046` passed on `finite-mapping-power/main.fab`, `finite-mapping-power-la/main.fab`, and `finite-mapping-power-import/main.fab`. |
| Lowering check (`check --lower`) | **Pass** | `faber-bare check --lower --library-home native` passed on all three executable fixtures (`en`, `la`, cross-module package). |
| Formatter (`preserve` default, `--common`) | **Pass (idempotent)** | `faber-bare format --common --write` formatted 4 files; subsequent `--common --check` and default `--check` both reported `5 files already formatted`. |
| Formatter (`--canonical`, `--compact`) | **Pass (idempotent)** | Verified 2-pass byte-identical formatting on `en`, `la`, and package `main.fab` (with `domain.fab` present); superscript spellings (`²`, `¹⁰`) and `.power(...)` calls were preserved verbatim in every style. |
| Corpus roundtrip (`--target roundtrip`) | **Pass** | `corpus corpus/behavior --filter finite-mapping-power --target roundtrip`: `3 passed, 0 failed` (`finite-mapping-power`, `finite-mapping-power-la`, `finite-mapping-power-device-reject`). Product packages report `not-applicable` on standalone `roundtrip` (`product package directories are not standalone Faber source files`). |
| Reader-locale refusals (`en` and `la`) | **Pass (rejected as specified)** | Probed with `faber-bare check --library-home native`: `x⁻` → `E2062` (lex); `x⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹` → `E2063` (lex); `x⁻¹` (signed `en`/`la`), `f⁻¹` (`en`/`la`), `f.power(-1)` (`en`) → `E0978`; non-endomap `S → T` `f²` (`en`/`la`) → `E2037`; non-integer mapping exponent `f.power(1.5)` (`en`) → `E1094`. |
| Numeric matrix parity (P2 `#4688`) | **Covered on `main`** | `crates/radix-semantic/src/passes/typecheck/potentia_exponent_test.rs` covers integers, modular/saturating words, `inf`, decimals, floating-point families, and rationals across exponents `0/1/2/10/-1` in `la` and `en`. |

### 2. Host execution (`clif-jit`, P4 oracle, IR cache)

| Check / Route | Observed status | Exact evidence |
| --- | --- | --- |
| P4 direct-step host oracle + P5 superscript test | **Executed live (pass)** | `cargo test --locked -p radix-mir-lower mapping_power_`: `9 passed, 0 failed` (`0.54s`), including all 256 `S → S` endomaps (`9,216` checks), `mapping_power_superscript_matches_direct_step_oracle_and_method_on_clif_jit`, empty/filtered/computed/closure powers, one-shot receiver & exponent evaluation, `right_fiber`, zero-power identity skip, and explicit runtime traps (`negative`, `64-bit host budget`, `256 input/dense-position`). |
| Corpus `clif-jit` (`behavior`) | **Executed live (pass)** | `corpus corpus/behavior --filter finite-mapping-power --target clif-jit`: `2 passed, 1 refused (designed: E1741), 0 failed`. |
| Corpus `clif-jit` (`product`) | **Executed live (pass)** | `corpus corpus/product --filter finite-mapping-power-import --target clif-jit`: `1 passed, 0 failed`. |
| Cache reload vs `--no-ir-cache` (package) | **Executed live (identical)** | Starting with no `target/` directory: `--no-ir-cache` ran cleanly and wrote no `target/` dir; cold default `run` populated `corpus/product/finite-mapping-power-import/target/faber/ir/v2` (`budget-state.json` `schema_version: 2`, `generation: 3`); warm default `run` produced byte-identical stdout (`flip2=1 cyc10=177 base10=59049 ratio_inv=0.5`) and exit `0`. |
| Cache reload vs `--no-ir-cache` (single-file) | **Executed live (identical)** | `run --no-ir-cache` and default `run` produced byte-identical output for both `finite-mapping-power/main.fab` (`en`) and `finite-mapping-power-la/main.fab` (`la`). |
| `d64` runtime negative exponent | **Executed live (trapped to `⊥`)** | `d⁻¹ ⊥ sentinel`, `d.power(-1) ⊥ 0.0`, and dynamic `d.power(e) ⊥ -9.0` (`e = -1.0`) all entered their `⊥` handler on `clif-jit`. |

### 3. Emitted source

| Route | Observed status | Exact evidence / boundary |
| --- | --- | --- |
| `faber-bare emit -t faber` (`en` and `la`) | **Emitted & inspected** | Re-emitted both `finite-mapping-power/main.fab` and `finite-mapping-power-la/main.fab`; superscript forms (`f⁰`, `f¹`, `f²`, `f¹⁰`, `(cyc²)³`, `flip¹`, `flip²`, `flip¹⁰`, `x⁰`, `x²`, `x¹⁰`, `r⁻¹`) and explicit `.power(n)` forms remain distinct and preserved in emitted source. |
| MIR lowering parity (P2 `#4688`) | **Covered on `main`** | `crates/radix-module/src/intrinsics/potentia_emit_test.rs` pins identical MIR dumps across superscript and `.power(n)` for integers, `u8`, `inf`, `modulus<u8>`, `saturatus<u8>`, `fractus`, `f32`, `d64`, `d64 ↦ i64 via half_even`, and `decimalis[32, 2]`. |
| External source emitters (`c`, `go`, `python`, `rust`, `swift`, `ts`) | **Not executed here; designed refusal `E1765`** | `faber-bare` does not bundle external source emitters. Corpus manifests pin `[case.targets.*] diagnostics = ["E1765"]` matching the shared function-space preflight gate (`function_space_target_unsupported_not_yet` in `crates/radix-codegen-shared/src/space_loop_gate.rs` and `crates/radix-program/src/analyze_preflight.rs`). No emitted target programs were executed. |

### 4. Device / KIR

| Route | Observed status | Exact evidence / boundary |
| --- | --- | --- |
| `faber-bare emit -t metal` (`finite-mapping-power-device-reject`) | **Refused (`E1741`)** | Reports three `E1741` errors: `device mapping point lookup outside a lane-form kernel`, `device mapping power (bounded u8 ordinal table)`, and `device mapping application outside a lane-form kernel`. **No Metal shader was emitted and no GPU hardware execution is claimed.** |
| Device MIR lowering (`radix-mir-lower`) | **Refused (`function_space_device_power_not_yet`)** | `mapping_power_device_kernel_declines_cleanly` verifies explicit `MirError::not_yet` with issue `function_space_device_power_not_yet`. |
| Inline `f²(State[s]).i` inside `@ public kernel` | **Refused at analysis (`E0677`)** | Calling a powered-point expression directly inside a kernel is rejected before lowering with `E0677` (`kernel call to expression is not device-legal (reason: dynamic)`). |

## Unsupported and refused cases by route

| Case | Route / Phase | Result / Exact boundary |
| --- | --- | --- |
| Malformed superscript (`x⁻`) | Lex (`en`, `la`) | `E2062` (`InvalidSuperscriptExponent`) |
| Superscript literal overflow (`x⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹⁹`) | Lex (`en`, `la`) | `E2063` (`SuperscriptExponentOverflow`) |
| Constant negative integer power (`x⁻¹`, `2⁻¹`, `2.power(-1)`) | Semantic (`en`, `la`) | `E0978` (`PowerExponentNegative`) |
| Constant negative mapping power (`f⁻¹`, `f.power(-1)`) | Semantic (`en`, `la`) | `E0978` (`PowerExponentNegative`); negative mapping powers and inversion are outside `#4667` |
| Runtime negative mapping exponent (`f.power(neg)`) | Host runtime (`clif-jit`) | Explicit panic abort (`negative`) |
| Mapping exponent `≥ 2^64` or chained overflow `a × b ≥ 2^64` | Host runtime (`clif-jit`) | Explicit panic abort (`64-bit host budget`) |
| Closure-backed mapping power inverse / `.ordinal()` above budget | Host runtime (`clif-jit`) | Explicit panic abort (`256 input/dense-position` budget) |
| Non-endomap power (`S → T`, including equal-size distinct spaces or strict subsets) | Semantic (`en`, `la`) | `E2037` (`SpaceRelationNotProvable` for `≡`) |
| Non-integer mapping exponent (`f.power(1.5)`, `d64`, `bool`, `text`, `point<S>`) | Semantic (`en`, `la`) | `E1094` (argument type mismatch) |
| Non-mapping point power, relation/product/sum power, complex/text/bool/`unsigned` receiver | Semantic (`en`, `la`) | `UnknownMethod` (matches `.power(n)`) |
| Bare `decimalis` (`Primitive::Decimal`) and `rationalis` (`Type::Rational`) power | MIR lowering | Pre-existing gap (`unsupported_mir_lowering_method_call_before_runtime_provider_mir_lowering_not_yet`) identical for both spellings (documented in P2 `potentia_emit_test.rs`) |
| `modulus<u8>`, `modulus<u64>`, `saturatus<u8>`, `d64`, `decimalis[32, 2]` constant `-1` | Semantic (`en`, `la`) | Existing implicit `Conversion` wrapping hides `-1` from `const_int_exact`, so both spellings pass typecheck identically (P2 `potentia_exponent_test.rs`); `d64` traps to `⊥` at runtime |
| Specialized mapping refinements / unresolved operands | Host MIR lowering | `MirError::not_yet` (`specialized mapping power refinements`, `mapping power requires resolved operands`) |
| Finite function spaces and mapping powers on source emitters (`c`, `go`, `python`, `rust`, `swift`, `ts`) | Codegen preflight | `E1765` (`function_space_target_unsupported_not_yet`) |
| Device kernels using `f.power(n)` or `f²` | Device analysis / MIR | `E0677` (inline dynamic call) or `E1741` (`function_space_device_power_not_yet`); no GPU execution |
