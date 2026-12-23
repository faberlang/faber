# Charon Supported Subset & Measured Matrix (Epic #430, Issue #471)

Published, verified snapshot of what `charon-import` supports today, measured across six live replay suites plus bounded scale testing, temp elision, and two-revision comparison. Every count below matches [`matrix.json`](matrix.json) and is cross-checked live by `fsh tools/charon-diff/tests/workflow_replay_test.fab` through `tools/charon-diff/src/stage_report.fab`.

See [`WORKFLOW.md`](WORKFLOW.md) for copyable commands, toolchain requirements, ownership rules, and the `#23` migration handoff.

## Anti-Inflation Counting Rules

`tools/charon-diff/src/stage_report.fab` enforces four strict stage separations:

1. **Entry-point stages** (`extraction`, `translation`, `build`) use `unit = entry_points` and count only **requested public entry points**.
2. **Helpers and opaque foreign dependencies** (e.g., `core::num::Impl::unsigned_abs`, `strsim::generic_hamming`, `Drop` glues, `core::panicking::*`, intrinsics, `Clone` decls) are counted separately and **never** added to entry-point denominators or numerators.
3. **Behavioral stage** (`behavior`) uses `unit = cases` and stays strictly separate from entry-point counts.
4. **Duplicate `case_id`s or missing receipts** fail integrity (`integrity.ok = false`, exit code `1`).

## Headline Rollup (Cross-Checked Live)

| Rollup | Suites | Entry Points | Helpers Excl. | Opaques Excl.* | Extract | Translate | Build | Behavior Cases (ok / refused / failed / skipped) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| **4-suite `#470` subtotal** | 4 | 12 | 4 | 23 | 12/12 | 6/12 (+6 ref) | 6/12 (6 att) | 2,309,685 / 5 / 0 / 0 (denom 2,309,690) |
| **6-suite `#471` total** | 6 | 15 | 8 | 37 | 15/15 | 8/15 (+7 ref) | 8/15 (8 att) | 2,309,711 / 7 / 0 / 0 (denom 2,309,718) |

\*In `stage_report.fab` / `inspect_llbc_fixture`, `opaque_dependencies` records every non-body foreign `fun_decl` (including compiler intrinsics such as `add_with_overflow` / `mul_with_overflow`). For `hamming`, that bucket is `6 Opaque + 1 Intrinsic = 7` (with `panic_in_cleanup#4` declared unreferenced).

## Per-Suite Measured Results

| Suite | Issue | Entry Points | Helpers Excl. | Opaques Excl. | Extract | Translate | Build | Behavior (ok / refused / failed / skipped) | Replay LLBC Bytes |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | ---: |
| `calendar` (`time-core 0.1.9`) | #450 | 2 | 2 | 3 | 2/2 | 2/2 | 2/2 | 20,005 / 0 / 0 / 0 | 67,558 |
| `lexer` (`radix_lexer::scan::is_trojan_bidi_control`) | #452 | 1 | 0 | 1 | 1/1 | 1/1 | 1/1 | 2,224,128 / 0 / 0 / 0 | 33,865 |
| `alignment` (`charon_alignment_fixture`) | #453 | 2 | 0 | 7 | 2/2 | 2/2 | 2/2 | 65,546 / 0 / 0 / 0 | 112,582 |
| `controls` (`charon_controls_fixture`) | #454 | 7 | 2 | 12 | 7/7 | 1/7 (+6 ref) | 1/7 (1 att) | 6 / 5 / 0 / 0 | 250,633 |
| `hamming` (`strsim 0.11.1`) | #464 | 1 | 1 | 7 | 1/1 | 1/1 | 1/1 | 20 / 0 / 0 / 0 | 195,835 |
| `closures` (`charon_closures_fixture`) | #467 | 2 | 3 | 7 | 2/2 | 1/2 (+1 ref) | 1/2 (1 att) | 6 / 2 / 0 / 0 | 104,875 |

### Suite Details

- **Calendar (`time-core 0.1.9`, `#450`):** Differential `rustc` vs native CLIF across `20,005` years (`-10,000..=10,000` plus `i32::MIN`, `-2,000,000,000`, `2,000,000,000`, `i32::MAX`). Excluded helpers: `core::num::Impl::unsigned_abs#2`, `core::num::Impl::wrapping_mul#3`.
- **Temp Elision (`#466`):** Conservative single-use scalar temp elision on `calendar` reduces bindings **`23 → 15`** (`elided = 8`, `before_sha256 = 8c8a07279b7e87ef51d4937672931d49416468c9ef349742184f40b0a54b4b3a`, `after_sha256 = f33057c6ef5621eb92c04b1122fcea9148b6eece93618370da6c1b5464add94f`):
  - `unsigned_abs` (`fun:2`): `7 → 5` (`elided = 2`, `mut 3→1`, `let 4→4`)
  - `wrapping_mul` (`fun:3`): `4 → 3` (`elided = 1`, `mut 1→0`, `let 3→3`)
  - `is_leap_year` (`fun:1`): `9 → 5` (`elided = 4`, `mut 6→4`, `let 3→1`)
  - `days_in_year` (`fun:0`): `3 → 2` (`elided = 1`, `mut 3→2`, `let 0→0`)
  - Re-verified across all `20,005` calendar years plus `5` negative controls (`stores`, `multi_use`, `call_order`, `cross_branch`, `cast_lit`) and reassigned-local preservation.
- **Two-Revision Calendar Comparison (`#469`):** `time-core 0.1.9` (`time_core@0.1.9`, commit `5d8737c39b9170c36c99cfc1f9f49cf0c059c63a`, manifest `e4fcb8945ac8`, source `607982677c91`, raw `74,099` B) vs `time-core 0.1.8` (`time_core@0.1.8`, commit `14da652cc731cbe86afbc5b99442f3a0cd747e60`, manifest `d3aa5f1f016b`, source `e318c8b45487`, raw `74,102` B). Both normalize to identical replay LLBC (`67,558` B, SHA-256 prefix `8b64fcc2afd3`) and identical `src/generated.fab`; rev2 passes `faber check --lower` and matches `rustc` on native CLIF across `14` test years. Older releases evaluated: `0.1.2` (no `Cargo.lock`), `0.1.3`–`0.1.6` (opaque `panic_const_rem_*`), `0.1.7` (unsupported `Read` operands and `global_decls`).
- **Lexer Predicate (`radix_lexer::scan::is_trojan_bidi_control`, `#452`):** `1,112,064` valid Unicode scalars (`U+0000..=U+D7FF` ∪ `U+E000..=U+10FFFF`) × 2 paths (Path A: native CLIF, Path B: Rust bootstrap via `faber emit --target rust`) = `2,224,128` checks, accepting exactly `9` scalars (`U+202A..=U+202E`, `U+2066..=U+2069`), plus shifted-endpoint negative control.
- **Mach-O Alignment (`charon_alignment_fixture`, `#453`):** `65,538` valid differential cases (`0..=1023` × `1..=32` × 2 widths + 2 near-limit `u32`/`u64` cases) + `4` trap controls (`u32`/`u64` zero divisor & overflow) + `4` byte-identical ARM64 Mach-O object pairs (`add-checked.lir`, `multi_arith.lir` × `--opt none`/`--opt basic`) = `65,546` behavior checks, plus `emitters/isa/tests/verify.py` and native ARM64 execution of `multi_arith.o`.
- **Refusal & Boundary Controls (`charon_controls_fixture`, `#454`):** `6` differential cases passed (`checked_add_u32` valid/zero/max/overflow + `wrapping_add_u32` valid/overflow) and `5` refused/blocked (`shift_left_u32`, `index_array`, `mutate_before_panic`, `aliased_collection`, `observable_drop`). Note: `lower_checked_arith_function` lowers `checked_add_u32` (`1/7` in translation probe) and refuses `wrapping_add_u32` because it is a checked-arithmetic-only probe; `wrapping_add_u32` is still verified differentially via `wrapping<u32>`.
- **Iterator Example (`strsim 0.11.1` Hamming distance, `#464`):** `20/20` differential Unicode & error cases (canonical, empty, equal ASCII/Unicode, unequal lengths, distinct UTF-8 byte lengths with equal scalar count, combining vs precomposed, non-BMP, embedded NUL, and aliased immutability) with restricted `PATH` (no `rustc`/`cargo`/`charon`). Mutation negative control (`char_ne` → `char_eq`) fails non-zero (`exit=1, failed=12, wrong_output=12`). Declared non-body foreign items: `6` `Opaque` (`5` referenced + `panic_in_cleanup#4` unreferenced) + `1` `Intrinsic` (`add_with_overflow#7`).
- **Closure Controls (`charon_closures_fixture`, `#467`):** Noncapturing closure `double_plus_one_twice` lowered with receiver elision and zero runtime dispatch, matching live `rustc` on native CLIF across `6/6` inputs (`-10 -> -37`, `0 -> 3`, `1 -> 7`, `7 -> 31`, `42 -> 171`, `100 -> 403`). Refusals (`2`): `escaping_mutable_capture` (real negative fixture `escaping_capture.llbc.json`) and `non_empty_closure_env` (synthetic control injecting 1 captured `i32` field into `noncapturing.llbc.json`).

## API Slice vs Whole-Crate Coverage

Charon import targets **explicit, minimal API slices** — never whole crates:

| Crate | Version | Supported API Slice | Whole Crate Imported? | Not Included |
| --- | --- | --- | :---: | --- |
| `time-core` | `0.1.9` (`0.1.8` rev2) | `time_core::util::days_in_year`, `time_core::util::is_leap_year` | **No** | Other `time-core` modules (unit conversions, formatting, validated ranges). |
| `strsim` | `0.11.1` | `strsim::hamming` (monomorphic `generic_hamming::<Chars, Chars, char, char>`) | **No** | Levenshtein, Damerau-Levenshtein, Jaro, Jaro-Winkler, Sorensen-Dice, and unspecialized generic `generic_hamming`. |
| `radix-lexer` | `0.84.0` | `radix_lexer::scan::is_trojan_bidi_control` | **No** | All other lexer scanning, tokenization, and diagnostic logic. |

## Resource & Scale Findings (`#465`)

Measured from [`fixtures/charon/scale/measurements.json`](../../fixtures/charon/scale/measurements.json) on `aarch64-apple-darwin` (`poll_interval_ms = 50`, extraction caps: `120 s`, `4 GiB RSS`, `512 MiB` output; inspection caps: `64 MiB`, depth `256`, `60 s`, `4 GiB RSS`):

| Suite / Scope | Cache | Mode | Output Bytes | Extract Wall (ms) | Extract Peak RSS (MiB) | Inspect Status | Inspect Wall (ms) | Inspect Peak RSS (MiB) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `scalar_control` | cold | `default_structured` | 68,043 | 547 | 130.0 | `accepted` | 1,353 | 163.7 |
| `scalar_control` | warm | `default_structured` | 68,043 | 182 | 16.5 | `accepted` | 1,332 | 163.6 |
| `empty_presentation` | cold | `default_structured` | 4,896,137 | 19,799 | 1,869.6 | `accepted` | 14,975 | 2,366.5 |
| `empty_presentation` | warm | `default_structured` | 4,896,137 | 767 | 438.9 | `accepted` | 15,080 | 2,324.8 |
| `empty_presentation` | warm | `no_code_duplication` | 4,896,137 | 760 | 436.9 | `accepted` | 14,946 | 2,377.1 |
| `empty_presentation` | warm | `ullbc` | 4,895,972 | 760 | 427.6 | `declined` (`unstructured_llbc_unsupported`) | 14,512 | 2,209.7 |
| `FaberCodegen::generate` | warm | `default_structured` | 367,246,633 | 3,340 | 606.3 | `declined` (`file_too_large`) | 1,117 | 154.6 |
| `FaberCodegen::generate` | warm | `no_code_duplication` | 259,962,083 | 3,076 | 603.8 | `declined` (`file_too_large`) | 1,104 | 153.5 |
| `FaberCodegen::generate` | warm | `ullbc` | 240,797,395 | 2,809 | 602.5 | `declined` (`file_too_large`) | 1,195 | 153.9 |

**Key findings:**

- **Importer RSS amplification dominates:** Inspecting `4.7 MiB` `empty_presentation` JSON peaked at `2.2–2.38 GiB` RSS (`~500×` input byte size) in `~15.0 s` inside `fsh` / `norma:json`. By contrast, `fs.byte_length` rejected `230–350 MiB` `FaberCodegen::generate` outputs in `~1.1 s` at `~154 MiB` RSS without reading them.
- **Mode tradeoff:** `--no-code-duplication` cut `FaberCodegen::generate` bytes by `29.2%` and statements by `49.4%` (`220,026 → 111,405`), switches by `59.1%` (`5,869 → 2,398`), while raising `Loop` wrappers `8.28×` (`151 → 1,251`). `--ullbc` saved only `5.2%` more bytes while losing structured control flow.
- **Forced low-budget stop:** With `--max-output-bytes 16777216` (`16 MiB`), `charon-extract` stopped `FaberCodegen::generate` cleanly (`stop_reason = "output_size_limit"`, exit `125`, `usable = false`, `retry_performed = false`, `group_cleaned = true`, `unusable_labeled = true`, inspection skipped). Observed overshoot at `50 ms` polling: `46,137,313` B (`44.0 MiB`) in `2,814 ms` at `595.9 MiB` RSS.

## Unsupported Cases & Exact Refusal Reasons

| Unsupported Shape | Refusal Reason Code / Stage | Source |
| --- | --- | --- |
| Raw pointers / dereferences | `raw_pointer`, `raw_deref` (`admit`) | `src/admit.fab` |
| `unsafe` items or operations (`UndefinedBehavior`, unsafe calls) | `unsafe_item`, `unsafe_operation` (`admit`) | `src/admit.fab` |
| Interior mutability (`Cell` / `RefCell`) / shared mutation | `shared_mutation` (`admit`) | `src/admit.fab`, `controls` |
| Nontrivial `Drop` / cleanup / unwind handlers | `nontrivial_drop`, `nontrivial_unwind`, `abort_terminator` (`admit`) | `src/admit.fab`, `controls` |
| Escaping `&mut` borrows | `escaping_borrow` (`admit`) | `src/admit.fab` |
| Escaping mutable closure captures | `escaping_mutable_capture` (`lower`) | `src/lower_closure.fab`, `closures` |
| Any closure with captured fields (non-empty env) | `non_empty_closure_env` (`lower`) | `src/lower_closure.fab`, `closures` |
| Trait objects / dynamic dispatch / indirect `FnPtr` | `unsupported_reference`, `unsupported_call`, `indirect_call_unsupported` (`reach` / `admit` / `lower_closure`) | `src/reach.fab`, `src/admit.fab`, `src/lower_closure.fab` |
| Unresolved foreign / opaque calls (e.g., `panic_const_rem_*`, `panic_const_shl_overflow`, `panic_bounds_check`) | `opaque_foreign_call` (`admit`) | `src/admit.fab`, `controls`, `time-core 0.1.3–0.1.6` |
| Multi-level `Break(n > 0)` / `Continue(n > 0)` | Rejected by structured loop lowering | `src/lower_loop.fab` |
| Signed `%`, width-sized shifts, out-of-bounds indexing | Refused at admission / checked lowering | `src/lower_checked_arith.fab`, `controls` |
| `Read` operands & `global_decls` references | Refused as unknown operand / global ref | `time-core 0.1.7` |
| Unstructured ULLBC (`--ullbc`) | `unstructured_llbc_unsupported` (`validate`) | `src/validate.fab`, `scale` |
| Deduplicated AST encoding (missing `--no-dedup-serialized-ast`) | `unsupported_dedup_encoding` (`validate`) | `src/validate.fab` |

## Target Assumptions

- **Pointer width:** Explicit `32`-bit vs `64`-bit `usize`/`isize` verified against provenance (`pointer_width_mismatch`); all committed fixtures target 64-bit `aarch64-apple-darwin` (`usize → u64`).
- **Overflow checks:** Fixtures are extracted with `-C overflow-checks=yes` (`overflow_checks = true`). Mismatches against provenance are refused (`overflow_mode_mismatch`).
- **Primary target (`clif`):** Native execution uses `faber build --target clif` (zero Rust/Charon dependency at build or run time).
- **Optional Rust bootstrap (`faber emit --target rust`):** Tested on `lexer` Path B; requires `rustc` and links `faber-rt-rust` (`default-features = false`), which exports `trap::abort`.

## Treatment of Traps

- Checked arithmetic (`add_with_overflow`, `sub_with_overflow`, `CheckedAdd`/`CheckedSub`) lowers through explicit `trapping<W>` stores so overflow traps immediately at the exact Rust operation boundary as `execution_failure` — never masked by Faber's exact-width expression widening.
- Unsigned remainder (`%`) emits an explicit divisor-zero panic guard (`execution_failure`).
- Rust `char` inputs lower to validated Unicode scalar values (`0..=0xD7FF` ∪ `0xE000..=0x10FFFF`); surrogate or out-of-range scalars trap explicitly.
- In `charon-diff`, expected-trap cases match on `failure_class = "execution_failure"` and non-zero exit status rather than panic message wording.

## Remaining Blockers

1. **Unified `main.fab` translate dispatch:** `tools/charon-import/src/main.fab` currently dispatches `translate`/`import` only through `admit.default_scalar_policy()` and `lower_calls`. Specialized importers (`calendar_import.fab`, `hamming_import.fab`, `lexer_import.fab`, `alignment_import.fab`, `lower_closure.fab`, `elide_temps.fab`, `inventory.fab`, `revision_diff.fab`) are not yet routed through a single CLI flag surface.
2. **`admit.fab` `on_unwind:UndefinedBehavior` alignment:** `admit.fab` refuses `on_unwind:UndefinedBehavior` as `nontrivial_unwind` on Charon `0.1.343` overflow-checked intrinsic calls, while `lower_checked_arith.fab`, `lower_usize_counter.fab`, `alignment_import.fab`, and `lower_closure.fab` accept it when paired with explicit overflow assertions.
3. **`faber-rt-rust` (`default-features = false`) bootstrap:** `crates/faber-rt-core` is retired; optional Rust bootstrap links `emitters-rs/rust/runtime/rust` directly (`trap::abort` is already exported).
4. **`library_home` intra-package sibling imports (`E0470`):** Multi-file generated packages (such as `strsim-hamming` with `src/adts.fab` + `src/generated.fab` + `src/adapters/chars_cursor_adapter.fab`) are staged under `src/<pkg>/` in `hamming_validation_test.fab` rather than resolved purely through `[paths] library_home`.
5. **Private helper naming / aliasing warnings (`W0027`):** Ongoing cleanup across generated multi-module packages to keep emitted code warning-free under `faber check --lower`.
6. **Importer memory amplification (`~500×`):** `fsh` / `norma:json` inspection hits `~2.3 GiB` RSS on a `4.7 MiB` LLBC file, keeping emitter-sized outputs (`230–350 MiB`) above the default `64 MiB` `--max-bytes` intake cap.
