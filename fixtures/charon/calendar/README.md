# Charon Calendar Import Fixture (`time-core 0.1.9`, Issue #436)

Repeatable, source-stripped, path-free Charon structured LLBC JSON fixtures for
`time_core::util::days_in_year` and its reachable helpers, captured with the
pinned `#434` extraction recipe (`fixtures/charon/src/extract.fab`).

## Source & Pinned Reference

- **Crate:** `time-core 0.1.9` (crates.io, `https://github.com/time-rs/time`)
- **Upstream git commit:** `5d8737c39b9170c36c99cfc1f9f49cf0c059c63a` (`path_in_vcs: "time-core"`)
- **Tarball SHA-256:** `9e1c906769ad99c88eaa54e728060edef082f8e358ff32030cb7c7d315e81109`
- **License / attribution:** `MIT OR Apache-2.0` (`Copyright (c) Jacob Pratt et al.`), plus Rust `core` helpers (`MIT OR Apache-2.0`, `The Rust Project Developers`). See [`NOTICE`](NOTICE).
- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`)
- **Rust toolchain:** `nightly-2026-11-25`
- **Target / checks:** `aarch64-apple-darwin` (64-bit pointer width), `overflow_checks = true` (`-C overflow-checks=yes`), `--mir elaborated`

## Reference Extraction Command (#430)

```sh
charon cargo --sysroot default --no-dedup-serialized-ast \
  --start-from crate::util::days_in_year \
  --include 'core::num::_::wrapping_mul' \
  --include 'core::num::_::unsigned_abs' \
  --dest-file calendar.llbc -- --lib
```

The committed fixtures run through `fixtures/charon/src/extract.fab`, which
adds `--no-doc-comments --mir elaborated --format json`, strips embedded Rust
source files/snippets/comments/doc attributes, redacts local paths, writes
canonical sorted-key compact JSON, and emits companion `schema_version = "1"`
provenance records.

## Artifacts (All < 256 KiB)

| File | Bytes | Role |
| --- | ---: | --- |
| `expanded.llbc.json` | 67,558 | Normalized replay LLBC with `--include 'core::num::_::wrapping_mul'` and `--include 'core::num::_::unsigned_abs'` (all 4 bodies present) |
| `expanded.provenance.json` | 3,097 | `schema_version = "1"` provenance record for `expanded.llbc.json` |
| `expanded.inventory.json` | 3,396 | Expected resolved-path inventory and call graph for `expanded.llbc.json` |
| `unexpanded.llbc.json` | 42,865 | Companion replay LLBC without `--include` (core helpers remain opaque/foreign) |
| `unexpanded.provenance.json` | 2,911 | `schema_version = "1"` provenance record for `unexpanded.llbc.json` |
| `unexpanded.inventory.json` | 2,652 | Expected resolved-path inventory and call graph for `unexpanded.llbc.json` |
| `NOTICE` | 2,467 | Upstream `time-core 0.1.9` and Rust `core` license/attribution notices |
| `regenerate.fab` | 6,793 | Pure-Faber regeneration & digest-comparison script using `extract.fab` |
| `verify_calendar_fixture.fab` | 27,206 | Offline pure-Faber verifier (inventory, path-based ID comparison, stripping, and negative/tamper checks) |

### Replay SHA-256 Digests

- `expanded.llbc.json`: `8b64fcc2afd3f8e8329a60b4b5a0c0e0772779e479ed2222a4432a9ac56fdfb9`
- `unexpanded.llbc.json`: `ae41e6a8dfbf551acf27d6ed4773ee953f495bf18277e3463a567585973c0733`

Both normalized replay LLBC artifacts fit well under the 256 KiB repository
limit (`262,144` bytes), so the full offline replay JSON files are committed
alongside `regenerate.fab`.

## Resolved Function Inventory (Expanded vs. Unexpanded)

`time-core 0.1.9`'s `util::is_leap_year` casts `year: i32` to `i64`, then calls
`i64::unsigned_abs` and `u64::wrapping_mul` (not the `i32`/`u32` variants used
only by `range_validated::is_leap_year`).

| `def_id` | Resolved Item Path | Signature | `src_kind` | `is_local` | Expanded | Unexpanded | Calls |
| ---: | --- | --- | --- | :---: | --- | --- | --- |
| `0` | `time_core::util::days_in_year` | `(i32) -> u16` | `Normal` | `true` | `Transparent` / `Structured` | `Transparent` / `Structured` | `is_leap_year` |
| `1` | `time_core::util::is_leap_year` | `(i32) -> bool` | `Normal` | `true` | `Transparent` / `Structured` | `Transparent` / `Structured` | `unsigned_abs`, `wrapping_mul` |
| `2` | `core::num::<i64>::unsigned_abs` | `(i64) -> u64` | `InherentImpl` | `false` | `Transparent` / `Structured` | **`Foreign` / `Opaque`** | — |
| `3` | `core::num::<u64>::wrapping_mul` | `(u64, u64) -> u64` | `InherentImpl` | `false` | `Transparent` / `Structured` | **`Foreign` / `Opaque`** | — |
| `4` | `core::clone::Clone::clone_from` | — | — | — | `Err` (`NotUsed`) | `Err` (`NotUsed`) | — |
| `5` | `core::clone::impls::<i32 as core::clone::Clone>::clone` | `(&i32) -> i32` | `TraitImpl` | `false` | `Foreign` / `Opaque` | `Foreign` / `Opaque` | — |
| `6` | `core::clone::impls::<i64 as core::clone::Clone>::clone` | `(&i64) -> i64` | `TraitImpl` | `false` | `Foreign` / `Opaque` | absent | — |
| `7` | `core::clone::impls::<u64 as core::clone::Clone>::clone` | `(&u64) -> u64` | `TraitImpl` | `false` | `Foreign` / `Opaque` | absent | — |

`translated.ordered_decls` in both variants resolves by path to:
`[unsigned_abs, wrapping_mul, is_leap_year, days_in_year]`.

## Observed Charon 0.1.343 Structured LLBC Shapes

Downstream readers consuming `expanded.llbc.json` encounter these exact JSON
shapes across the four calendar functions:

- **Item names (`item_meta.name` / `Err.name`):** Parent-linked list of
  `{"Untagged": {"elem": <elem>, "parent": <node|null>}}` where `<elem>` is
  `{"Ident": [name, disambiguator]}`, `{"Impl": {"Ty": {"skip_binder": <ty>}}}`
  (inherent impls), or `{"Impl": {"Trait": {"impl_trait": {"Untagged": {"skip_binder": {"id": ..., "generics": {"types": [<ty>]}}}}}}}`.
- **Types:** `{"Untagged": {"Scalar": "Bool"}}`,
  `{"Untagged": {"Scalar": {"Integer": {"Signed": "I32" | "I64"}}}}`,
  `{"Untagged": {"Scalar": {"Integer": {"Unsigned": "U16" | "U64"}}}}`, and
  `{"Untagged": {"Ref": [<region>, <ty>, "Shared"]}}`.
- **Function body:** `"Opaque"` (string) when missing/foreign, or
  `{"Structured": {"locals": {"arg_count": N, "locals": [...]}, "body": {"id": ..., "statements": [...]}}}`.
- **Statements (`stmt.kind`):**
  - `"Return"` (unit string)
  - `{"StorageLive": <local_index>}` / `{"StorageDead": <local_index>}`
  - `{"Assign": [<place>, <rvalue>]}`
  - `{"Call": {"call": {"func": {"Regular": {"kind": {"Fun": <def_id>}, "generics": ...}}, "args": [<operand>...], "safety": "Inherit"}, "dest": <place>, "on_unwind": <block>}}`
  - `{"Switch": {"branches": [<block_0>, <block_1>], "data": {"scrutinee": {"Value": <operand>}, "branches": [[<const_expr>, <branch_idx>]], "fallback": <branch_idx>}}}`
- **Rvalues:**
  - `{"Use": [<operand>, "Yes"]}`
  - `{"UnaryOp": [{"Cast": <target_ty>}, <operand>]}`
  - `{"BinaryOp": [<binop>, <lhs>, <rhs>]}` with observed `<binop>` values:
    `"BitAnd"`, `"Le"`, `"Lt"`, `{"Sub": "Wrap"}`, `{"Mul": "Wrap"}`.
- **Operands:**
  - `{"Copy": [<place>, <copy_trait_impl_ref>]}`
  - `{"Move": <place>}`
  - `{"Const": {"Untagged": {"kind": {"Integer": {"Signed"|"Unsigned": [<width>, "<decimal>"]}}, "ty": <ty>}}}`
- **Switch discriminants:** `{"Untagged": {"kind": {"Bool": false}, "ty": {"Untagged": {"Scalar": "Bool"}}}}`.

## Verification & Regeneration

Verify offline (inventory, resolved-path cross-comparison, provenance digests,
stripping/redaction, and negative tamper checks):

```sh
faber check --lower fixtures/charon/calendar/regenerate.fab
faber check --lower fixtures/charon/calendar/verify_calendar_fixture.fab
faber format --check fixtures/charon/calendar
fsh fixtures/charon/calendar/verify_calendar_fixture.fab
```

Regenerate and compare against the committed artifacts (downloads `time-core
0.1.9` from crates.io, verifies its tarball SHA-256, runs `extract.fab` for
both variants; pass `--tarball <path>` for offline tarball replay or `--write`
to refresh outputs):

```sh
fsh fixtures/charon/calendar/regenerate.fab
```
