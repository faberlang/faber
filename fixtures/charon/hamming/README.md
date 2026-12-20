# Charon Hamming Fixture & Expected Call Graph (Issue #437)

Part of Epic #430. Freezes the concrete, monomorphized Charon extraction of
`strsim 0.11.1`'s Unicode `hamming` entry point alongside its unspecialized
generic contrast. This fixture is an input contract for downstream importer
work; it does not implement the Hamming algorithm.

## Pinned Extraction Reference

- **Upstream crate:** `strsim 0.11.1` (MIT License; see [`NOTICE`](NOTICE))
  - Tarball SHA-256: `7da8b5736845d9f2fcb837ea5d9e2628564b3b043a70948a3f0b778838c5fb4f`
  - Upstream commit: `76c5a900e6e12cfc605eee5ab6e36300384c8682`
  - `Cargo.toml` SHA-256: `e74cc8f9ab1f8680c26aebab519e3fbda7521eebd1e8fdcebdfc2e1bf138a875`
  - `Cargo.lock` SHA-256: `f4fe3d3c39b104ab5b1bed5cb5165e2ca884a733575a550b52a68e9ef092cad2`
  - `src/` digest (per #434 rule): `6a6805c56d02f23b9750920c6c8ebcd5cce12ef8dcf78932e9331f40af25d0af`
- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`)
- **Rust toolchain:** `nightly-2026-11-25`
- **Target:** `aarch64-apple-darwin` (64-bit pointer width)
- **Overflow checks:** `-C overflow-checks=yes` (dev profile default; `ub_checks = true`, `contract_checks = false`)
- **Flags (specialized):**
  ```text
  charon cargo --sysroot default --no-dedup-serialized-ast --no-doc-comments --mir elaborated --format json --mono --start-from crate::hamming -- --lib --locked --offline
  ```
- **Flags (unspecialized contrast):** same flags with `--mono` omitted.

## Files in This Directory

| File | Bytes | Role |
| --- | --- | --- |
| `specialized.llbc.json` | `195,835` | Normalized, source-stripped, path-redacted `--mono` replay LLBC (strictly under the 256 KiB limit) |
| `specialized.provenance.json` | `2,876` | Schema-v1 provenance record for the specialized (`--mono`) extraction |
| `specialized.inventory.json` | `14,062` | Expected type, function, body/opaque/intrinsic, call-site, and `#430` comparison inventory |
| `unspecialized.provenance.json` | `2,864` | Schema-v1 provenance record for the unspecialized contrast (normalized LLBC is `729,616` bytes, omitted to stay under 256 KiB) |
| `unspecialized.inventory.json` | `28,188` | Expected inventory of the unspecialized generic contrast (`generic_hamming` retains 4 type params / 7 trait clauses) |
| `regenerate.fab` | — | Self-contained pure-Faber deterministic regeneration recipe (fetches/verifies `strsim 0.11.1`, runs both extractions, normalizes per #434) |
| `verify_hamming_fixture.fab` | — | Pure-Faber verifier checking provenance, digests, stripping, redaction, size limits, live call-graph cross-checks, and generic isolation |
| `NOTICE` | `1,824` | Full MIT license text and upstream attribution for `strsim 0.11.1` |

## Specialized Concrete Types (`--mono`)

All 9 `Ok` type declarations have zero unresolved type, const-generic, or trait-clause parameters (`4` `Err` entries are unused built-in vtables):

| `def_id` | Kind | Opacity | Item | Shape / Variants |
| --- | --- | --- | --- | --- |
| `T[0]` | `Struct` | `Transparent` | `()` | Unit tuple (0 fields) |
| `T[1]` | `Struct` | `Transparent` | `str` | `_0: [u8]` |
| `T[2]` | `Enum` | `Foreign` | `Result<usize, StrSimError>` | `Ok(usize)`, `Err(StrSimError)` |
| `T[3]` | `Enum` | `Transparent` | `strsim::StrSimError` (local) | `DifferentLengthArgs` |
| `T[4]` | `Opaque` | `Foreign` | `core::str::iter::Chars<'_>` | Opaque foreign iterator struct |
| `T[5]` | `Struct` | `Transparent` | `(Chars<'_>, Chars<'_>)` | `_0: Chars`, `_1: Chars` |
| `T[6]` | `Struct` | `Transparent` | `(Option<char>, Option<char>)` | `_0: Option<char>`, `_1: Option<char>` |
| `T[7]` | `Enum` | `Foreign` | `Option<char>` | `None`, `Some(char)` |
| `T[8]` | `Struct` | `Transparent` | `(usize, bool)` | `_0: usize`, `_1: bool` (overflow return tuple) |

## Specialized Function Declarations: Bodies vs Opaque vs Intrinsics

`translated.fun_decls` contains **9 `Ok` entries and 0 `Err` entries**. All have zero unresolved type, const-generic, or trait-clause parameters.

| `def_id` | Classification | Local / Opacity | Referenced? | Rust Item & Signature |
| --- | --- | --- | --- | --- |
| `F[0]` | **Structured body** | local / `Transparent` | Entry root | `strsim::hamming(&str, &str) -> Result<usize, StrSimError>` |
| `F[1]` | **Opaque** | foreign / `Foreign` | Yes (`F[0]`) | `core::str::<impl str>::chars(&str) -> Chars<'_>` |
| `F[2]` | **Structured body** | local / `Transparent` | Yes (`F[0]`) | `strsim::generic_hamming::<Chars, Chars, char, char>(Chars, Chars) -> Result<usize, StrSimError>` (`R=0, T=0, C=0, Tr=0`) |
| `F[3]` | **Opaque** | foreign / `Foreign` | Yes (`F[2]`) | `<Chars as IntoIterator>::into_iter(Chars) -> Chars` |
| `F[4]` | **Opaque** (`lang_item = PanicInCleanup`) | foreign / `Foreign` | **No** | `core::panicking::panic_in_cleanup() -> !` |
| `F[5]` | **Opaque** | foreign / `Foreign` | Yes (`F[2]`) | `<Chars as Iterator>::next(&mut Chars) -> Option<char>` |
| `F[6]` | **Opaque** | foreign / `Foreign` | Yes (`F[2]`) | `<char as PartialEq<char>>::ne(&char, &char) -> bool` |
| `F[7]` | **Intrinsic** | foreign / `Foreign` | Yes (`F[2]`) | `core::intrinsics::add_with_overflow::<usize>(usize, usize) -> (usize, bool)` |
| `F[8]` | **Opaque** (`lang_item = PanicAddOverflow`) | foreign / `Foreign` | Yes (`F[2]` `Assert`) | `core::panicking::panic_const::panic_const_add_overflow() -> !` |

## Actual Call Sites (`src/lib.rs` in `strsim 0.11.1`)

- In **`F[0]` `strsim::hamming`** (`src/lib.rs:84:0-86:1`):
  - `stmt#5` (`src/lib.rs:85:20-85:29`): `Call F[1]` (`a.chars()`)
  - `stmt#11` (`src/lib.rs:85:31-85:40`): `Call F[1]` (`b.chars()`)
  - `stmt#14` (`src/lib.rs:85:4-85:41`): `Call F[2]` (concrete `generic_hamming::<inst>`)
- In **`F[2]` `strsim::generic_hamming::<inst>`** (`src/lib.rs:53:0-72:1`):
  - **Iterator setup:** `stmt#46` (`src/lib.rs:59:30-59:43`) and `stmt#56` (`src/lib.rs:59:45-59:58`): `Call F[3]` (`IntoIterator::into_iter`)
  - **Iterator advance (in loop):** `stmt#77` (`src/lib.rs:62:15-62:25`) and `stmt#86` (`src/lib.rs:62:27-62:37`): `Call F[5]` (`Iterator::next`)
  - **Character comparison:** `stmt#174` (`src/lib.rs:64:19-64:25`): `Call F[6]` (`<char as PartialEq<char>>::ne`)
  - **Overflow check & arithmetic:** `stmt#178` (`src/lib.rs:65:20-65:30`): `Call F[7]` (`core::intrinsics::add_with_overflow::<usize>`)
  - **Panic site:** `stmt#186` (`src/lib.rs:65:20-65:30`): `Assert` (`check_kind = Overflow`, `expected = false` on `(usize, bool).1`) whose failure `call` targets `F[8]` (`panic_const_add_overflow`).

No `Call`, `Assert`, `Abort`, or `UnwindTerminate` statement references `F[4]` (`panic_in_cleanup`).

## Comparison with #430 Observation ("five opaque functions and one intrinsic")

| Configuration | Structured Bodies | Opaque Declared | Opaque Referenced | Opaque Unreferenced | Intrinsics |
| --- | --- | --- | --- | --- | --- |
| Epic #430 observation | — | `5` (reported) | — | — | `1` |
| **Pinned (`--mono`, `overflow-checks=yes`)** | `2` | **`6`** | **`5`** | `1` (`panic_in_cleanup`) | **`1`** (`add_with_overflow`) |
| Unpinned dev default (no `RUSTFLAGS`) | `2` | `6` | `5` | `1` (`panic_in_cleanup`) | `1` (`add_with_overflow`) |
| `--mono`, `overflow-checks=no` | `2` | `5` | `4` | `1` (`panic_in_cleanup`) | `0` |

**Why the discrepancy (6 declared opaque vs 5 reported in #430):**
Under Charon `0.1.343` + `rustc nightly-2026-11-25` with `--mono` and overflow checks enabled (the Rust dev-profile default), the call graph references **exactly 5 opaque functions** (`chars`, `into_iter`, `next`, `ne`, and `panic_const_add_overflow` inside `Assert.call`) and **1 intrinsic** (`add_with_overflow::<usize>`). The 6th `Opaque` entry in `fun_decls` is `F[4]` (`core::panicking::panic_in_cleanup`, `lang_item = PanicInCleanup`), which is emitted by Charon with **0 `Call`, `Assert`, or `UnwindTerminate` references** in `hamming` or `generic_hamming`.

Passing `--reconstruct-panic-calls`, `--reconstruct-fallible-operations`, or `--reconstruct-asserts` does not change these counts (`2` bodies, `6` opaque, `1` intrinsic). Turning off overflow checks (`-C overflow-checks=no`) drops both `add_with_overflow` (intrinsic) and `panic_const_add_overflow` (opaque), replacing the increment with wrapping `BinaryOp::Add(Wrap)` (`2` bodies, `5` opaque total, `0` intrinsics).

## Unspecialized Generic Contrast (without `--mono`)

| Metric | Specialized (`--mono`) | Unspecialized (no `--mono`) |
| --- | --- | --- |
| Raw LLBC JSON bytes | `235,660` | `769,441` |
| Normalized LLBC JSON bytes | `195,835` (committed) | `729,616` (omitted, > 256 KiB) |
| `files` | `15` | `54` |
| `type_decls` (`Ok` / `Err` / total) | `9 / 4 / 13` | `39 / 9 / 48` |
| `fun_decls` (`Ok` / `Err` / total) | `9 / 0 / 9` | `15 / 107 / 122` |
| `fun_decls` body kinds (`Structured` / `Opaque` / `Intrinsic`) | `2 / 6 / 1` | `2 / 12 / 1` |
| `trait_decls` (`Ok`) | `8` | `27` |
| `trait_impls` (`Ok`) | `11` | `12` |
| `generic_hamming` generics | `R=0, T=0, C=0, Tr=0` | `R=0, T=4, C=0, Tr=7` |
| `into_iter` / `next` / `ne` call targets | Concrete `Regular::Fun` (`F[3]`, `F[5]`, `F[6]`) | Unresolved `Trait::Clause` / `Trait::ParentClause` |
| Unresolved generics exposed as concrete API | **No (`false`)** | **No (`false`)** |

In the unspecialized extraction, `strsim::generic_hamming` remains polymorphic over `Iter1, Iter2, Elem1, Elem2` with 7 trait clauses, pulling in 30 additional `core::iter::adapters::*` type declarations and 6 additional opaque declarations (`PartialEq::ne`, `Option::<DropGlue>`, and `clone` impls). Its `into_iter`, `next`, and `ne` call sites remain unresolved trait-clause calls. Both `specialized.inventory.json` and `unspecialized.inventory.json` confirm that no unresolved generic item is exposed as a concrete API.

## Regeneration & Verification

From the repository root:

```sh
# Regenerate specialized.llbc.json and both provenance records (fetches and
# SHA-256-verifies strsim 0.11.1 from crates.io):
fsh fixtures/charon/hamming/regenerate.fab

# Or reuse an already-extracted strsim 0.11.1 directory and optionally write
# the unspecialized normalized LLBC to a temp path for inspection:
fsh fixtures/charon/hamming/regenerate.fab \
  --crate-dir /path/to/strsim-0.11.1 \
  --out-unspecialized-llbc /tmp/hamming.unspecialized.llbc.json

# Verify the frozen fixture, inventories, provenance, stripping, and redaction:
faber check --lower fixtures/charon/hamming/regenerate.fab
faber check --lower fixtures/charon/hamming/verify_hamming_fixture.fab
faber format --check fixtures/charon/hamming
fsh fixtures/charon/hamming/verify_hamming_fixture.fab
```
