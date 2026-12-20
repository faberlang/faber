# Charon Collections Fixture (Issue #663)

Pinned Charon `0.1.343` (`--mono`) structured LLBC JSON fixture exercising
core emitter container operations across `String`, `&str`, `Vec<T>`, `&[T]`,
`BTreeMap<String, i64>`, `HashMap<String, i64>`, `BTreeSet<String>`,
`HashSet<String>`, and `Box<i64>`.

## Artifacts

| File | Description |
| --- | --- |
| `Cargo.toml` | Zero-dependency offline Rust fixture crate (`charon_collections_fixture`) |
| `Cargo.lock` | Pinned Cargo lockfile |
| `src/lib.rs` | Compact Rust functions invoking every reviewed container operation |
| `collections.llbc.json` | Normalized, source-stripped, path-redacted, key-sorted compact LLBC JSON (`235,253` bytes, `< 256 KiB`) |
| `provenance.json` | Schema v1 provenance record including raw/replay SHA-256 digests and replay projection notes |

## Covered Foreign Operations (48 total)

- **`String` / `&str` (12):** `String::new`, `push`, `push_str`, `len`,
  `is_empty`, `as_str`, `str::starts_with`, `ends_with`, `contains`, `replace`,
  `trim`, `split`
- **`Vec<i64>` / `&[T]` (11):** `Vec::new`, `push`, `pop`, `extend`, `len`,
  `is_empty`, `deref`, `index` (checked trap on out-of-bounds), `slice::get`,
  `contains`, `join`
- **`BTreeMap<String, i64>` (7):** `new`, `insert`, `contains_key`, `get`,
  `keys` (deterministic sorted order), `remove`, `len`
- **`HashMap<String, i64>` (6):** `new`, `insert`, `contains_key`, `get`,
  `remove`, `len` (no nondeterministic `iter` / `keys`)
- **`BTreeSet<String>` (6):** `new`, `insert`, `contains`, `iter`
  (deterministic sorted order), `remove`, `len`
- **`HashSet<String>` (5):** `new`, `insert`, `contains`, `remove`, `len` (no
  nondeterministic `iter`)
- **`Box<i64>` (1):** `Box::new` (Rust lowers `*b` deref directly as a
  projection; `box_deref` is also cataloged and emitted in the adapter module)

## Pinned Extraction Settings

- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`)
- **Rust toolchain:** `nightly-2026-11-25`
- **Flags:** `charon cargo --sysroot default --no-doc-comments --no-dedup-serialized-ast --mir elaborated --no-code-duplication --erase-body-lifetimes --remove-unused-clauses --mono --hide-allocator --hide-marker-traits --opaque alloc::_ --opaque std::_ --opaque core::_ --format json -- --locked --offline`
- **RUSTFLAGS:** `-C overflow-checks=yes`
- **Target:** `aarch64-apple-darwin` (64-bit pointer width)

## Replay Projection & Hygiene

To keep all 64 `fun_decls`, 20 `type_decls`, and every foreign collection
signature intact in a single replay file under the `256 KiB` tracked-file limit:

- Strips `translated.files[].contents`, `item_meta.source_text`, `comments`,
  `comments_before`, and `DocComment` attributes, and redacts all local path
  prefixes (`<crate-root>`, `<sysroot>`, `<temp-dir>`, `<home>`, `<home-root>`).
- Clears the unused `translated.short_names` cache (`[]`).
- Collapses the 8 local crate wrapper `body.Structured` entries
  (`[0, 1, 2, 3, 4, 5, 6, 58]`) to `"Opaque"` while keeping every `signature`,
  `item_meta`, `generics`, and foreign declaration verbatim.
- Zero private home-directory paths appear in any tracked file.
