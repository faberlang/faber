# Charon Globals & Lookup Table Fixture (Issue #660)

Pinned Charon `0.1.343` (`--mono`) structured LLBC JSON fixture exercising
immutable `global_decls` (scalars, `&'static str`, fixed-size arrays, and
concrete struct lookup tables), `Read` and `Global` operands, checked lookup
functions, and fail-closed negative controls.

## Artifacts

| File | Description |
| --- | --- |
| `Cargo.toml` | Zero-dependency offline Rust fixture crate (`charon_globals_fixture`) |
| `Cargo.lock` | Pinned Cargo lockfile |
| `src/lib.rs` | Minimal Rust source with constants, statics, lookup tables, consumers, and negative controls |
| `globals.llbc.json` | Normalized, source-stripped, path-redacted, key-sorted compact LLBC JSON (`256,813` bytes) |
| `provenance.json` | Schema v1 provenance record with raw and normalized SHA-256 digests |

## Fixture Items

### Positive immutable globals

- **Scalars:** `CEN_MUL: u32`, `DAYS_IN_400_YEARS: i32`, `MAX_TILES: u64`,
  `MIN_TEMP_C: i32`, `OFFSET_I64: i64`, `ENABLED: bool`, `SEPARATOR: char`
- **Strings (`&'static str`):** `PTX_HEADER` (LF escape), `UNICODE_LABEL`
  (Unicode `é`/`→`, tab, escaped quotes)
- **Fixed-size arrays:** `OPCODE_WIDTHS: [u32; 6]`, `KEYWORDS: [&str; 4]`
- **Concrete struct table:** `OpInfo { code: u32, name: &'static str }`,
  `OPS: [OpInfo; 3]`
- **Promoted constants:** Charon `0.1.343` emits `AnonConst` (`PromotedConst`)
  entries with direct `value.Untagged.kind.Str` payloads referenced by `&str`
  initializers.

### Consumer functions

- `calendar_century_year(year: i32) -> i32` — `time-core`-style constant
  arithmetic reading `CEN_MUL` (`Read` operand on `Global`), `DAYS_IN_400_YEARS`,
  and `MIN_TEMP_C`.
- `opcode_width(idx: usize) -> u32` — bounds-checked indexing into `OPCODE_WIDTHS`.
- `op_code_at(idx: usize) -> u32` — bounds-checked field lookup into `OPS`.

### Negative controls

- `pub static mut COUNTER: u32 = 0` (`mutable_static`)
- `pub static ATOMIC_FLAG: AtomicU32 = AtomicU32::new(1)` (`interior_mutable_global`)
- `extern "C" { pub static EXT_VAL: u32; }` (`opaque_external_global`)

## Pinned Extraction Settings

- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`)
- **Rust toolchain:** `nightly-2026-11-25`
- **Flags:** `charon cargo --sysroot default --no-dedup-serialized-ast --no-doc-comments --mir elaborated --mono --format json -- --locked --offline`
- **RUSTFLAGS:** `-C overflow-checks=yes`
- **Target:** `aarch64-apple-darwin` (64-bit pointer width)

## Hygiene

- Strips `translated.files[].contents`, `item_meta.source_text`, `comments`,
  `comments_before`, and `DocComment` attributes, and redacts all local
  filesystem prefixes.
- Zero private home-directory paths appear in any tracked file.
- Every tracked file is strictly under `256 KiB`.
