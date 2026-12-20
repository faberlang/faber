# Charon `core::fmt` / `write!` / `format!` Fixture (Issue #667)

Pinned Charon `0.1.343` (`--mono`) structured LLBC JSON fixture exercising
Rust `format!`, `write!`, and `writeln!` expansions (using `core::fmt::Write`)
on an emitter-style Rust crate.

## Artifacts

| File | Description |
| --- | --- |
| `Cargo.toml` | Zero-dependency offline Rust fixture crate (`charon_fmt_write_fixture`) |
| `Cargo.lock` | Pinned Cargo lockfile |
| `src/lib.rs` | Compact Rust functions covering Display, Debug, hex/zero-pad, escaped braces, multi-line PTX output, evaluation order, and negative controls |
| `fmt_write.llbc.json` | Normalized, source-stripped, path-redacted, key-sorted compact LLBC JSON (`246,096` bytes, `< 256 KiB`) with **all 12 local Structured bodies preserved intact** |
| `provenance.json` | Schema v1 provenance record including raw/replay SHA-256 digests and replay projection notes |

## Covered Functions (12 total)

- **Positive controls (9):**
  - `fmt_mov(reg: u32, imm: i64) -> String` — `format!("mov.u32 %r{}, {};", reg, imm)`
  - `fmt_display_types(s: &str, own: &String, b: bool, c: char) -> String` — Display on `&str`, `&String`, `bool`, `char`
  - `write_hex_padded(buf: &mut String, val: u32)` — `write!(buf, "0x{:08x}", val)`
  - `writeln_hex_braces(buf: &mut String, hi: u32, lo: u32)` — `writeln!(buf, "0x{:X} ({:04x}) {{braces}}", hi, lo)`
  - `fmt_hex_variants(v: u32, n: u32) -> String` — `format!("{:x} {:04X} {:04}", v, v, n)`
  - `fmt_debug_values(name: &str, own: &String, num: i64, flag: bool, ch: char) -> String` — Debug formatting `{:?}` on strings and primitives
  - `emit_ptx_snippet(buf: &mut String, label: &str, reg: u32, imm: u32)` — chained `format!` + `writeln!` + `write!` + `from_str` emitting multi-line PTX-style output
  - `next_with_log(log: &mut String, val: u32) -> u32` — side-effecting helper appending `"[{}]"` via `write!`
  - `fmt_eval_order(log: &mut String, a: u32, b: u32) -> String` — preserves exact left-to-right argument evaluation order across `format!`
- **Negative controls (3):**
  - `bad_custom_display(item: &CustomThing) -> String` — custom `impl fmt::Display` (`unsupported_custom_formatter`)
  - `bad_format_spec_center(s: &str) -> String` — center alignment `{:^10}` (`unsupported_format_spec`)
  - `bad_format_spec_prec(x: f64) -> String` — float precision `{:.3}` (`unsupported_format_spec`)

## Pinned Extraction Settings

- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`)
- **Rust toolchain:** `nightly-2026-11-25`
- **Flags:** `charon cargo --sysroot default --no-doc-comments --mir elaborated --no-code-duplication --erase-body-lifetimes --remove-unused-clauses --mono --hide-allocator --hide-marker-traits --opaque alloc::_ --opaque std::_ --opaque core::_ --format json -- --locked --offline`
- **RUSTFLAGS:** `-C overflow-checks=yes`
- **Target:** `aarch64-apple-darwin` (64-bit pointer width)

## Hygiene

- Uses Charon's deduplicated AST serialization (`Value`/`Deduplicated`) so all 12 local Structured bodies, `type_decls`, `trait_impls`, and `global_decls` fit inside a single file under `256 KiB`.
- Strips `translated.files[].contents`, `item_meta.source_text`, `comments`, `comments_before`, `DocComment` attributes, `generated_from_span`, `on_unwind`, statement-level spans (preserving `item_meta.span`), `StorageLive`/`StorageDead` markers, and clears `translated.short_names`.
- Redacts all local paths (`<crate-root>`, `<sysroot>`, `<temp-dir>`, `<home>`, `<home-root>`); zero private home-directory paths appear in any tracked file.
