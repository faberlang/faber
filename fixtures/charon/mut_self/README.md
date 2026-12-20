# Charon `&self` / `&mut self` Emitter-State Fixture (Issue #661)

Pinned Charon `0.1.343` structured LLBC JSON fixture for exercising non-escaping
`&self` and `&mut self` method admission, disjoint `&mut` field reborrows, and
fail-closed refusal of overlapping mutable borrows, escaping mutable returns,
stored reference fields, and mutation before a trapping checked operation.

## Artifacts

| File | Description |
| --- | --- |
| `Cargo.toml` | Zero-dependency offline Rust fixture crate (`charon_mut_self_fixture`) |
| `Cargo.lock` | Pinned Cargo lockfile |
| `src/lib.rs` | Minimal Rust emitter-state crate with positive `run_emitter` root and negative controls (`escape_mut`, `Holder<'a>`, `use_holder`, `mutate_then_overflow`) |
| `mut_self.llbc.json` | Normalized, source-stripped, path-redacted, key-sorted compact LLBC JSON (`238,939` bytes) |
| `provenance.json` | Schema v1 provenance record for `mut_self.llbc.json` |

## Fixture Roots

- **Positive root (`charon_mut_self_fixture::run_emitter`):**
  - `SubCounters { ops: u32, labels: u32 }` and `EmitterState { indent: u32, emitted_lines: u32, acc: u64, sub: SubCounters }`
  - Read-only `&self` methods: `depth(&self) -> u32`, `summary(&self) -> u64`
  - Mutating `&mut self` methods: `indent(&mut self)`, `dedent(&mut self)`, `add_acc(&mut self, weight: u64)`, `emit_op(&mut self, weight: u64)`
  - Nested `&mut self` call (`self.add_acc(weight)`) and chained field reborrow (`&mut self.sub` -> `bump_sub(&mut self.sub, 1)`)
  - Driver `run_emitter(steps: u32, weight: u64) -> u64` creates `let mut st = EmitterState::new()`, invokes `&mut self` and `&self` methods inside and around a loop, and returns the final scalar summary.
- **Negative control roots (compiled with Charon in the same fixture):**
  - `charon_mut_self_fixture::escape_mut` — returns `&mut u32` derived from `s.indent` (`escaping_mut_return`)
  - `charon_mut_self_fixture::use_holder` — constructs `Holder<'a> { target: &'a mut u32 }` (`stored_reference_field`)
  - `charon_mut_self_fixture::mutate_then_overflow` — mutates `s.indent` before checked `x + 1` (`mutation_before_trapping_op`)
- **Note:** Overlapping `&mut` borrow (`two_mut_same(&mut x, &mut x)`) is rejected by `rustc`'s borrow checker, so it is tested via a synthetic LLBC JSON control in `tools/charon-import/tests/admit_mut_self_test.fab`.

## Pinned Extraction Settings

- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`)
- **Rust toolchain:** `nightly-2026-11-25`
- **Flags:** `charon cargo --sysroot default --no-dedup-serialized-ast --no-doc-comments --mir elaborated --format json --start-from charon_mut_self_fixture::run_emitter --start-from charon_mut_self_fixture::escape_mut --start-from charon_mut_self_fixture::use_holder --start-from charon_mut_self_fixture::mutate_then_overflow -- --locked --offline`
- **RUSTFLAGS:** `-C overflow-checks=yes`
- **Target:** `aarch64-apple-darwin` (64-bit pointer width)

## Hygiene

- Strips `translated.files[].contents`, `item_meta.source_text`, `comments`,
  `comments_before`, and `DocComment` attributes, and redacts local filesystem
  prefixes.
- Zero private home-directory paths appear in any tracked file.
- Every tracked file is strictly under `256 KiB`.
