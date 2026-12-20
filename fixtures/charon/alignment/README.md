# Charon Alignment Fixture (`charon_alignment_fixture`)

Minimal, zero-dependency, offline Rust crate for Issue #453 (Epic #430 Wave 8):
validating translated Mach-O alignment arithmetic (`align_up_u32` and
`align_up_u64`) inside a disposable copy of `emitters/isa`.

## Pinned Extraction Reference

- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`)
- **Rust toolchain:** `nightly-2026-11-25`
- **Flags:** `--sysroot default --no-dedup-serialized-ast --no-doc-comments --mir elaborated --format json`
- **Overflow checks:** `-C overflow-checks=yes` (`--overflow-checks on`)
- **Size:** `alignment.llbc.json` is `112,582` bytes (under the `256 KiB` limit).
- **Redaction:** zero local home paths, zero embedded Rust source text.

## Regeneration

Run from the repository root:

```sh
fsh fixtures/charon/src/extract.fab \
  --crate-dir fixtures/charon/alignment \
  --out-llbc fixtures/charon/alignment/alignment.llbc.json \
  --out-record fixtures/charon/alignment/provenance.json \
  --root charon_alignment_fixture::align_up_u32 \
  --root charon_alignment_fixture::align_up_u64 \
  --overflow-checks on \
  --mir elaborated \
  --notice-origin "First-party synthetic fixture in faberlang/faber (fixtures/charon/alignment); Apache-2.0 OR MIT"
```
