# Charon Extraction Recipe & Provenance Record (Issue #434)

This directory defines the pinned, pure-Faber extraction recipe and versioned
provenance record (`schema_version = "1"`) for Charon structured LLBC JSON
fixtures. It is an input contract independent of any importer implementation.

## Pinned Reference

- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)`
  - Release tag: `nightly-2026.12.19`
  - Release URL: `https://github.com/AeneasVerif/charon/releases/tag/nightly-2026.12.19`
- **Rust toolchain:** `nightly-2026-11-25`
- **Representation:** Structured JSON LLBC (`--format json`, `--mir elaborated`,
  `--sysroot default`, `--no-dedup-serialized-ast`, `--no-doc-comments`)
- **Size budget:** All tracked fixture artifacts must remain strictly under
  `256 KiB` (`262144` bytes, enforced by `./scripta/check-tracked-file-size`).

## Pure-Faber Tooling

| File | Purpose |
| --- | --- |
| `faber.toml` | Standalone Faber package (`charon-fixtures`, `edition = "balbus"`, `locale = "en"`) |
| `src/extract.fab` | Runs `charon cargo` with explicit flags, normalizes output, hashes inputs/artifacts, writes replay LLBC and companion record |
| `src/normalize.fab` | Strips embedded source/comments/doc attributes and redacts local paths; writes canonical sorted-key compact JSON |
| `src/provenance.fab` | Pure-Faber SHA-256 helpers (`norma:crypto` + `norma:encoding`), pointer-width inference, and `schema_version = "1"` record builder |
| `tests/verify_provenance.fab` | End-to-end reproducibility, stripping, redaction, size, overflow-check, and target/pointer-width sensitivity checks |

## Scalar Fixture

`scalar/` is a tiny, zero-dependency, offline Rust crate (`charon_scalar_fixture`)
with two scalar functions (`add_pair` and `clamp_u8`), its pinned `Cargo.lock`,
and explicit `NOTICE` metadata:

- `scalar/scalar.llbc.json` — normalized, source-stripped, path-redacted replay copy (`67,375` bytes)
- `scalar/scalar.provenance.json` — companion `schema_version = "1"` provenance record

## Digest Semantics (Which Digest Covers Which Bytes)

| Field | Bytes Covered | Deterministic Across Directories? |
| --- | --- | --- |
| `source.crate_manifest_sha256` | Exact bytes of `Cargo.toml` | Yes |
| `source.crate_source_sha256` | SHA-256 of sorted `<rel_path>\t<sha256(file)>\n` entries under `src/` (`.rs` files) | Yes |
| `dependency_lock.sha256` | Exact bytes of `Cargo.lock` | Yes |
| `upstream_notice.notice_sha256` | Exact bytes of `NOTICE` (or `null` if absent) | Yes |
| `artifacts.raw_llbc_sha256` | Exact raw bytes written by `charon cargo --dest-file` **before** normalization | Not guaranteed (may contain local paths or embedded source) |
| `artifacts.raw_llbc_bytes` | Byte length of the raw pre-normalization Charon output | Not guaranteed |
| `artifacts.replay_llbc_sha256` | Exact bytes of normalized, source-stripped, path-redacted, sorted-key compact JSON written to `--out-llbc` | **Yes** |
| `artifacts.replay_llbc_bytes` | Byte length of the normalized replay JSON file (no trailing newline) | **Yes** |

## Replay Normalization

`src/normalize.fab` applies these transformations to Charon's raw JSON before
computing `artifacts.replay_llbc_sha256`:

1. Sets `translated.files[].contents` to `null` (strips embedded Rust source files).
2. Sets every `item_meta.source_text` to `null` (strips per-item Rust snippets).
3. Replaces every `comments` and `comments_before` array with `[]`.
4. Drops `DocComment` / `doc_comment` entries from `attr_info.attributes`.
5. Replaces absolute local path prefixes matching the crate directory, sysroot,
   temp directory, home directory, and home parent directory with portable
   placeholders (`<crate-root>`, `<sysroot>`, `<temp-dir>`, `<home>`,
   `<home-root>`).
6. Verifies `translated.fun_decls` is non-empty so typed LLBC bodies remain intact.
7. Serializes with `norma:json.stringify` (canonical sorted object keys, compact
   whitespace, UTF-8, no trailing newline).

## Regeneration & Verification

Run from the repository root:

```sh
fsh fixtures/charon/src/extract.fab \
  --crate-dir fixtures/charon/scalar \
  --out-llbc fixtures/charon/scalar/scalar.llbc.json \
  --out-record fixtures/charon/scalar/scalar.provenance.json \
  --root charon_scalar_fixture::add_pair \
  --root charon_scalar_fixture::clamp_u8 \
  --overflow-checks on \
  --mir elaborated \
  --notice-origin "First-party synthetic fixture in faberlang/faber (fixtures/charon/scalar); Apache-2.0 OR MIT"
```

Verify package health, formatting, and end-to-end provenance invariants:

```sh
faber check --lower fixtures/charon
faber format --check fixtures/charon
fsh fixtures/charon/tests/verify_provenance.fab
```
