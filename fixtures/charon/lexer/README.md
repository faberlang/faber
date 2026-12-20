# Charon Lexer Predicate Fixture (Issue #452)

Pinned Charon `0.1.343` structured LLBC JSON fixture extracting only
`radix_lexer::scan::is_trojan_bidi_control` from `crates/radix-lexer/src/scan.rs`
at a recorded repository revision, without modifying the production lexer.

## Artifacts

| File | Description |
| --- | --- |
| `bidi.llbc.json` | Normalized, source-stripped, path-redacted, ASCII-escaped key-sorted compact LLBC JSON (`33,865` bytes) |
| `provenance.json` | Schema v1 provenance record including `source.git_revision`, `source.source_file`, `source.source_lines`, crate/lock/file SHA-256 digests, and raw/replay LLBC digests |

## Pinned Source

- **Item:** `radix_lexer::scan::is_trojan_bidi_control` (`pub const fn is_trojan_bidi_control(c: char) -> bool`)
- **File:** `crates/radix-lexer/src/scan.rs` lines `1801-1803`
- **Git revision:** `5bf66cef4717f8801ed5a31db1fd7c8fba1fa5ae`
- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`)
- **Rust toolchain:** `nightly-2026-11-25`
- **Accepted Unicode scalars (9):** `U+202A..=U+202E` (LRE, RLE, PDF, LRO, RLO) and `U+2066..=U+2069` (LRI, RLI, FSI, PDI)

## Safety & Hygiene Notes

- `bidi.llbc.json` is serialized with ASCII escaping so the four Trojan Source
  bidirectional control constants appear as `\u202a`, `\u202e`, `\u2066`, and
  `\u2069` rather than raw invisible control characters in the tracked file.
- `translated.files[].contents` and `item_meta.source_text` are stripped to
  `null`, comment arrays are emptied, doc-comment attributes are dropped, and
  no local machine paths are embedded.
- Both tracked files remain well below the `256 KiB` repository limit.
- Because `crates/radix-lexer` is a workspace member sharing the root
  `Cargo.lock`, `provenance.json` records the workspace `Cargo.lock` SHA-256
  alongside `crates/radix-lexer/Cargo.toml`, `src/*.rs`, and `src/scan.rs`
  digests.

## Regeneration Command

From the repository root (`crates/radix-lexer`):

```sh
charon cargo \
  --sysroot default \
  --no-dedup-serialized-ast \
  --no-doc-comments \
  --mir elaborated \
  --format json \
  --start-from radix_lexer::scan::is_trojan_bidi_control \
  --dest-file <temp-dir>/raw.llbc.json \
  -- --locked --offline --lib
```

Then normalize (stripping `translated.files[].contents`, `item_meta.source_text`,
comments, and doc attributes; redacting local path prefixes; sorting keys; and
ASCII-escaping control characters) into `fixtures/charon/lexer/bidi.llbc.json`
and update `fixtures/charon/lexer/provenance.json`.
