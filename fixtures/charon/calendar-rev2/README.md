# Charon Calendar Revision-2 Fixture (`time-core 0.1.8`, Issue #469)

Pinned second public upstream revision of `time-core` for repeatable two-revision
comparison against [`../calendar/`](../calendar/) (`time-core 0.1.9`), extracted
with the same `#434` recipe (`fixtures/charon/src/extract.fab`) and Charon
`0.1.343`.

## Source & Pinned Reference

- **Crate:** `time-core 0.1.8` (crates.io, `https://github.com/time-rs/time`, published `2026-01-24`)
- **Upstream git commit:** `14da652cc731cbe86afbc5b99442f3a0cd747e60` (`path_in_vcs: "time-core"`)
- **Tarball SHA-256:** `7694e1cfe791f8d31026952abf09c69ca6f6fa4e1a1229e18988f06a04a12dca`
- **License / attribution:** `MIT OR Apache-2.0` (`Copyright (c) Jacob Pratt et al.`), plus Rust `core` helpers (`MIT OR Apache-2.0`, `The Rust Project Developers`). See [`NOTICE`](NOTICE).
- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`)
- **Rust toolchain:** `nightly-2026-11-25`
- **Target / checks:** `aarch64-apple-darwin` (64-bit pointer width), `overflow_checks = true` (`-C overflow-checks=yes`), `--mir elaborated`

## Relationship to Revision 1 (`time-core 0.1.9`)

Both revisions select the exact same API (`time_core::util::days_in_year` and
`time_core::util::is_leap_year`) with `--include core::num::_::wrapping_mul` and
`--include core::num::_::unsigned_abs`.

| Field | `time-core 0.1.9` (`../calendar/`) | `time-core 0.1.8` (this dir) |
| --- | --- | --- |
| `source.source_id` | `time_core@0.1.9` | `time_core@0.1.8` |
| `source.crate_manifest_sha256` | `e4fcb894…` | `d3aa5f1f…` |
| `source.crate_source_sha256` | `60798267…` | `e318c8b4…` |
| `dependency_lock.sha256` | `05e04805…` | `4c5d778c…` |
| `upstream_notice.notice_sha256` | `207b1013…` | `3dfa7fd7…` |
| `artifacts.replay_llbc_sha256` | `8b64fcc2…` | `8b64fcc2…` |
| `artifacts.raw_llbc_bytes` | `74,099` | `74,102` |

Between `0.1.8` and `0.1.9`, upstream changed crate metadata, `Cargo.lock`,
`src/lib.rs`, and replaced `src/convert.rs` with `src/unit.rs`; `src/util.rs`
remained identical, so the normalized replay LLBC digest matches while crate
provenance, source digests, and `NOTICE` differ.

Older public releases were also evaluated with the current `charon-import`
subset and documented as follow-ups:

- `time-core 0.1.2`: tarball lacks `Cargo.lock` required by `extract.fab`
  (uses `year % 4 == 0 && (year % 25 != 0 || year % 16 == 0)`).
- `time-core 0.1.3`–`0.1.6`: uses `%` (`panic_const_rem_by_zero` /
  `panic_const_rem_overflow`), rejected by `admit.fab` as opaque foreign calls.
- `time-core 0.1.7`: uses `const CEN_MUL / CEN_CUTOFF / CEN_BIAS` with
  `u32::wrapping_add` / `u32::wrapping_mul`, rejected by `admit.fab` because of
  unimplemented `Read` operands and `global_decls` references (even with
  `--consts values`).

## Artifacts (All < 256 KiB)

| File | Bytes | Role |
| --- | ---: | --- |
| `expanded.llbc.json` | 67,558 | Normalized replay LLBC (same recipe as `../calendar/expanded.llbc.json`) |
| `expanded.provenance.json` | 3,097 | `schema_version = "1"` provenance record for `time_core@0.1.8` |
| `NOTICE` | 2,433 | Upstream `time-core 0.1.8` and Rust `core` license/attribution notices |
| `README.md` | this file | Revision-2 metadata and relationship to `time-core 0.1.9` |
