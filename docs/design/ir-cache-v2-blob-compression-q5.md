# IR Cache v2 Blob Compression & Envelope (Q5)

Status: Implemented (`#732`, parent epic `#727`)

## Summary

IR cache `v2` (`target/faber/ir/v2/blobs/` and `target/faber/ir/v2/outputs/blobs/`) wraps every content-addressed blob in a versioned 24-byte `FBRB` envelope storing either raw canonical bytes (`BlobCodec::Raw`) or a single-frame **Zstd level 1** payload (`BlobCodec::Zstd`). Logical `PayloadDigest` (`sha256`, `byte_len`, `encoding`) remains strictly over **canonical uncompressed bytes**, keeping manifests, keys, and deduplication codec-independent.

Legacy `v1` stores (`BlobStore::new`) remain uncompressed and byte-for-byte compatible.

## Rust Crate Codec Benchmark

Measured on macOS arm64 (`--release`, median of 11 passes after 1 warm-up + byte-for-byte decode verification; 51 passes for small records and `.wasm`; 5 passes for the 10-edit loop) against real artifacts generated from the `m8` diamond fixtures (`2:2:16` and `2:2:128`):

| Fixture | Codec | Raw bytes | Stored bytes | Ratio | Encode ms | Decode ms | RSS delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m8` pretty HIR (9 blobs) | `zstd-1` | 2,050,306 | 158,192 | **13.0×** | 0.97 | 0.46 | 0.31 MiB |
| `m8` pretty HIR (9 blobs) | `lz4_flex` | 2,050,306 | 288,411 | 7.1× | 0.89 | 0.30 | 0.12 MiB |
| `m8` pretty HIR (9 blobs) | `flate2` (`zlib-rs`, L1) | 2,050,306 | 258,931 | 7.9× | 1.67 | 0.82 | 0.08 MiB |
| `m8` compact HIR (9 blobs) | `zstd-1` | 597,120 | 87,018 | **6.9×** | 0.36 | 0.16 | 0.00 MiB |
| `m8` compact HIR (9 blobs) | `lz4_flex` | 597,120 | 160,162 | 3.7× | 0.37 | 0.10 | 0.02 MiB |
| `m8` compact HIR (9 blobs) | `flate2` (`zlib-rs`, L1) | 597,120 | 153,113 | 3.9× | 0.78 | 0.41 | 0.42 MiB |
| `m8-b128` pretty HIR (9 blobs) | `zstd-1` | 5,376,577 | 294,145 | **18.3×** | 2.18 | 0.81 | 0.75 MiB |
| `m8-b128` pretty HIR (9 blobs) | `lz4_flex` | 5,376,577 | 699,659 | 7.7× | 2.15 | 0.82 | 0.02 MiB |
| `m8-b128` pretty HIR (9 blobs) | `flate2` (`zlib-rs`, L1) | 5,376,577 | 604,868 | 8.9× | 3.98 | 1.81 | 0.00 MiB |
| `m8-b128` compact HIR (9 blobs) | `zstd-1` | 1,608,979 | 196,437 | **8.2×** | 1.04 | 0.46 | 0.00 MiB |
| `m8-b128` compact HIR (9 blobs) | `lz4_flex` | 1,608,979 | 368,406 | 4.4× | 1.05 | 0.22 | 0.00 MiB |
| `m8-b128` compact HIR (9 blobs) | `flate2` (`zlib-rs`, L1) | 1,608,979 | 338,316 | 4.8× | 1.83 | 1.02 | 0.00 MiB |
| manifests + head (3 JSON) | `zstd-1` | 25,761 | 2,899 | **8.9×** | 0.02 | 0.01 | 0.03 MiB |
| manifests + head (3 JSON) | `lz4_flex` | 25,761 | 4,255 | 6.1× | 0.01 | 0.00 | 0.03 MiB |
| manifests + head (3 JSON) | `flate2` (`zlib-rs`, L1) | 25,761 | 4,024 | 6.4× | 0.03 | 0.01 | 0.03 MiB |
| `consumer.wasm` (1 binary) | `zstd-1` | 20,845 | 2,750 | **7.6×** | 0.01 | 0.01 | 0.00 MiB |
| `consumer.wasm` (1 binary) | `lz4_flex` | 20,845 | 3,947 | 5.3× | 0.01 | 0.00 | 0.02 MiB |
| `consumer.wasm` (1 binary) | `flate2` (`zlib-rs`, L1) | 20,845 | 3,425 | 6.1× | 0.02 | 0.01 | 0.02 MiB |
| 10-edit loop (largest leaf blob) | `zstd-1` | 12,280,140 | 735,621 | **16.7×** | 4.77 | 1.78 | 0.00 MiB |
| 10-edit loop (largest leaf blob) | `lz4_flex` | 12,280,140 | 1,386,040 | 8.9× | 3.81 | 1.03 | 0.00 MiB |
| 10-edit loop (largest leaf blob) | `flate2` (`zlib-rs`, L1) | 12,280,140 | 1,283,270 | 9.6× | 7.55 | 3.98 | 0.00 MiB |

Note: compact HIR fixtures were derived from the real pretty-printed `+++ sexp hir` check blobs by collapsing non-string S-expression whitespace and indentation.

### Standalone Release Build Cost & Binary Size Delta

Measured on clean offline `--release` builds (`strip = true`) of a minimal single-function binary:

| Dependency | Clean release build | Stripped binary bytes | Delta vs `none` |
| --- | ---: | ---: | ---: |
| `none` | 0.24 s | 343,344 | +0 |
| `lz4_flex = "0.11"` | 0.54 s | 359,968 | +16,624 |
| `flate2 = "1.1.10"` (`rust_backend` / `miniz_oxide`) | 1.01 s | 377,568 | +34,224 |
| `flate2 = "1.1.10"` (`zlib-rs`) | 1.55 s | 427,136 | +83,792 |
| `zstd = "0.13"` (`default-features = false`) | 3.14 s | 757,536 | +414,192 |

### Codec Decision: Zstd Level 1 (`default-features = false`)

- **Smallest disk footprint on every fixture:** 1.8×–2.4× smaller than `lz4_flex` and 1.6×–2.1× smaller than `flate2` (`zlib-rs` level 1), achieving **13.0×–18.3×** on pretty HIR, **6.9×–8.2×** on compact HIR (the only tested codec exceeding 5× on compact HIR), **8.9×** on manifests, **7.6×** on `.wasm`, and **16.7×** across the 10-edit loop.
- **Comparable speed:** encodes within ~10% of `lz4_flex` on pretty/compact HIR and ~1.7×–1.8× faster than `flate2` (`zlib-rs` level 1); decodes under 1 ms for the entire `m8-b128` fixture set.
- **No new toolchain risk:** the workspace lockfile already builds C dependencies (`cc`, `find-msvc-tools`, `pkg-config`, `libsqlite3-sys`, `ring`) across all three release targets (`x86_64-unknown-linux-gnu`, `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`). Disabling default features on `zstd` drops `legacy`, `arrays`, and `zdict_builder`.

## Live End-to-End Verification

Running `FABER_IR_CACHE=1 faber check` on the `m8-x2-b128` diamond fixture writes `10` v2 blobs (`zstd=10`, `raw=0`) under `target/faber/ir/v2/blobs/`:

- Logical uncompressed payload bytes: `5,376,722`
- On-disk v2 envelope bytes: `294,418`
- Effective on-disk compression ratio: **18.26×** (every file validated for `FBRB` magic, version `1`, flags `0`, and exact `24 + stored_payload_len == file_len`)

## v2 Blob Envelope Format (`FBRB` v1)

Implemented in `crates/radix-program/src/ir_cache/blob_envelope.rs` (publicly re-exported from `radix::program::ir_cache`):

| Offset | Size | Field | Value / Semantics |
| --- | --- | --- | --- |
| `0..4` | 4 | `magic` | `b"FBRB"` |
| `4..6` | 2 | `version` | `1_u16` (little-endian) |
| `6` | 1 | `codec` | `0` = `Raw`, `1` = `Zstd` |
| `7` | 1 | `flags` | `0` (reserved; non-zero fails closed) |
| `8..16` | 8 | `uncompressed_len` | `u64` LE logical canonical byte length |
| `16..24` | 8 | `stored_payload_len` | `u64` LE exact byte length of the following payload |
| `24..` | `stored_payload_len` | `payload` | Canonical raw bytes or single-frame Zstd payload |

### Safety & Verification Invariants

- **Raw passthrough fallback:** payloads smaller than `64` bytes or where Zstd level 1 output is not strictly smaller than raw are stored as `BlobCodec::Raw` with `stored_payload_len == uncompressed_len`.
- **Pre-allocation bounds:** readers check both `on_disk_len <= max_stored_bytes` (default `256 MiB + 24`) and `header.uncompressed_len <= max_uncompressed_bytes` (default `256 MiB`), plus exact `header.uncompressed_len == expected.byte_len` and `on_disk_len == 24 + header.stored_payload_len`, *before* allocating any decode buffer.
- **Strict single-frame EOF:** decompression streams via `zstd::stream::raw::Decoder` with `WindowLogMax(27)` (128 MiB), rejecting truncated headers/payloads, trailing garbage bytes, concatenated frames, non-progress loops, and decoded length mismatches.
- **Logical integrity:** `BlobStore::verify_blob` hashes the decoded stream directly into `handroll::Sha256` without buffering the whole uncompressed payload; `BlobStore::read_verified` returns `BlobReadOutcome::Hit` only after header, bounds, framing, decoded length, and SHA-256 all pass.
- **Doctor inspection helper:** `inspect_v2_envelope_file(&Path)` validates header fields and file-length consistency without decompressing, ready for `faber cache doctor` (`#733`).
- **Budget accounting:** `v2/outputs/blobs/` pre-encodes envelopes via `encode_v2_envelope` and reserves exact on-disk stored bytes in `V2Store::reserve_budget`, publishing via `BlobStore::publish_prepared_v2` without double compression. `store_v2_budget.rs` decodes `record_blob_digest` envelopes when tracing output-index references during GC.

### Upgrade Invalidation (Legacy Raw `v2/outputs/blobs`)

Switching `target/faber/ir/v2/outputs/blobs/` from uncompressed `BlobStore::new` storage to `FBRB` envelopes (`BlobStore::new_v2`) intentionally omits a mixed-format read fallback:

- **Miss and recompute:** pre-existing raw `v2/outputs/blobs` entries and their `outputs/index` records fail closed on read (`InvalidEnvelope`) and self-heal on recompute. Garbage collection (`store_v2_budget::collect_output_index_references`) stays envelope-decode-only so untraced legacy digests remain GC-evictable.
- **Benign staleness in `faber cache doctor`:** intact non-`FBRB` files under `v2/outputs/blobs/` whose SHA-256 matches their digest filename, along with `v2/outputs/index/` entries referencing only intact raw/v2 blobs, are reported as aggregated `info` findings with a `faber cache clean` hint rather than `error`s. Truncated `FBRB` envelopes, digest-mismatched or garbage non-`FBRB` files, and non-output `v2/blobs/` entries remain `error`s.
- **Cleanup:** run `faber cache clean` to remove stale pre-upgrade raw output caches.
