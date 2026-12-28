# BFAB Layout Study H1: Binary HIR Layouts vs Compact Package Text

- **Tracking**: #350 (part of #309, root #297)
- **Status**: Empirical decision study (no compiler or plugin behavior changed)
- **Verdict**:
  - **CONDITIONAL GO** for **packed byte-backed varint tokens with per-document string tables** as an opt-in H2 prototype (strictly gated on real Rust + Faber/Wasm end-to-end speed and RSS benchmarks).
  - **STOP** for **fixed 4-byte (`u32`) and fixed 8-byte (`u64`) record layouts** (both inflate payloads **1.48–1.96×** above compact text).
  - **STOP** for **shared package-wide string tables** (save only **3.6%** of packed bytes on `m80` while breaking per-module cache independence and standalone signing).

---

## 1. Context & Objective

The #350 budget asks whether a binary HIR format (**BFAB**) merits implementation over the shipped `package_compact_hir` single-line S-expression baseline (#317). On `m80` (`38:5:535`, reduced local provider carriage), ~12.4 million nodes at 4 bytes each (~49.6 MB) already exceed a 47.5 MB (4× reduction from 190 MB pretty text) budget before adding child indices, string tables, or framing.

This study measures exact distributions, byte breakdowns, and direct byte-backed scan costs on real captured **reduced** HIR packages (`package_omit_local_providers: true`) across four diamond-scale profiles plus one real public multi-module package from `corpus/`.

---

## 2. Methodology & Environment

| Field | Value |
| --- | --- |
| Git revision | `59cda78a` |
| HIR schema version | `168` (`crates/radix-hir-fhir/src/artifact.rs`) |
| Compiler binary | `target/debug/faber` (`faber 1.40.0`, rebuilt with `cargo build --locked -p faber`) |
| Host | `arm64`, Apple M5 Max, 18 cores, 128 GiB RAM, Darwin 27.2.0 |
| Harness Python | Python `3.13.18` (stdlib only) |
| Transport mode | Reduced carriage only (`package_omit_local_providers: true`); full carriage strictly refused on `m36`/`m80` |
| Value model | Exact `crates/radix-sexp/src/sexp.rs` semantics (lists, bare symbols, bar-quoted symbols, escaped strings, exact `u64` `Uint`, exact `i128` `Int`, IEEE-754 bit-exact `f64`, `#true`/`#false`, `#t`/`#f`, `#nil`) |

### Reproduction Commands

```sh
# 1. Rebuild debug compiler if needed to pick up #317 compact printing (schema 168)
cargo build --locked -p faber

# 2. Unit tests (round-trip parity across all Sexp kinds + byte-exact formula checks)
python3 -B -m unittest -v emitters/wasm/tests/test_study_bfab_layouts.py

# 3. Full H1 study across m8, m12, m36, m80 + real public package
python3 -B emitters/wasm/tests/study_bfab_layouts.py \
  --profiles m8,m12,m36,m80 \
  --package corpus/product/const-list-membership-across-modules \
  --bench-profile m12 \
  --bench-repeats 5
```

Every document is captured with a local shim plugin advertising `package_omit_local_providers: true` and toggling `package_compact_hir` (`false` for pretty baseline, `true` for compact baseline). Payload bytes exclude the `.fab` frontmatter envelope (`+++ toml ... +++ sexp hir\n`); envelope and `package.json` sizes are reported separately below.

---

## 3. Candidate Layouts & Exact Framing Costs

Common BFAB framing:
- **Container header**: `20 B` (`magic[4]` + `version:u16` + `flags:u16` + `hir_schema:u32` + `root:u32` + `section_count:u32`).
- **Section TOC**: `16 B` per section (`kind:u32` + `offset:u32` + `byte_len:u32` + `elem_count:u32`).
- **String table** (`STRINGS`): `(U + 1) × 4 B` offset array + UTF-8 bytes of all unique strings across `Symbol`, `QuotedSymbol`, and `Str` (node tag keeps the three kinds distinct; bare symbols are assigned IDs `0..127` in descending frequency order with lexicographic tie-break for determinism).
- **Seek index** (optional `ITEM_INDEX`): `4 B` `u32` byte offset per depth-1 and depth-2 child in the token stream.

Candidate encodings (all verified by round-trip unit tests in `test_study_bfab_layouts.py`):

1. **Pretty text**: Captured `package_compact_hir: false` payload.
2. **Compact text**: Captured `package_compact_hir: true` payload (current B1/B2 product baseline).
3. **Compressed compact text (`zlib` level 1)**: Per-document `8 B` header (`magic[4]` + `uncompressed_len:u32`) + `zlib.compress(payload, level=1)`. Storage-only control (requires decompression before reading).
4. **Fixed 4-byte (`u32`) node records + child index**:
   - `nodes`: `4 B × N_nodes` (3-bit tag, 29-bit payload: `list_id`, `str_id`, inline `u29`/`i29`, `wide_id`, or misc).
   - `list_first`: `4 B × (N_lists + N_docs)` (implicit `count = list_first[id+1] - list_first[id]`, cheaper than 8 B `(first, count)` pairs while keeping O(1) slice lookup).
   - `kids`: `4 B × N_edges` (`N_edges = N_nodes - N_docs`).
   - `wide` pool: `1 B` kind + `4 B` offset + `8 B` (`u64`/`f64`) or `16 B` (`i128`) per wide atom.
   - Evaluated with **per-document** and **shared package-wide** string tables.
5. **Fixed 8-byte (`u64`) node records with inline child/skip metadata**:
   - `nodes`: `8 B × N_nodes` in pre-order (4-bit tag, 60-bit payload: `List` packs `arity:u28` + `subtree_nodes:u32` for O(1) subtree skipping without a `kids` array; `Uint`/`Int` store up to 60 bits inline).
   - `wide` pool: `8 B` (`u64` > `2^60 - 1`, `f64`) and `16 B` (`i128` outside `i60`).
   - Evaluated with **per-document** and **shared package-wide** string tables.
6. **Packed varint/tagged token stream**:
   - Byte-aligned 1-byte opcodes (no bit-level entropy coding; direct byte-view scan):
     - `0x00..=0x1F`: `ListOpen(arity 0..=31)` (1 B total, arity-prefixed — no close-paren byte)
     - `0x20..=0x3F`: `Uint(0..=31)` (1 B total)
     - `0x40..=0xBF`: `Symbol(id 0..=127)` (1 B total — top-128 interned bare symbols)
     - `0xC0`: `ListOpen` + `ULEB128(arity)`
     - `0xC1` / `0xC2` / `0xC3`: `Symbol` / `QuotedSymbol` / `Str` + `ULEB128(str_id)`
     - `0xC4`: `Uint` + `ULEB128(value)` | `0xC5`: `Int` + `SLEB128(value)`
     - `0xC6`: `Float64` + inline `8 B` LE IEEE-754 bits (no wide-pool indirection)
     - `0xC7..=0xCB`: `#false`, `#true`, `#f`, `#t`, `#nil` (1 B total)
   - Evaluated with **per-document** and **shared** string tables, **with and without** top-level `ITEM_INDEX`.

---

## 4. Corpus & Distribution Measurements

### 4.1 Node & String Summary (reduced carriage)

| Target | Docs | `package.json` (B) | Envelope (B) | Total Nodes | Edges | Lists | Syms | Strs | Uints | Max Depth | Max Arity | `span` Subtrees | `span` Nodes (%)* | `span` Compact Bytes (%) | Unique Strs (Per-Doc Σ / Shared) | Dup Ratio (Shared) | Top-128 Sym Hit % (Per-Doc / Shared) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m8-x2-b535` | 8 | 3,278 | 296 | 1,123,983 | 1,123,975 | 338,404 | 406,683 | 19,697 | 330,054 | 43 | 6,789 | 95,199 | 380,796 (33.9%) | 1,597,693 (29.9%) | 5,140 / 1,042 | 409.2× | 99.65% / 99.60% |
| `m12-x4-b535` | 12 | 5,086 | 444 | 1,743,653 | 1,743,641 | 525,853 | 632,352 | 28,216 | 513,846 | 43 | 6,789 | 148,094 | 592,376 (34.0%) | 2,488,746 (30.1%) | 7,575 / 1,058 | 624.4× | 99.70% / 99.66% |
| `m36-x4-b535` | 36 | 17,060 | 1,332 | 5,480,069 | 5,480,033 | 1,656,643 | 1,992,894 | 81,064 | 1,618,452 | 43 | 6,789 | 465,914 | 1,863,656 (34.0%) | 7,845,708 (30.1%) | 22,455 / 1,157 | 1,792.5× | 99.75% / 99.73% |
| `m80-x5-b535` | 80 | 41,174 | 2,960 | 12,394,957 | 12,394,877 | 3,751,714 | 4,509,969 | 184,917 | 3,647,622 | 43 | 6,789 | 1,049,409 | 4,197,636 (33.9%) | 17,684,347 (29.9%) | 50,936 / 1,355 | 3,464.9× | 99.77% / 99.75% |
| `const-list-membership-across-modules` | 3 | 1,031 | 111 | 46,543 | 46,540 | 12,469 | 14,232 | 5,650 | 9,594 | 43 | 518 | 2,932 | 11,728 (25.2%) | 45,799 (17.4%) | 1,986 / 941 | 21.1× | 95.74% / 95.10% |

\* Every `(span lo hi)` form contributes **4 nodes** (`List`, `sym(span)`, `uint(lo)`, `uint(hi)`). Note: zero `QuotedSymbol`, zero `Float`, and zero signed `Sexp::Int` occurrences appeared in any of these five targets; remaining atoms are `#nil`, `#true`/`#false`, and `#t`/`#f`:
- `m8`: 21,385 `#nil`, 7,742 `Bool`, 18 `ShortBool`
- `m12`: 32,717 `#nil`, 10,645 `Bool`, 24 `ShortBool`
- `m36`: 101,363 `#nil`, 29,593 `Bool`, 60 `ShortBool`
- `m80`: 229,513 `#nil`, 71,096 `Bool`, 126 `ShortBool`
- `const-list-membership-across-modules`: 1,739 `#nil`, 2,850 `Bool`, 9 `ShortBool`

### 4.2 List Arity & Integer Magnitude Distributions

| Target | Lists ≤ 31 (%) | Lists ≥ 32 | `uint` 0–31 | `uint` 32–127 | `uint` 128–16,383 | `uint` 2¹⁴–2²⁹−1 | `uint` 2²⁹–2⁶⁰−1 | `uint` ≥ 2⁶⁰ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m8-x2-b535` | 338,317 / 338,404 (99.974%) | 87 | 81,200 (24.6%) | 9,664 (2.9%) | 217,580 (65.9%) | 20,307 (6.2%) | 1,295 (0.39%) | 8 |
| `m12-x4-b535` | 525,730 / 525,853 (99.977%) | 123 | 126,274 (24.6%) | 14,599 (2.8%) | 338,131 (65.8%) | 32,819 (6.4%) | 2,011 (0.39%) | 12 |
| `m36-x4-b535` | 1,656,311 / 1,656,643 (99.980%) | 332 | 397,359 (24.6%) | 44,136 (2.7%) | 1,060,531 (65.5%) | 110,083 (6.8%) | 6,307 (0.39%) | 36 |
| `m80-x5-b535` | 3,750,980 / 3,751,714 (99.980%) | 734 | 895,848 (24.6%) | 98,666 (2.7%) | 2,383,836 (65.4%) | 255,009 (7.0%) | 14,183 (0.39%) | 80 |
| `const-list-membership-across-modules` | 12,438 / 12,469 (99.751%) | 31 | 2,715 (28.3%) | 1,004 (10.5%) | 5,820 (60.7%) | 10 (0.1%) | 42 (0.44%) | 3 |

Three structural facts dominate the byte budget:
1. **99.75–99.98% of lists fit arity `0..=31`**, collapsing `( ... )` framing to a single byte with no closing paren.
2. **95.1–99.77% of bare symbol occurrences hit the top-128 opcode table**, encoding each symbol in 1 byte.
3. **60.7–65.9% of all integers fall in `128..=16,383`** (3 bytes in `tag + ULEB128`). On `m80`, **2,098,818 of 2,383,836** such values (~88%) live inside `(span lo hi)` pairs (`1 B` list + `1 B` `span` + `3 B` `lo` + `3 B` `hi` = `8 B` per span, or **~8.4 MB = 44%** of the entire packed stream).

---

## 5. Exact Byte-Breakdown Tables

All figures are exact payload bytes (add the small `Envelope` column from §4.1 and `package.json` for full transport totals; on `m80` that is `+2,960 B` envelope + `41,174 B` `package.json`, <0.25% of packed size).

### 5.1 `m8-x2-b535` (8 docs, 1,123,983 nodes)

| Layout | Header/TOC | String Table | Wide Pool | Stream / Nodes | Child Idx | Seek Idx | Payload Total | vs Compact | vs Pretty | B/node |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretty text (historical baseline) | 0 | 0 | 0 | 17,566,081 | 0 | 0 | 17,566,081 | 3.29× | 1.00× | 15.63 |
| Compact text (B1/B2 baseline) | 0 | 0 | 0 | 5,338,421 | 0 | 0 | 5,338,421 | 1.00× | 0.30× | 4.75 |
| Compact text + zlib level 1 (per-doc) | 64 | 0 | 0 | 809,280 | 0 | 0 | 809,344 | 0.15× | 0.05× | 0.72 |
| Fixed 4B nodes + kids (per-doc strings) | 1,056 | 69,717 | 16,939 | 4,495,932 | 5,849,548 | 0 | 10,433,192 | 1.95× | 0.59× | 9.28 |
| Fixed 4B nodes + kids (shared strings) | 964 | 20,012 | 16,939 | 4,495,932 | 5,849,548 | 0 | 10,383,395 | 1.95× | 0.59× | 9.24 |
| Fixed 8B nodes w/ inline skip (per-doc strings) | 544 | 69,717 | 64 | 8,991,864 | 0 | 0 | 9,062,189 | 1.70× | 0.52× | 8.06 |
| Fixed 8B nodes w/ inline skip (shared strings) | 452 | 20,012 | 64 | 8,991,864 | 0 | 0 | 9,012,392 | 1.69× | 0.51× | 8.02 |
| Packed varint tokens (per-doc strings) | 416 | 69,717 | 0 | 1,672,988 | 0 | 0 | 1,743,121 | 0.33× | 0.10× | 1.55 |
| Packed varint tokens + item index (per-doc strings) | 544 | 69,717 | 0 | 1,672,988 | 0 | 57,568 | 1,800,817 | 0.34× | 0.10× | 1.60 |
| Packed varint tokens (shared strings) | 324 | 20,012 | 0 | 1,673,231 | 0 | 0 | 1,693,567 | 0.32× | 0.10× | 1.51 |
| Packed varint tokens + item index (shared strings) | 452 | 20,012 | 0 | 1,673,231 | 0 | 57,568 | 1,751,263 | 0.33× | 0.10× | 1.56 |

### 5.2 `m12-x4-b535` (12 docs, 1,743,653 nodes)

| Layout | Header/TOC | String Table | Wide Pool | Stream / Nodes | Child Idx | Seek Idx | Payload Total | vs Compact | vs Pretty | B/node |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretty text (historical baseline) | 0 | 0 | 0 | 27,003,324 | 0 | 0 | 27,003,324 | 3.27× | 1.00× | 15.49 |
| Compact text (B1/B2 baseline) | 0 | 0 | 0 | 8,268,146 | 0 | 0 | 8,268,146 | 1.00× | 0.31× | 4.74 |
| Compact text + zlib level 1 (per-doc) | 96 | 0 | 0 | 1,243,558 | 0 | 0 | 1,243,654 | 0.15× | 0.05× | 0.71 |
| Fixed 4B nodes + kids (per-doc strings) | 1,584 | 100,039 | 26,299 | 6,974,612 | 9,078,024 | 0 | 16,180,558 | 1.96× | 0.60× | 9.28 |
| Fixed 4B nodes + kids (shared strings) | 1,428 | 20,471 | 26,299 | 6,974,612 | 9,078,024 | 0 | 16,100,834 | 1.95× | 0.60× | 9.23 |
| Fixed 8B nodes w/ inline skip (per-doc strings) | 816 | 100,039 | 96 | 13,949,224 | 0 | 0 | 14,050,175 | 1.70× | 0.52× | 8.06 |
| Fixed 8B nodes w/ inline skip (shared strings) | 660 | 20,471 | 96 | 13,949,224 | 0 | 0 | 13,970,451 | 1.69× | 0.52× | 8.01 |
| Packed varint tokens (per-doc strings) | 624 | 100,039 | 0 | 2,594,964 | 0 | 0 | 2,695,627 | 0.33× | 0.10× | 1.55 |
| Packed varint tokens + item index (per-doc strings) | 816 | 100,039 | 0 | 2,594,964 | 0 | 89,280 | 2,785,099 | 0.34× | 0.10× | 1.60 |
| Packed varint tokens (shared strings) | 468 | 20,471 | 0 | 2,595,316 | 0 | 0 | 2,616,255 | 0.32× | 0.10× | 1.50 |
| Packed varint tokens + item index (shared strings) | 660 | 20,471 | 0 | 2,595,316 | 0 | 89,280 | 2,705,727 | 0.33× | 0.10× | 1.55 |

### 5.3 `m36-x4-b535` (36 docs, 5,480,069 nodes)

| Layout | Header/TOC | String Table | Wide Pool | Stream / Nodes | Child Idx | Seek Idx | Payload Total | vs Compact | vs Pretty | B/node |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretty text (historical baseline) | 0 | 0 | 0 | 84,136,090 | 0 | 0 | 84,136,090 | 3.23× | 1.00× | 15.35 |
| Compact text (B1/B2 baseline) | 0 | 0 | 0 | 26,030,640 | 0 | 0 | 26,030,640 | 1.00× | 0.31× | 4.75 |
| Compact text + zlib level 1 (per-doc) | 288 | 0 | 0 | 3,861,103 | 0 | 0 | 3,861,391 | 0.15× | 0.05× | 0.70 |
| Fixed 4B nodes + kids (per-doc strings) | 4,752 | 294,878 | 82,459 | 21,920,276 | 28,546,848 | 0 | 50,849,213 | 1.95× | 0.60× | 9.28 |
| Fixed 4B nodes + kids (shared strings) | 4,212 | 23,272 | 82,459 | 21,920,276 | 28,546,848 | 0 | 50,577,067 | 1.94× | 0.60× | 9.23 |
| Fixed 8B nodes w/ inline skip (per-doc strings) | 2,448 | 294,878 | 288 | 43,840,552 | 0 | 0 | 44,138,166 | 1.70× | 0.52× | 8.05 |
| Fixed 8B nodes w/ inline skip (shared strings) | 1,908 | 23,272 | 288 | 43,840,552 | 0 | 0 | 43,866,020 | 1.69× | 0.52× | 8.01 |
| Packed varint tokens (per-doc strings) | 1,872 | 294,878 | 0 | 8,153,278 | 0 | 0 | 8,450,028 | 0.32× | 0.10× | 1.54 |
| Packed varint tokens + item index (per-doc strings) | 2,448 | 294,878 | 0 | 8,153,278 | 0 | 280,584 | 8,731,188 | 0.34× | 0.10× | 1.59 |
| Packed varint tokens (shared strings) | 1,332 | 23,272 | 0 | 8,154,001 | 0 | 0 | 8,178,605 | 0.31× | 0.10× | 1.49 |
| Packed varint tokens + item index (shared strings) | 1,908 | 23,272 | 0 | 8,154,001 | 0 | 280,584 | 8,459,765 | 0.33× | 0.10× | 1.54 |

### 5.4 `m80-x5-b535` (80 docs, 12,394,957 nodes)

| Layout | Header/TOC | String Table | Wide Pool | Stream / Nodes | Child Idx | Seek Idx | Payload Total | vs Compact | vs Pretty | B/node |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretty text (historical baseline) | 0 | 0 | 0 | 190,082,879 | 0 | 0 | 190,082,879 | 3.22× | 1.00× | 15.34 |
| Compact text (B1/B2 baseline) | 0 | 0 | 0 | 59,117,135 | 0 | 0 | 59,117,135 | 1.00× | 0.31× | 4.77 |
| Compact text + zlib level 1 (per-doc) | 640 | 0 | 0 | 8,682,496 | 0 | 0 | 8,683,136 | 0.15× | 0.05× | 0.70 |
| Fixed 4B nodes + kids (per-doc strings) | 10,560 | 709,789 | 185,419 | 49,579,828 | 64,586,684 | 0 | 115,072,280 | 1.95× | 0.61× | 9.28 |
| Fixed 4B nodes + kids (shared strings) | 9,316 | 28,575 | 185,419 | 49,579,828 | 64,586,684 | 0 | 114,389,822 | 1.94× | 0.60× | 9.23 |
| Fixed 8B nodes w/ inline skip (per-doc strings) | 5,440 | 709,789 | 640 | 99,159,656 | 0 | 0 | 99,875,525 | 1.69× | 0.53× | 8.06 |
| Fixed 8B nodes w/ inline skip (shared strings) | 4,196 | 28,575 | 640 | 99,159,656 | 0 | 0 | 99,193,067 | 1.68× | 0.52× | 8.00 |
| Packed varint tokens (per-doc strings) | 4,160 | 709,789 | 0 | 18,430,211 | 0 | 0 | 19,144,160 | 0.32× | 0.10× | 1.54 |
| Packed varint tokens + item index (per-doc strings) | 5,440 | 709,789 | 0 | 18,430,211 | 0 | 635,144 | 19,780,584 | 0.33× | 0.10× | 1.60 |
| Packed varint tokens (shared strings) | 2,916 | 28,575 | 0 | 18,431,044 | 0 | 0 | 18,462,535 | 0.31× | 0.10× | 1.49 |
| Packed varint tokens + item index (shared strings) | 4,196 | 28,575 | 0 | 18,431,044 | 0 | 635,144 | 19,098,959 | 0.32× | 0.10× | 1.54 |

### 5.5 Real Public Package: `corpus/product/const-list-membership-across-modules` (3 docs, 46,543 nodes)

| Layout | Header/TOC | String Table | Wide Pool | Stream / Nodes | Child Idx | Seek Idx | Payload Total | vs Compact | vs Pretty | B/node |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pretty text (historical baseline) | 0 | 0 | 0 | 1,199,110 | 0 | 0 | 1,199,110 | 4.55× | 1.00× | 25.76 |
| Compact text (B1/B2 baseline) | 0 | 0 | 0 | 263,808 | 0 | 0 | 263,808 | 1.00× | 0.22× | 5.67 |
| Compact text + zlib level 1 (per-doc) | 24 | 0 | 0 | 56,967 | 0 | 0 | 56,991 | 0.22× | 0.05× | 1.22 |
| Fixed 4B nodes + kids (per-doc strings) | 396 | 31,235 | 585 | 186,172 | 236,048 | 0 | 454,436 | 1.72× | 0.38× | 9.76 |
| Fixed 4B nodes + kids (shared strings) | 384 | 18,576 | 585 | 186,172 | 236,048 | 0 | 441,765 | 1.67× | 0.37× | 9.49 |
| Fixed 8B nodes w/ inline skip (per-doc strings) | 204 | 31,235 | 24 | 372,344 | 0 | 0 | 403,807 | 1.53× | 0.34× | 8.68 |
| Fixed 8B nodes w/ inline skip (shared strings) | 192 | 18,576 | 24 | 372,344 | 0 | 0 | 391,136 | 1.48× | 0.33× | 8.40 |
| Packed varint tokens (per-doc strings) | 156 | 31,235 | 0 | 71,613 | 0 | 0 | 103,004 | 0.39× | 0.09× | 2.21 |
| Packed varint tokens + item index (per-doc strings) | 204 | 31,235 | 0 | 71,613 | 0 | 6,076 | 109,128 | 0.41× | 0.09× | 2.35 |
| Packed varint tokens (shared strings) | 144 | 18,576 | 0 | 71,781 | 0 | 0 | 90,501 | 0.34× | 0.08× | 1.94 |
| Packed varint tokens + item index (shared strings) | 192 | 18,576 | 0 | 71,781 | 0 | 6,076 | 96,625 | 0.37× | 0.08× | 2.08 |

---

## 6. Direct Byte-Backed Scan Microbenchmark

**Caveat:** These are **Python 3.13 reference microbenchmarks** on a single real document (`m12-x4-b535` `module-11.fab`, `158,038` nodes, `753,442 B` compact payload, `5` timed runs after `1` warmup) — they measure structural per-token decode complexity, **not** Rust or Faber/Wasm CLIF runtime latency or RSS.

| Scan | Bytes | Median ms | Nodes/s | MiB/s | vs `compact_text_scan` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `compact_text_scan` | 753,442 | 38.97 | 4,055,424 | 18.4 | 1.00× |
| `packed_tokens_scan` | 235,652 | 12.84 | 12,311,772 | 17.5 | **3.03× faster** |
| `fixed4_nodes_scan` | 632,152 | 7.57 | 20,877,456 | 79.6 | 5.15× faster |
| `fixed8_nodes_scan` | 1,264,304 | 7.97 | 19,835,538 | 151.3 | 4.89× faster |
| `compact_skip_spans` | 753,442 | 39.93 | 3,957,690 | 18.0 | 0.98× |
| `fixed8_skip_spans` | 1,264,304 | 10.43 | 15,148,865 | 115.6 | 3.74× faster |

---

## 7. Reader-Access Trade-Offs

How `emitters/wasm/src/hir_parse.fab` reads HIR today matters directly to whether a binary wire format pays off:

1. **Zero-copy byte view already exists for text**: `hir_parse.fab` reads directly from `string.bytes()` (`ref list<b8>`), avoiding full-document `list<b8>` copies (16 bytes per element under CLIF).
2. **Frequent keywords are already interned statically**: `make_common_syms()` matches common HIR symbols in-place by length bucket without allocating a new string.
3. **`(span ...)` subtrees are already collapsed at parse time**: `starts_with_span_head` + `skip_balanced_rest` fold every `(span lo hi)` into a single shared `(span)` node. That already skips **33.9–34.0%** of nodes and **29.9–30.1%** of compact bytes on `m8–m80` (**25.2%** of nodes / **17.4%** of bytes on the real package). Even excluding spans, `m80` non-span payload is still **~41.4 MB compact text vs ~10.7 MB packed tokens** (~3.9× smaller).
4. **Packed tokens remove lexing & parsing work that text cannot avoid**:
   - No whitespace/delimiter scanning or balanced-paren counting.
   - No ASCII decimal-to-integer parsing (all 3.65M `m80` ints are raw LEB128 or 1-byte immediates).
   - No string-escape scanning (strings live pre-decoded in `STRINGS`).
   - Top-128 symbols dispatch by single-byte index (95.1–99.77% hit rate) instead of byte-by-byte length-bucket comparison.
5. **Packed tokens do *not* solve in-memory DOM materialization by themselves**:
   - Even with `(span ...)` folded, `m80` retains ~8.20M non-span nodes. Materializing a `SexpNode` arena (`nodes` + `kids`) dominates peak RSS if the consumer builds a full tree. Maximum RSS gains come from **streaming / cursor reading directly off the packed byte view** (and compacting `span` integers only if a reader ever needs them).
6. **Storage compression (`zlib` level 1) vs direct-read packed tokens**:
   - `zlib` level 1 reaches **8.68 MB** on `m80` (`0.15×` compact, `0.70 B/node`) and **57.0 KB** on the real package (`0.22×` compact, `1.22 B/node`) — roughly **1.8–2.2× smaller** than uncompressed packed tokens on disk.
   - However, `zlib` requires full decompression into RAM before reading, losing zero-copy streaming and adding CPU/peak-RSS pressure during emit. `zlib`/Zstd is therefore ideal for **at-rest cache files**, whereas uncompressed packed tokens fit **direct-read IPC / mmap** transport.
7. **Seek index cost**: Adding a top-level (depth 1 & 2) `ITEM_INDEX` costs only **3.2–5.5%** extra bytes (`635 KB` on `m80`, `6.1 KB` on the real package), keeping `packed_per_doc_idx` at **19.78 MB (`0.33×` compact)**.
8. **Optional future byte-saving lever (not modeled here)**: A 2-byte inline `uint14` opcode (`0..=16,383`) would shave 1 byte off each of the 2.38M integers in `128..=16,383` on `m80`, saving another **~2.38 MB (~12.4%)** — bringing `m80` per-doc packed tokens down to **~16.8 MB (`0.28×` compact)**.

---

## 8. Decision & H2 Gate Criteria

| Candidate | Decision | Rationale |
| --- | --- | --- |
| Pretty text | Superseded | Already replaced for package IPC by #317 (`package_compact_hir`). |
| Compact text (`package_compact_hir`) | **Keep as canonical text baseline** | 3.22–4.55× smaller than pretty at zero codec cost; preserves text signing & unmodified plugins. |
| Compact text + `zlib` level 1 | **Use for at-rest storage control only** | 0.15–0.22× compact on disk, but forces full decompression before reading. |
| Fixed 4B (`u32`) nodes + `kids` | **STOP** | 1.67–1.96× *bigger* than compact text (`114.4–115.1 MB` on `m80`); `nodes` alone (49.6 MB) exceeds the 47.5 MB budget. |
| Fixed 8B (`u64`) nodes w/ skip | **STOP** | 1.48–1.70× *bigger* than compact text (`99.2–99.9 MB` on `m80`). |
| Shared package-wide string table | **STOP** | Saves only `681 KB` (3.6%) on `m80` and `12.7 KB` on the real package while breaking per-module cache/signing independence. |
| **Packed varint tokens (per-doc strings)** | **CONDITIONAL GO (opt-in H2)** | Beats compact text by **3.06–3.09×** on `m8–m80` (**19.14 MB** vs `59.12 MB` on `m80`, **2.48× under** the 47.5 MB budget), **2.56×** on the real package (`103.0 KB` vs `263.8 KB`), and **3.03×** faster node scanning without decompression. |

### Concrete H2 Exit Gates (opt-in capability negotiation only)

BFAB remains **experimental and opt-in**. Promote an H2 packed-token prototype beyond experiment **only** if a matched `faber` + `faber-emit-wasm` pair passes all four gates:

1. **Wire/IPC size**: ≤ `0.35×` compact text on `m8–m80` and ≤ `0.42×` compact text on `const-list-membership-across-modules` (already met in H1: `0.32–0.33×` and `0.39×`).
2. **End-to-end parse/decode speed**: ≥ **1.5× faster** decode/parse wall time than `package_compact_hir` on `m36` and `m80` (measured in Rust + Faber/Wasm, not Python).
3. **Concurrent peak RSS**: Strictly lower than `package_compact_hir` on `m36` and `m80` (no decompression buffers; no extra full-document copies; prefer direct cursor scanning over full DOM allocation).
4. **Compatibility & semantics**: 100% lossless round-trip across all `radix_sexp::sexp::Sexp` variants, deterministic canonical bytes, unchanged `.fab` text signing, unchanged canonical HIR schema, and unmodified external plugins.

If H2 misses the end-to-end speed or RSS gate (for example, if CLIF DOM allocation dominates so completely that wire format barely moves wall time or RSS), **STOP** BFAB and retain `package_compact_hir` for IPC plus `zlib`/Zstd for disk-at-rest caching.
