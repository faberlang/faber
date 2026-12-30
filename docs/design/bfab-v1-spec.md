# BFAB v1 Specification: Bounded Binary Container & S-Expression Token Stream

- **Tracking**: #351 (part of #309, root #297)
- **Prerequisite**: [BFAB Layout Study H1](bfab-layout-study-h1.md) (#350) — **CONDITIONAL GO** on packed byte-backed varint tokens with per-document string tables
- **Status**: **Experimental & opt-in specification** (no compiler, runtime, or plugin behavior changed by this document)
- **Cross-reader contract**: Independent Rust codec (#352 / H3) and pure-Faber reader (#353 / H4) MUST match every valid and invalid golden vector under [`docs/design/bfab-v1-vectors/`](bfab-v1-vectors/manifest.json)

---

## 1. Scope & Non-Goals

BFAB v1 defines a deterministic, bounded, direct-seek binary container carrying one or more self-contained S-expression IR sections (`hir`, `mir`, `kir`, `air`, `lir`, etc.) using:

- A fixed little-endian container header (`56` bytes) with whole-header-and-TOC SHA-256 integrity.
- A strictly sorted fixed-entry Table of Contents (`72` bytes per section) with independent per-section SHA-256 digests and IR tier schema versions.
- Independent **per-section** interned UTF-8 string/symbol tables (never shared across sections or packages, matching H1's STOP on shared string tables).
- A packed, byte-aligned, varint-backed, arity-prefixed token stream preserving the exact value model of `crates/radix-sexp/src/sexp.rs` and `native/norma/src/sexp.fab`.
- An optional section-level `ITEM_INDEX` for direct depth-1 and depth-2 seek.
- Hard pre-allocation resource bounds and an exact refusal taxonomy (`BfabErrorKind`).

### Explicit Non-Goals & Compatibility Boundaries

1. **Opt-in & experimental**: `.fab` text format and `package_compact_hir` remain the default canonical transport and storage format. Promotion beyond experiment requires passing H1 §8 exit gates (size, end-to-end Rust + Faber/Wasm speed, concurrent peak RSS, lossless parity).
2. **No text v1 signing of BFAB bytes**: [Document Signing Specification v1](document-signing-v1.md) (`+++ signature`) applies **strictly** to UTF-8 `.fab` text files. Binary BFAB bytes MUST NEVER be wrapped with or signed under `+++ signature` trailers (see §8.2, `signed_binary_forbidden`). Content addressing for cached BFAB blobs uses external cache digests (`encoding: "bfab"`).
3. **Standalone self-contained sections**: Zero cross-section string references and zero package-wide shared tables. Each section decodes independently given only its byte slice.
4. **Canonical IR semantics unchanged**: BFAB v1 encodes generic S-expressions only. It does not alter HIR/MIR/KIR/AIR/LIR schemas, validation rules, or unmodified external emitter plugins.
5. **No built-in compression**: BFAB v1 is an uncompressed, direct-read wire format suitable for IPC and memory-mapped reading. At-rest compression (`zlib`/Zstd) is a separate outer storage layer when desired.

---

## 2. Byte Order & Container Layout

All multi-byte integer fields and IEEE-754 floating-point bit patterns in BFAB v1 are **little-endian**.

A valid BFAB v1 file is tightly packed with **zero gaps, zero overlaps, zero alignment padding, and zero trailing bytes**:

```text
file_bytes =
    Header          (56 bytes, offset 0..56)
 || TOC             (section_count * 72 bytes, offset 56..toc_end)
 || Section[0]      (exact bytes of TOC[0].byte_len)
 || Section[1]      (exact bytes of TOC[1].byte_len)
 || ...
 || Section[N - 1]  (exact bytes of TOC[N - 1].byte_len)
```

Because `Header` + `TOC` is authenticated by `header_toc_sha256`, every `Section[i]` is authenticated by `TOC[i].payload_sha256`, and contiguity forbids gaps or trailing bytes, **every byte of the file** is cryptographically integrity-checked — while a direct-seek reader seeking to one section (e.g., `hir`) only hashes `Header || TOC` plus that single section's bytes.

Because sections have zero alignment padding, a section whose predecessor has an odd byte length begins at an unaligned offset. Container headers and TOC entries are naturally aligned from offset `0` (`56` and `72` are multiples of `8`), while section payload readers MUST decode multi-byte integers with unaligned little-endian reads (for example `from_le_bytes`), never aligned pointer casts.

*(Implementation note: SHA-256 is chosen over CRC-32 because FIPS 180-4 SHA-256 is already present in Rust via `handroll::sha256`, in pure Faber via `norma:crypto.digest<via sha256>`, and in Python stdlib via `hashlib.sha256`, requiring zero new checksum primitives across all three readers.)*

---

## 3. Container Header (`56` bytes fixed)

| Offset | Size | Field | Type | Normative Rule |
| ---: | ---: | --- | --- | --- |
| `0` | `4` | `magic` | `[u8; 4]` | Exact ASCII `"BFAB"` (`42 46 41 42`). Otherwise `bad_magic`. |
| `4` | `2` | `format_version` | `u16` LE | Exact `1` (`01 00`). Otherwise `unsupported_format_version`. |
| `6` | `2` | `flags` | `u16` LE | Reserved for future container flags; MUST be `0x0000` in v1. Non-zero -> `unsupported_flags`. |
| `8` | `4` | `section_count` | `u32` LE | Number of TOC entries. MUST satisfy `1 <= section_count <= limits.max_sections`. `0` -> `invalid_header`; `> max_sections` -> `limit_exceeded`. |
| `12` | `4` | `reserved` | `u32` LE | Reserved for future header extensions / alignment; MUST be `0`. Non-zero -> `invalid_header`. |
| `16` | `8` | `file_length` | `u64` LE | Exact total file length in bytes. Must be `<= limits.max_file_bytes` and equal actual input length. |
| `24` | `32` | `header_toc_sha256` | `[u8; 32]` | Raw SHA-256 digest of `file[0..24] \|\| file[56..(56 + section_count * 72)]`. Mismatch -> `checksum_mismatch`. |

### Format Version vs IR Tier Schema Version

`header.format_version` (`1`) versions **only the BFAB binary container and S-expression token encoding**. Each IR tier's semantic schema version (for example, HIR `SCHEMA_VERSION = 168`, LIR `SCHEMA_VERSION = 1`) lives independently in `TOC[i].tier_schema_version`. Bumping HIR from `168` to `169` does NOT bump BFAB `format_version`, and evolving BFAB container framing does NOT alter IR tier schema versions.

Under the [IR Versioning & Capabilities Contract](ir-versioning-and-capabilities.md), `TOC[i].tier_schema_version` packs `(format << 16) | revision`; legacy sequential schema versions (`<= 65535`) sit in `format == 0`. The `(requires (...))` gate is depth-1 child `2` of the section payload, immediately following the two-atom `(format <u32:major> <u32:revision>)` header (for example, `(format 2 0)`), with zero changes to the BFAB v1 container layout.

---

## 4. Section Table of Contents (`72` bytes per entry)

The TOC starts immediately at byte offset `56` and ends at `toc_end = 56 + section_count * 72`. Every field is naturally aligned:

| Entry Offset | Size | Field | Type | Normative Rule |
| ---: | ---: | --- | --- | --- |
| `0` | `1` | `name_len` | `u8` | Byte length of section name (`1..=15`). Otherwise `invalid_header`. |
| `1` | `15` | `name` | `[u8; 15]` | `name[0..name_len]` MUST match ASCII `^[a-z][a-z0-9._-]{0,14}$`. Trailing bytes `name[name_len..15]` MUST be `0x00`. Otherwise `invalid_header`. |
| `16` | `4` | `tier_schema_version` | `u32` LE | IR tier schema version (e.g., `172` for HIR, `2` for MIR, `1` for LIR/KIR). |
| `20` | `4` | `encoding_flags` | `u32` LE | Bitfield. Bit `0` (`0x0000_0001`): `SECTION_FLAG_ITEM_INDEX`. Bits `1..=31` reserved and MUST be `0` (`unsupported_flags`). |
| `24` | `8` | `byte_offset` | `u64` LE | Byte offset of section payload from start of file. Must satisfy `byte_offset >= toc_end`. |
| `32` | `8` | `byte_len` | `u64` LE | Exact byte length of section payload. Checked `byte_offset + byte_len <= file_length`. |
| `40` | `32` | `payload_sha256` | `[u8; 32]` | Raw SHA-256 digest of `file[byte_offset .. byte_offset + byte_len]`. Mismatch -> `checksum_mismatch`. |

### Standard Section Names

| Name | Meaning |
| --- | --- |
| `"air"` | Aggregate / array IR section |
| `"hir"` | High-level IR section (current `SCHEMA_VERSION = 172`) |
| `"kir"` | Kernel IR section |
| `"lir"` | Low-level IR section (current `SCHEMA_VERSION = 1`) |
| `"mir"` | Mid-level IR section |

Custom experimental sections may use any valid `^[a-z][a-z0-9._-]{0,14}$` identifier.

### TOC Invariants

1. **Strict lexicographic order**: Section names MUST be sorted in strictly ascending raw ASCII/UTF-8 byte order (`TOC[i - 1].name < TOC[i].name`). Equal names -> `duplicate_section`. Out of order -> `unsorted_toc`. Enables O(log N) binary-search lookup by name.
2. **Valid bounds**: Every entry MUST satisfy `byte_offset >= toc_end` and checked `byte_offset + byte_len <= file_length`. Otherwise `out_of_bounds_offset`.
3. **No overlap**: No two section intervals `[byte_offset, byte_offset + byte_len)` may intersect. Otherwise `overlapping_sections`.
4. **Canonical contiguous placement**: Section payloads appear in TOC order starting at `toc_end` with zero gaps (`TOC[0].byte_offset == toc_end`, `TOC[i].byte_offset == TOC[i - 1].byte_offset + TOC[i - 1].byte_len`, final end `== file_length`). Gaps or trailing unreferenced bytes -> `trailing_bytes`.

---

## 5. Section Payload & Per-Section String Table

Each section payload `[0 .. byte_len]` is completely self-contained:

| Section Offset | Size | Field | Type | Normative Rule |
| ---: | ---: | --- | --- | --- |
| `0` | `4` | `string_count` | `u32` LE | Number of unique interned strings `S` (`0..=limits.max_strings`). |
| `4` | `4` | `string_bytes_len` | `u32` LE | Total byte length `B` of UTF-8 arena (`0..=limits.max_string_bytes`). |
| `8` | `4` | `token_stream_len` | `u32` LE | Byte length `T` of packed token stream (`T >= 1`). |
| `12` | `4` | `item_index_count` | `u32` LE | Count `I` of `u32` entries in `item_index`. MUST be `0` if `SECTION_FLAG_ITEM_INDEX == 0` (`invalid_header`). |
| `16` | `(S + 1) * 4` | `str_offsets` | `[u32 LE; S + 1]` | Byte offsets into `str_data`. `str_offsets[0] == 0`, monotonic non-decreasing (`str_offsets[i] <= str_offsets[i + 1]`), `str_offsets[S] == B`. |
| `16 + (S + 1) * 4` | `B` | `str_data` | `[u8; B]` | Concatenated UTF-8 bytes of all `S` strings. Entry `i` is `str_data[str_offsets[i] .. str_offsets[i + 1]]`. |
| `...` | `T` | `token_stream` | `[u8; T]` | Packed byte-backed varint token stream encoding exactly one root S-expression. |
| `...` | `I * 4` | `item_index` | `[u32 LE; I]` | Optional depth-1 and depth-2 token-stream byte offsets (present only when `SECTION_FLAG_ITEM_INDEX` is set). |

### Exact Section Length Law

Using checked `u64` arithmetic before allocating any buffer:

```text
expected_len = 16 + (string_count + 1) * 4 + string_bytes_len + token_stream_len + item_index_count * 4
```

- `expected_len > byte_len` -> `truncated_input`
- `expected_len < byte_len` -> `trailing_bytes`
- Minimum section size is `20` bytes (`16`-byte header + `str_offsets[0]` = `4` bytes; note a real valid section is at least `21` bytes because `token_stream_len >= 1`).

### UTF-8 Validation Rule

Every individual entry slice `str_data[str_offsets[i] .. str_offsets[i + 1]]` MUST be valid strict RFC 3629 UTF-8 (no overlong encodings, no UTF-16 surrogates `U+D800..=U+DFFF`, no code points `> U+10FFFF`, and no truncated sequences split across adjacent entries). Validating per slice is strictly stronger than validating the whole arena buffer once. Any failure -> `invalid_utf8`. Empty strings (`str_offsets[i] == str_offsets[i + 1]`) are valid.

Note: Raw control characters (including `\n`, `\r`, `\t`, `\x00`) and non-ASCII Unicode scalar values ARE allowed inside decoded `Str` and `QuotedSym` string-table entries because they are pre-decoded binary payloads rather than escaped text tokens; text printers (`to_string_compact` / `to_string_pretty`) escape them canonically.

### Deterministic Interning Order (Encoders)

Each section builds one unified string pool across `Symbol`, `QuotedSym`, and `Str` (duplicates across the three kinds share a single table slot; the token opcode keeps the kind distinct):

1. Walk the root S-expression in pre-order (root first, children left to right).
2. Count occurrences of each bare `Symbol` text in `bare_sym_counts`. Collect texts appearing in `QuotedSym` or `Str` into `other_strings`.
3. **Group 1 (hot bare symbols)**: All keys of `bare_sym_counts`, sorted by `(-bare_sym_counts[s], utf8_bytes(s))` (descending frequency, ascending raw UTF-8 byte order tie-break). Indices `0..=127` receive the 1-byte `SymInline` opcode.
4. **Group 2 (remaining unique strings)**: All `s` in `other_strings \ keys(bare_sym_counts)`, sorted by ascending `utf8_bytes(s)`.
5. Concatenate `Group 1 || Group 2` to form the string table.

Decoders validate structural, offset, UTF-8, and bound invariants without re-counting symbol frequencies.

### Optional `ITEM_INDEX` (Direct Seek to Depth-1 / Depth-2 Forms)

When `encoding_flags & SECTION_FLAG_ITEM_INDEX != 0`:

- `item_index` stores `I` little-endian `u32` byte offsets relative to the start of `token_stream` (`0..token_stream_len`).
- Entries record the exact starting byte offset of every node at **depth 1** (direct children of the root list) and **depth 2** (direct children of depth-1 lists), in strict pre-order. If the root is an atom, `item_index_count == 0` is valid even with the flag set.
- Every offset MUST satisfy `offset < token_stream_len`, and offsets MUST be strictly increasing (`item_index[k - 1] < item_index[k]`). Violations -> `invalid_item_index`.
- Full-validation decoders verify that the collected set of depth-1 and depth-2 token start offsets matches `item_index` exactly. Direct-seek readers may jump directly to any offset in `item_index` and decode that subtree without decoding earlier siblings.

---

## 6. Packed Byte-Backed Varint Token Stream

### 6.1 Exact S-Expression Value Model

BFAB v1 represents every variant of `crates/radix-sexp/src/sexp.rs::Sexp` losslessly, plus distinguishes bar-quoted symbols (matching `native/norma/src/sexp.fab::Tree.quoted_symbols`):

| Value Kind | Rust / Faber Origin | Distinctness Guarantee |
| --- | --- | --- |
| `List(children)` | `Sexp::List(Vec<Sexp>)` | Arity-prefixed (no closing-paren byte). |
| `Symbol(text)` | `Sexp::Symbol(String)` (bare) | Distinct from `QuotedSym` and `Str`. |
| `QuotedSym(text)` | `Sexp::Symbol(String)` (bar-quoted `\|...\|`) | Distinct from bare `Symbol` and `Str`; preserves `\|1\|`, `\|+1\|`, `\|+++\|`, whitespace, and escapes. |
| `Str(text)` | `Sexp::Str(String)` | Pre-decoded UTF-8 string; distinct from `Symbol` and `QuotedSym`. |
| `Uint(u64)` | `Sexp::Uint(u64)` | Exact unsigned `0..=2^64 - 1`. Strictly distinct from `Int` (`1` != `+1`). |
| `Int(i128)` | `Sexp::Int(i128)` | Exact signed `-2^127..=2^127 - 1`. Strictly distinct from `Uint` (`+1` != `1`, `+0` != `0`). |
| `Float64(u64)` | `Sexp::Float(f64)` | Exact IEEE-754 binary64 bit pattern; preserves `+0.0`, `-0.0`, `+inf`, `-inf`, canonical NaN, and arbitrary NaN payloads. |
| `Bool(bool)` | `Sexp::Bool(bool)` (`#true` / `#false`) | Strictly distinct from `ShortBool` and `Nil`. |
| `ShortBool(bool)` | `Sexp::ShortBool(bool)` (`#t` / `#f`) | Strictly distinct from `Bool` and `Nil`. |
| `Nil` | `Sexp::Nil` (`#nil`) | Distinct singleton atom. |

### 6.2 Opcode Table (All 256 Byte Values Assigned)

| Opcode Byte(s) | Count | Mnemonic | Operand Bytes | Total Bytes | Semantics |
| --- | ---: | --- | --- | ---: | --- |
| `0x00..=0x1F` | 32 | `ListSmall(arity)` | none | `1` | List with `arity = op` (`0..=31`). Children follow immediately in pre-order. |
| `0x20..=0x2F` | 16 | `UintSmall(value)` | none | `1` | Unsigned `u64` with `value = op - 0x20` (`0..=15`). |
| `0x30..=0x6F` | 64 | `Uint14(value)` | `lo: u8` | `2` | Unsigned `u64` with `value = ((op - 0x30) << 8) \| lo` (`0..=16383`). Canonical encoder uses `Uint14` for `16..=16383`. |
| `0x70..=0xEF` | 128 | `SymInline(str_id)` | none | `1` | Bare symbol with string-table index `str_id = op - 0x70` (`0..=127`). |
| `0xF0` | 1 | `ListVarint` | `ULEB128(arity)` | `1 + varint` | List with `arity` (`u64`, canonical encoder uses for `arity >= 32`; bounded by `limits.max_list_arity`). |
| `0xF1` | 1 | `SymVarint` | `ULEB128(str_id)` | `1 + varint` | Bare symbol with `str_id` (`u32`, canonical encoder uses for `str_id >= 128`). |
| `0xF2` | 1 | `QuotedSym` | `ULEB128(str_id)` | `1 + varint` | Bar-quoted symbol with `str_id` (`u32`). |
| `0xF3` | 1 | `Str` | `ULEB128(str_id)` | `1 + varint` | Double-quoted string with `str_id` (`u32`). |
| `0xF4` | 1 | `UintVarint` | `ULEB128(value)` | `1 + varint` | Unsigned `u64` (`0..=u64::MAX`, canonical encoder uses for `value >= 16384`). |
| `0xF5` | 1 | `IntVarint` | `SLEB128(value)` | `1 + varint` | Signed `i128` (`i128::MIN..=i128::MAX`). |
| `0xF6` | 1 | `Float64` | `bits: u64 LE` | `9` | Exact IEEE-754 binary64 bit pattern (8 little-endian bytes). |
| `0xF7` | 1 | `BoolFalse` | none | `1` | Long boolean `#false`. |
| `0xF8` | 1 | `BoolTrue` | none | `1` | Long boolean `#true`. |
| `0xF9` | 1 | `ShortBoolFalse` | none | `1` | Short boolean `#f`. |
| `0xFA` | 1 | `ShortBoolTrue` | none | `1` | Short boolean `#t`. |
| `0xFB` | 1 | `Nil` | none | `1` | `#nil`. |
| `0xFC..=0xFF` | 4 | *(Reserved)* | — | — | MUST be refused with `invalid_opcode` in v1. |

**Opcode budget note (reconciliation with H1 §3 & §7.8):** H1's prototype table used `32` (`ListSmall 0..=31`) + `32` (`UintSmall 0..=31`) + `128` (`SymInline 0..=127`) + `12` scalar/varint tags = `204` opcodes, leaving `52` free opcodes. Because a 2-byte `Uint14` (`0..=16383`) requires `64` opcodes (`6` high bits + `8` low bits = `14` bits), BFAB v1 narrows `UintSmall` from `0..=31` to `0..=15` (`16` opcodes), keeping the full `ListSmall(0..=31)` (`32`), full `SymInline(0..=127)` (`128`), full 2-byte `Uint14(0..=16383)` (`64`), all `12` varint/scalar tags, and `4` reserved opcodes (`32 + 16 + 64 + 128 + 12 + 4 = 256`). Values `16..=31` move from 1 B to 2 B while the dominant `128..=16383` span-offset band (~65% of all HIR integers in H1) shrinks from 3 B to 2 B.

### 6.3 Canonical Encoder Opcode Selection

Conformant BFAB v1 encoders MUST emit the shortest canonical opcode for every value:

- Lists: `arity <= 31` -> `ListSmall(arity)`; otherwise -> `ListVarint(arity)`.
- Bare symbols: `str_id <= 127` -> `SymInline(str_id)`; otherwise -> `SymVarint(str_id)`.
- Unsigned integers: `value <= 15` -> `UintSmall(value)`; `16 <= value <= 16383` -> `Uint14(value)`; `value >= 16384` -> `UintVarint(value)`.

Decoders accept any valid opcode representing a value (for example `UintVarint(5)` or `SymVarint(0)`), while still strictly rejecting overlong LEB128 varint encodings with `non_canonical_varint` (§6.4).

### 6.4 Strict LEB128 Varint Rules (Encoders & Decoders)

1. **ULEB128 (`u64`)**:
   - Up to `10` bytes (`7` payload bits per byte, MSB `0x80` = continuation bit).
   - Reaching EOF before a byte with MSB `0` -> `truncated_input`.
   - On byte `10` (shift `63`), any value other than `0x00` or `0x01` (including continuation bit set) -> `integer_overflow` (`0x00` is subsequently refused as `non_canonical_varint`).
   - Redundant trailing zero (`len > 1 && last_byte == 0x00`) -> `non_canonical_varint`.
   - For `SymVarint`, `QuotedSym`, and `Str`: values `>= string_count` -> `string_index_out_of_bounds` (values `> u32::MAX` also trigger `integer_overflow` before index check).
   - For `ListVarint`: values `> limits.max_list_arity` -> `limit_exceeded` (values `> u64::MAX` trigger `integer_overflow`).

2. **SLEB128 (`i128`)**:
   - Up to `19` bytes (`7` payload bits per byte, MSB `0x80` = continuation bit, bit `6` (`0x40`) of final byte = sign bit).
   - Reaching EOF before a byte with MSB `0` -> `truncated_input`.
   - On byte `19` (shift `126`), valid final bytes are **exclusively** `{0x00, 0x01, 0x7E, 0x7F}` (covering exact two's-complement `i128::MIN = -2^127` at `0x7E` through `i128::MAX = 2^127 - 1` at `0x01`). Any other byte (including continuation bit set) -> `integer_overflow`.
   - Redundant sign-extension byte: if `len > 1`, let `p` be the penultimate byte and `b` be the final byte.
     - `b == 0x00 && (p & 0x40) == 0` -> `non_canonical_varint`.
     - `b == 0x7F && (p & 0x40) != 0` -> `non_canonical_varint`.

### 6.5 Root & Trailing-Bytes Rules

Every section's `token_stream` encodes **exactly one** root S-expression value (either a single atom or a single list with all descendants complete).

- Decoding MUST be iterative (explicit stack), never recursive on input nesting.
- Reaching end of `token_stream` with an open list on the stack -> `truncated_input`.
- Leaving unread bytes (`pos < token_stream_len`) after the root value completes -> `trailing_bytes`.

---

## 7. Pre-Allocation Resource Bounds (Default v1 Profile)

Every bound MUST be checked **before** allocating any buffer, vector, string table, or stack slot proportional to untrusted input fields:

| Limit | Default | Enforcement Point | Error Kind |
| --- | ---: | --- | --- |
| `max_file_bytes` | `268,435,456` (256 MiB) | Before reading/copying file, and against `header.file_length` | `limit_exceeded` |
| `max_sections` | `64` | Against `header.section_count` before allocating TOC | `limit_exceeded` |
| `max_strings` | `4,194,304` (4M) | Against section `string_count` before allocating offset table | `limit_exceeded` |
| `max_string_bytes` | `134,217,728` (128 MiB) | Against section `string_bytes_len` before allocating UTF-8 arena | `limit_exceeded` |
| `max_list_arity` | `1,048,576` (1M) | Against `ListSmall`/`ListVarint` arity before allocating child buffer | `limit_exceeded` |
| `max_depth` | `1024` | On every list open (matches `radix_sexp::sexp::MAX_DEPTH` and `norma:sexp::max_depth()`) | `excessive_depth` |
| `max_nodes` | `33,554,432` (32M) | On every decoded node (list or atom) | `limit_exceeded` |

### Child-Bounds / Allocation-Bomb Guard

Because every child node consumes at least **1 byte** in `token_stream`, readers maintain `pending_children` equal to the sum of remaining unparsed child counts across all currently open lists on the stack. Before pushing any list with `arity > 0` or reserving child storage:

```text
if pending_children + arity > (token_stream_len - pos):
    return Err(ChildBoundsExceeded)
```

This prevents a tiny malicious payload such as `(ListVarint 1000000)` from allocating a million-element vector before hitting EOF.

### Exact Depth-Bound Semantics

`open_lists` counts the number of currently open enclosing lists (root atom has `open_lists == 0`). Entering **any** list (`ListSmall(0)`, `ListSmall(n)`, or `ListVarint(n)`) checks:

```text
if open_lists == limits.max_depth:
    return Err(ExcessiveDepth)
```

Thus `1024` nested unary lists wrapping an atom (`#nil`) are **accepted**, while `1025` nested unary lists — or `1024` nested unary lists wrapping an empty list `()` — are **refused** with `excessive_depth`, matching both `crates/radix-sexp/src/sexp.rs` and `native/norma/src/sexp.fab`.

---

## 8. Error Taxonomy (`BfabErrorKind`) & Deterministic Validation Order

### 8.1 Error Kinds

| Wire / Manifest Name | Rust Variant | Meaning |
| --- | --- | --- |
| `bad_magic` | `BadMagic` | Header bytes `0..4` != `b"BFAB"`. |
| `unsupported_format_version` | `UnsupportedFormatVersion` | Header `format_version != 1`. |
| `unsupported_flags` | `UnsupportedFlags` | Non-zero reserved bit in header `flags` or TOC `encoding_flags`. |
| `invalid_header` | `InvalidHeader` | Non-zero header `reserved`, `section_count == 0`, malformed section name/padding, or non-zero `item_index_count` when `SECTION_FLAG_ITEM_INDEX` is clear. |
| `truncated_input` | `TruncatedInput` | Input shorter than header, `file_length`, TOC, section header/body, varint, `Float64` bytes, empty token stream, or unclosed list. |
| `trailing_bytes` | `TrailingBytes` | File bytes past `file_length`, gap between sections, extra bytes after section payload end, or extra bytes after root S-exp finishes. |
| `checksum_mismatch` | `ChecksumMismatch` | `header_toc_sha256` mismatch or section `payload_sha256` mismatch. |
| `duplicate_section` | `DuplicateSection` | Two TOC entries share the same section name. |
| `unsorted_toc` | `UnsortedToc` | TOC entries are not in strictly ascending UTF-8 byte order by name. |
| `overlapping_sections` | `OverlappingSections` | Two section byte ranges intersect. |
| `out_of_bounds_offset` | `OutOfBoundsOffset` | Section `byte_offset < toc_end`, `byte_offset + byte_len` overflows `u64`, or exceeds `file_length`. |
| `limit_exceeded` | `LimitExceeded` | Exceeds `max_file_bytes`, `max_sections`, `max_strings`, `max_string_bytes`, `max_list_arity`, or `max_nodes`. |
| `invalid_string_table` | `InvalidStringTable` | `str_offsets[0] != 0`, non-monotonic offsets, or `str_offsets[S] != string_bytes_len`. |
| `invalid_utf8` | `InvalidUtf8` | Any string-table entry slice is not valid strict RFC 3629 UTF-8. |
| `string_index_out_of_bounds` | `StringIndexOutOfBounds` | Token references `str_id >= string_count`. |
| `integer_overflow` | `IntegerOverflow` | ULEB128 overflows `u64` (or `u32` for string index) or SLEB128 overflows `i128`. |
| `non_canonical_varint` | `NonCanonicalVarint` | Overlong ULEB128 or SLEB128 encoding. |
| `invalid_opcode` | `InvalidOpcode` | Reserved opcode byte `0xFC..=0xFF`. |
| `child_bounds_exceeded` | `ChildBoundsExceeded` | Sum of pending open-list children exceeds remaining bytes in `token_stream`. |
| `excessive_depth` | `ExcessiveDepth` | Entering a list when `open_lists == limits.max_depth`. |
| `invalid_item_index` | `InvalidItemIndex` | `ITEM_INDEX` offset out of range, non-increasing, or mismatched with actual depth-1/depth-2 token starts. |
| `signed_binary_forbidden` | `SignedBinaryForbidden` | Signing/envelope-layer refusal when attempting to sign or embed BFAB bytes under text v1 `+++ signature`. |

### 8.2 Signed-Under-Text-v1 Prohibition

`document-signing-v1.md` relies on UTF-8 physical-line scanning for `+++ signature` trailers and reversible newline stripping. Binary BFAB payloads can contain arbitrary bytes (`0x0A`, `0x2B`, `0x0D`, invalid UTF-8 sequences). Therefore:

- Signing APIs (`faber sign`, envelope builders) MUST refuse any input beginning with `b"BFAB"` with `signed_binary_forbidden`.
- Cache verification authenticates BFAB blobs via external manifest SHA-256 digests (`PayloadDigest { encoding: Bfab, .. }`), never inline `+++ signature` sections.
- `signed_binary_forbidden` is a signing/envelope-layer refusal rather than a raw container-decoder error. Passing a valid BFAB file with an appended `+++ signature` trailer directly to a BFAB container decoder instead fails step 1 of §8.3 with `trailing_bytes`.

### 8.3 Deterministic Validation Order

To ensure Rust (H3), pure Faber (H4), and Python reference readers report identical `BfabErrorKind` values on malformed input:

1. **Header pre-checks**: `len < 56` (`truncated_input`) -> `len > max_file_bytes` (`limit_exceeded`) -> `magic` (`bad_magic`) -> `format_version` (`unsupported_format_version`) -> `flags` (`unsupported_flags`) -> `reserved` (`invalid_header`) -> `section_count == 0` (`invalid_header`) -> `section_count > max_sections` (`limit_exceeded`) -> `file_length > max_file_bytes` (`limit_exceeded`) -> `file_length > len` (`truncated_input`) -> `toc_end > len` (`truncated_input`) -> `file_length < len` (`trailing_bytes`).
2. **Header + TOC checksum**: SHA-256(`file[0..24] || file[56..toc_end]`) vs `file[24..56]` (`checksum_mismatch`).
3. **TOC entries** (in five passes so error precedence is deterministic):
   1. Per entry: name length / ASCII grammar / zero padding (`invalid_header`), then `encoding_flags` reserved bits (`unsupported_flags`).
   2. Across entries in TOC order: equal name (`duplicate_section`), strictly decreasing name (`unsorted_toc`).
   3. Per entry: `byte_offset < toc_end`, `byte_offset + byte_len` overflows `u64`, or exceeds `file_length` (`out_of_bounds_offset`).
   4. Across entries sorted by `byte_offset`: intersecting half-open intervals (`overlapping_sections`).
   5. Contiguity: `TOC[0].byte_offset == toc_end`, each subsequent `byte_offset == prev_end`, and final `end == file_length` (`trailing_bytes`).
4. **Section payload** (for each sought or validated section):
   1. `payload_sha256` (`checksum_mismatch`).
   2. `byte_len < 20` (`truncated_input`).
   3. Section limits (`string_count`, `string_bytes_len` -> `limit_exceeded`); `item_index_count != 0` without flag (`invalid_header`); `token_stream_len == 0` (`truncated_input`); exact section length (`truncated_input` / `trailing_bytes`).
   4. `str_offsets` invariants (`invalid_string_table`) and per-entry strict UTF-8 (`invalid_utf8`).
   5. `item_index` range & strict monotonicity (`invalid_item_index`).
   6. Iterative token-stream decode checking per node: `max_nodes` (`limit_exceeded`), `invalid_opcode`, varint EOF/overflow/canonicality (`truncated_input` / `integer_overflow` / `non_canonical_varint`), `string_index_out_of_bounds`, and for lists in order: `max_list_arity` (`limit_exceeded`) -> `open_lists == limits.max_depth` (`excessive_depth`) -> `pending_children + arity > remaining` (`child_bounds_exceeded`). After decode completes, check EOF with open lists (`truncated_input`), trailing token bytes (`trailing_bytes`), and exact `item_index` match (`invalid_item_index`).

---

## 9. Cross-Reader Golden Vectors

Committed vectors live under [`docs/design/bfab-v1-vectors/`](bfab-v1-vectors/) with [`manifest.json`](bfab-v1-vectors/manifest.json) recording each vector's exact filename, byte length, SHA-256 digest, and expected decoded value or `BfabErrorKind`.

- **Lossless JSON value encoding** in `manifest.json`:
  - `{"kind": "list", "items": [...]}`
  - `{"kind": "sym", "value": "..."}` / `{"kind": "qsym", "value": "..."}` / `{"kind": "str", "value": "..."}`
  - `{"kind": "uint", "value": "<decimal>"}` / `{"kind": "int", "value": "<decimal>"}` (string-encoded to avoid IEEE-754 53-bit loss in JSON parsers)
  - `{"kind": "float", "bits_hex": "0x<16 lowercase hex>"}`
  - `{"kind": "bool", "value": true|false}` / `{"kind": "sbool", "value": true|false}` / `{"kind": "nil"}`
  - For the `valid-depth-1024-atom` boundary vector only, the section entry uses `root_shape: {"kind": "nested_unary", "depth": 1024, "leaf": {"kind": "nil"}}` instead of a 1024-deep nested JSON object so standard JSON parsers (such as default `serde_json` depth limits) can load `manifest.json` directly.
- **Reference validator & round-trip test suite**:
  ```sh
  python3 -B -m unittest -v emitters/wasm/tests/bfab_v1_vectors_test.py
  ```
- **Regenerating vectors** (deterministic byte-for-byte output):
  ```sh
  python3 -B emitters/wasm/tests/bfab_v1_vectors_test.py --generate
  ```
