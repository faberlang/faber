#!/usr/bin/env python3
"""Reference BFAB v1 codec, golden-vector generator, and conformance test suite.

Implements `docs/design/bfab-v1-spec.md` (#351) strictly with Python stdlib only.
No compiler, runtime, or plugin behavior is modified.

Usage:
  python3 -B -m unittest -v emitters/wasm/tests/bfab_v1_vectors_test.py
  python3 -B emitters/wasm/tests/bfab_v1_vectors_test.py --generate
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import pathlib
import re
import struct
import sys
from typing import Any
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
VECTORS_DIR = REPO_ROOT / "docs" / "design" / "bfab-v1-vectors"
MANIFEST_PATH = VECTORS_DIR / "manifest.json"

MAGIC = b"BFAB"
FORMAT_VERSION = 1
HEADER_SIZE = 56
TOC_ENTRY_SIZE = 72
SECTION_FLAG_ITEM_INDEX = 0x0000_0001
SECTION_NAME_RE = re.compile(rb"^[a-z][a-z0-9._-]{0,14}$")

# Opcodes (all 256 byte values assigned per spec section 6.2).
OP_LIST_SMALL_MAX = 0x1F
OP_UINT_SMALL_BASE = 0x20
OP_UINT_SMALL_MAX = 0x2F
OP_UINT14_BASE = 0x30
OP_UINT14_MAX = 0x6F
OP_SYM_INLINE_BASE = 0x70
OP_SYM_INLINE_MAX = 0xEF
OP_LIST_VARINT = 0xF0
OP_SYM_VARINT = 0xF1
OP_QUOTED_SYM = 0xF2
OP_STR = 0xF3
OP_UINT_VARINT = 0xF4
OP_INT_VARINT = 0xF5
OP_FLOAT64 = 0xF6
OP_BOOL_FALSE = 0xF7
OP_BOOL_TRUE = 0xF8
OP_SHORT_BOOL_FALSE = 0xF9
OP_SHORT_BOOL_TRUE = 0xFA
OP_NIL = 0xFB

U32_MAX = (1 << 32) - 1
U64_MAX = (1 << 64) - 1
I128_MIN = -(1 << 127)
I128_MAX = (1 << 127) - 1

ERROR_KINDS = frozenset(
    {
        "bad_magic",
        "unsupported_format_version",
        "unsupported_flags",
        "invalid_header",
        "truncated_input",
        "trailing_bytes",
        "checksum_mismatch",
        "duplicate_section",
        "unsorted_toc",
        "overlapping_sections",
        "out_of_bounds_offset",
        "limit_exceeded",
        "invalid_string_table",
        "invalid_utf8",
        "string_index_out_of_bounds",
        "integer_overflow",
        "non_canonical_varint",
        "invalid_opcode",
        "child_bounds_exceeded",
        "excessive_depth",
        "invalid_item_index",
        "signed_binary_forbidden",
    }
)


@dataclass(frozen=True)
class BfabLimits:
    max_file_bytes: int = 268_435_456
    max_sections: int = 64
    max_strings: int = 4_194_304
    max_string_bytes: int = 134_217_728
    max_list_arity: int = 1_048_576
    max_depth: int = 1024
    max_nodes: int = 33_554_432

    def to_dict(self) -> dict[str, int]:
        return {
            "max_file_bytes": self.max_file_bytes,
            "max_sections": self.max_sections,
            "max_strings": self.max_strings,
            "max_string_bytes": self.max_string_bytes,
            "max_list_arity": self.max_list_arity,
            "max_depth": self.max_depth,
            "max_nodes": self.max_nodes,
        }


DEFAULT_LIMITS = BfabLimits()


class BfabError(Exception):
    def __init__(self, kind: str, message: str) -> None:
        if kind not in ERROR_KINDS:
            raise ValueError(f"unknown BfabErrorKind: {kind!r}")
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


# ---------------------------------------------------------------------------
# Lossless JSON value constructors (spec section 9)
# ---------------------------------------------------------------------------


def v_list(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"kind": "list", "items": items}


def v_sym(text: str) -> dict[str, Any]:
    return {"kind": "sym", "value": text}


def v_qsym(text: str) -> dict[str, Any]:
    return {"kind": "qsym", "value": text}


def v_str(text: str) -> dict[str, Any]:
    return {"kind": "str", "value": text}


def v_uint(value: int) -> dict[str, Any]:
    if not (0 <= value <= U64_MAX):
        raise ValueError(f"uint out of range: {value}")
    return {"kind": "uint", "value": str(value)}


def v_int(value: int) -> dict[str, Any]:
    if not (I128_MIN <= value <= I128_MAX):
        raise ValueError(f"int out of range: {value}")
    return {"kind": "int", "value": str(value)}


def v_float_bits(bits: int) -> dict[str, Any]:
    if not (0 <= bits <= U64_MAX):
        raise ValueError(f"float64 bits out of range: {bits:#x}")
    return {"kind": "float", "bits_hex": f"0x{bits:016x}"}


def v_float(value: float) -> dict[str, Any]:
    (bits,) = struct.unpack("<Q", struct.pack("<d", value))
    return v_float_bits(bits)


def v_bool(value: bool) -> dict[str, Any]:
    return {"kind": "bool", "value": bool(value)}


def v_sbool(value: bool) -> dict[str, Any]:
    return {"kind": "sbool", "value": bool(value)}


def v_nil() -> dict[str, Any]:
    return {"kind": "nil"}


# ---------------------------------------------------------------------------
# Strict LEB128 codecs (spec section 6.4)
# ---------------------------------------------------------------------------


def encode_uleb128(value: int) -> bytes:
    if not (0 <= value <= U64_MAX):
        raise ValueError(f"ULEB128 value out of u64 range: {value}")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value != 0:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def decode_uleb128(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    start = pos
    while True:
        if pos >= len(buf):
            raise BfabError("truncated_input", "EOF inside ULEB128")
        byte = buf[pos]
        pos += 1
        index = pos - start
        if index == 10:
            if byte not in (0x00, 0x01):
                raise BfabError("integer_overflow", "ULEB128 overflows u64")
            result |= byte << shift
            if byte == 0x00:
                raise BfabError("non_canonical_varint", "overlong 10-byte ULEB128")
            return result, pos
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            if index > 1 and byte == 0x00:
                raise BfabError("non_canonical_varint", "redundant trailing zero in ULEB128")
            return result, pos
        shift += 7


def encode_sleb128(value: int) -> bytes:
    if not (I128_MIN <= value <= I128_MAX):
        raise ValueError(f"SLEB128 value out of i128 range: {value}")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        sign_set = (byte & 0x40) != 0
        if (value == 0 and not sign_set) or (value == -1 and sign_set):
            out.append(byte)
            return bytes(out)
        out.append(byte | 0x80)


def decode_sleb128(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    start = pos
    prev = 0
    while True:
        if pos >= len(buf):
            raise BfabError("truncated_input", "EOF inside SLEB128")
        byte = buf[pos]
        pos += 1
        index = pos - start
        if index == 19:
            if byte not in (0x00, 0x01, 0x7E, 0x7F):
                raise BfabError("integer_overflow", "SLEB128 overflows i128")
            result |= (byte & 0x7F) << shift
            if byte & 0x40:
                result -= 1 << (shift + 7)
            if (byte == 0x00 and (prev & 0x40) == 0) or (
                byte == 0x7F and (prev & 0x40) != 0
            ):
                raise BfabError("non_canonical_varint", "redundant sign extension in SLEB128")
            return result, pos
        result |= (byte & 0x7F) << shift
        shift += 7
        if (byte & 0x80) == 0:
            if index > 1 and (
                (byte == 0x00 and (prev & 0x40) == 0)
                or (byte == 0x7F and (prev & 0x40) != 0)
            ):
                raise BfabError("non_canonical_varint", "redundant sign extension in SLEB128")
            if byte & 0x40:
                result -= 1 << shift
            return result, pos
        prev = byte


# ---------------------------------------------------------------------------
# Encoder (spec sections 3, 4, 5, 6)
# ---------------------------------------------------------------------------


def _sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _header_toc_digest(header_prefix_24: bytes, toc_bytes: bytes) -> bytes:
    return _sha256(header_prefix_24 + toc_bytes)


def _pack_section_name(name: str) -> tuple[int, bytes]:
    raw = name.encode("ascii")
    if not SECTION_NAME_RE.match(raw):
        raise ValueError(f"invalid section name: {name!r}")
    return len(raw), raw + b"\x00" * (15 - len(raw))


def build_string_table(root: dict[str, Any]) -> tuple[list[str], dict[str, int]]:
    """Deterministic per-section interning order (spec section 5)."""
    bare_counts: dict[str, int] = {}
    other_strings: set[str] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        kind = node["kind"]
        if kind == "list":
            items = node["items"]
            for idx in range(len(items) - 1, -1, -1):
                stack.append(items[idx])
        elif kind == "sym":
            text = node["value"]
            bare_counts[text] = bare_counts.get(text, 0) + 1
        elif kind in ("qsym", "str"):
            other_strings.add(node["value"])

    group1 = sorted(bare_counts.keys(), key=lambda s: (-bare_counts[s], s.encode("utf-8")))
    bare_set = set(bare_counts.keys())
    group2 = sorted((s for s in other_strings if s not in bare_set), key=lambda s: s.encode("utf-8"))
    table = group1 + group2
    index = {text: idx for idx, text in enumerate(table)}
    return table, index


def encode_token_stream(
    root: dict[str, Any], str_index: dict[str, int]
) -> tuple[bytes, list[int]]:
    """Encode one root value iteratively and collect depth-1/depth-2 token start offsets."""
    out = bytearray()
    item_index: list[int] = []
    # Stack entries are (node, depth).
    stack: list[tuple[dict[str, Any], int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth in (1, 2):
            item_index.append(len(out))
        kind = node["kind"]
        if kind == "list":
            items = node["items"]
            arity = len(items)
            if arity <= OP_LIST_SMALL_MAX:
                out.append(arity)
            else:
                out.append(OP_LIST_VARINT)
                out.extend(encode_uleb128(arity))
            for idx in range(arity - 1, -1, -1):
                stack.append((items[idx], depth + 1))
        elif kind == "sym":
            sid = str_index[node["value"]]
            if sid <= 127:
                out.append(OP_SYM_INLINE_BASE + sid)
            else:
                out.append(OP_SYM_VARINT)
                out.extend(encode_uleb128(sid))
        elif kind == "qsym":
            out.append(OP_QUOTED_SYM)
            out.extend(encode_uleb128(str_index[node["value"]]))
        elif kind == "str":
            out.append(OP_STR)
            out.extend(encode_uleb128(str_index[node["value"]]))
        elif kind == "uint":
            val = int(node["value"])
            if val <= 15:
                out.append(OP_UINT_SMALL_BASE + val)
            elif val <= 16_383:
                out.append(OP_UINT14_BASE + (val >> 8))
                out.append(val & 0xFF)
            else:
                out.append(OP_UINT_VARINT)
                out.extend(encode_uleb128(val))
        elif kind == "int":
            out.append(OP_INT_VARINT)
            out.extend(encode_sleb128(int(node["value"])))
        elif kind == "float":
            bits = int(node["bits_hex"], 16)
            out.append(OP_FLOAT64)
            out.extend(struct.pack("<Q", bits))
        elif kind == "bool":
            out.append(OP_BOOL_TRUE if node["value"] else OP_BOOL_FALSE)
        elif kind == "sbool":
            out.append(OP_SHORT_BOOL_TRUE if node["value"] else OP_SHORT_BOOL_FALSE)
        elif kind == "nil":
            out.append(OP_NIL)
        else:
            raise ValueError(f"unknown value kind: {kind!r}")
    return bytes(out), item_index


def encode_section_payload(
    strings: list[str],
    token_stream: bytes,
    item_index: list[int] | None = None,
) -> bytes:
    str_offsets = [0]
    str_data = bytearray()
    for s in strings:
        encoded = s.encode("utf-8")
        str_data.extend(encoded)
        str_offsets.append(len(str_data))
    idx_list = item_index if item_index is not None else []
    header = struct.pack(
        "<IIII",
        len(strings),
        len(str_data),
        len(token_stream),
        len(idx_list),
    )
    offsets_bytes = struct.pack(f"<{len(str_offsets)}I", *str_offsets)
    index_bytes = struct.pack(f"<{len(idx_list)}I", *idx_list) if idx_list else b""
    return header + offsets_bytes + bytes(str_data) + token_stream + index_bytes


def encode_section(
    root: dict[str, Any], *, include_item_index: bool = False
) -> tuple[bytes, int, list[str], list[int]]:
    strings, str_index = build_string_table(root)
    token_stream, item_index = encode_token_stream(root, str_index)
    flags = SECTION_FLAG_ITEM_INDEX if include_item_index else 0
    payload = encode_section_payload(
        strings,
        token_stream,
        item_index if include_item_index else None,
    )
    return payload, flags, strings, item_index if include_item_index else []


def encode_container_raw(
    sections: list[tuple[str, int, int, bytes]],
    *,
    format_version: int = FORMAT_VERSION,
    header_flags: int = 0,
    reserved: int = 0,
    sort_toc: bool = True,
) -> bytes:
    ordered = sorted(sections, key=lambda item: item[0].encode("ascii")) if sort_toc else list(sections)
    toc_end = HEADER_SIZE + len(ordered) * TOC_ENTRY_SIZE
    cursor = toc_end
    toc_parts: list[bytes] = []
    payload_parts: list[bytes] = []
    for name, tier_schema_version, encoding_flags, payload in ordered:
        name_len, padded_name = _pack_section_name(name)
        toc_parts.append(
            struct.pack(
                "<B15sIIQQ32s",
                name_len,
                padded_name,
                tier_schema_version,
                encoding_flags,
                cursor,
                len(payload),
                _sha256(payload),
            )
        )
        payload_parts.append(payload)
        cursor += len(payload)
    toc_bytes = b"".join(toc_parts)
    header_prefix = struct.pack(
        "<4sHHIIQ",
        MAGIC,
        format_version,
        header_flags,
        len(ordered),
        reserved,
        cursor,
    )
    return header_prefix + _header_toc_digest(header_prefix, toc_bytes) + toc_bytes + b"".join(payload_parts)


def encode_container(
    specs: list[tuple[str, int, dict[str, Any], bool]],
) -> tuple[bytes, list[dict[str, Any]]]:
    """Encode (name, tier_schema_version, root, include_item_index) tuples."""
    raw_sections: list[tuple[str, int, int, bytes]] = []
    meta_by_name: list[dict[str, Any]] = []
    for name, tier_schema_version, root, include_item_index in sorted(
        specs, key=lambda item: item[0].encode("ascii")
    ):
        payload, flags, strings, item_index = encode_section(
            root, include_item_index=include_item_index
        )
        raw_sections.append((name, tier_schema_version, flags, payload))
        meta_by_name.append(
            {
                "name": name,
                "tier_schema_version": tier_schema_version,
                "encoding_flags": flags,
                "string_table": strings,
                "item_index": item_index,
                "root": root,
            }
        )
    return encode_container_raw(raw_sections, sort_toc=False), meta_by_name


# ---------------------------------------------------------------------------
# Strict Decoder (spec section 8.3 exact validation order)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TocEntry:
    name: str
    tier_schema_version: int
    encoding_flags: int
    byte_offset: int
    byte_len: int
    payload_sha256: bytes


@dataclass(frozen=True)
class DecodedSection:
    entry: TocEntry
    strings: list[str]
    item_index: list[int]
    root: dict[str, Any]


@dataclass(frozen=True)
class DecodedContainer:
    format_version: int
    sections: list[DecodedSection]


def guard_text_signing_v1(data: bytes) -> None:
    """Text v1 signing/envelope guard (spec section 8.2)."""
    if data.startswith(MAGIC):
        raise BfabError("signed_binary_forbidden", "BFAB binary bytes must not be signed under text v1")


def _parse_header_and_toc(data: bytes, limits: BfabLimits) -> tuple[int, list[TocEntry]]:
    total_len = len(data)
    # Step 1: Header pre-checks.
    if total_len < HEADER_SIZE:
        raise BfabError("truncated_input", "input shorter than 56-byte header")
    if total_len > limits.max_file_bytes:
        raise BfabError("limit_exceeded", "input exceeds max_file_bytes")
    magic, format_version, flags, section_count, reserved, file_length = struct.unpack_from(
        "<4sHHIIQ", data, 0
    )
    if magic != MAGIC:
        raise BfabError("bad_magic", "header magic is not BFAB")
    if format_version != FORMAT_VERSION:
        raise BfabError("unsupported_format_version", f"unsupported format_version {format_version}")
    if flags != 0:
        raise BfabError("unsupported_flags", f"unsupported header flags {flags:#x}")
    if reserved != 0:
        raise BfabError("invalid_header", "non-zero header reserved field")
    if section_count == 0:
        raise BfabError("invalid_header", "section_count must be >= 1")
    if section_count > limits.max_sections:
        raise BfabError("limit_exceeded", "section_count exceeds max_sections")
    if file_length > limits.max_file_bytes:
        raise BfabError("limit_exceeded", "header file_length exceeds max_file_bytes")
    if file_length > total_len:
        raise BfabError("truncated_input", "file shorter than header file_length")
    toc_end = HEADER_SIZE + section_count * TOC_ENTRY_SIZE
    if toc_end > total_len:
        raise BfabError("truncated_input", "file shorter than header + TOC")
    if file_length < total_len:
        raise BfabError("trailing_bytes", "file has trailing bytes past header file_length")

    # Step 2: Header + TOC SHA-256.
    stored_digest = data[24:56]
    computed_digest = _header_toc_digest(data[0:24], data[HEADER_SIZE:toc_end])
    if computed_digest != stored_digest:
        raise BfabError("checksum_mismatch", "header_toc_sha256 mismatch")

    # Step 3: TOC entries in five deterministic passes.
    entries: list[TocEntry] = []
    # Pass 1: name grammar + encoding_flags.
    for i in range(section_count):
        base = HEADER_SIZE + i * TOC_ENTRY_SIZE
        name_len, raw_name, tier_schema, encoding_flags, byte_offset, byte_len, payload_sha = (
            struct.unpack_from("<B15sIIQQ32s", data, base)
        )
        if not (1 <= name_len <= 15):
            raise BfabError("invalid_header", "TOC name_len out of range")
        name_bytes = raw_name[:name_len]
        if not SECTION_NAME_RE.match(name_bytes):
            raise BfabError("invalid_header", "TOC section name fails ASCII grammar")
        if any(b != 0 for b in raw_name[name_len:]):
            raise BfabError("invalid_header", "non-zero padding byte in TOC name")
        if (encoding_flags & ~SECTION_FLAG_ITEM_INDEX) != 0:
            raise BfabError("unsupported_flags", f"unsupported TOC encoding_flags {encoding_flags:#x}")
        entries.append(
            TocEntry(
                name=name_bytes.decode("ascii"),
                tier_schema_version=tier_schema,
                encoding_flags=encoding_flags,
                byte_offset=byte_offset,
                byte_len=byte_len,
                payload_sha256=payload_sha,
            )
        )

    # Pass 2: duplicate / strict ascending sort order.
    for i in range(1, len(entries)):
        prev_name = entries[i - 1].name.encode("ascii")
        curr_name = entries[i].name.encode("ascii")
        if curr_name == prev_name:
            raise BfabError("duplicate_section", f"duplicate section {entries[i].name!r}")
        if curr_name < prev_name:
            raise BfabError("unsorted_toc", f"TOC out of order at {entries[i].name!r}")

    # Pass 3: range bounds and u64 overflow.
    for entry in entries:
        if entry.byte_offset < toc_end:
            raise BfabError("out_of_bounds_offset", f"section {entry.name!r} starts before toc_end")
        end = entry.byte_offset + entry.byte_len
        if end > U64_MAX or end > file_length:
            raise BfabError("out_of_bounds_offset", f"section {entry.name!r} exceeds file_length or overflows u64")

    # Pass 4: interval overlap.
    by_offset = sorted(entries, key=lambda e: (e.byte_offset, e.byte_len))
    for i in range(1, len(by_offset)):
        prev_end = by_offset[i - 1].byte_offset + by_offset[i - 1].byte_len
        if prev_end > by_offset[i].byte_offset:
            raise BfabError("overlapping_sections", f"sections overlap near {by_offset[i].name!r}")

    # Pass 5: exact contiguity.
    cursor = toc_end
    for entry in entries:
        if entry.byte_offset != cursor:
            raise BfabError("trailing_bytes", f"gap before section {entry.name!r}")
        cursor += entry.byte_len
    if cursor != file_length:
        raise BfabError("trailing_bytes", "unreferenced bytes after final section")

    return format_version, entries


def _parse_section_tables(
    entry: TocEntry, payload: bytes, limits: BfabLimits
) -> tuple[list[str], bytes, list[int]]:
    # Step 4.1: payload_sha256.
    if _sha256(payload) != entry.payload_sha256:
        raise BfabError("checksum_mismatch", f"payload_sha256 mismatch for section {entry.name!r}")
    # Step 4.2: minimum section length.
    byte_len = len(payload)
    if byte_len < 20:
        raise BfabError("truncated_input", "section payload shorter than 20 bytes")
    # Step 4.3: section header limits and exact length law.
    string_count, string_bytes_len, token_stream_len, item_index_count = struct.unpack_from(
        "<IIII", payload, 0
    )
    if string_count > limits.max_strings:
        raise BfabError("limit_exceeded", "string_count exceeds max_strings")
    if string_bytes_len > limits.max_string_bytes:
        raise BfabError("limit_exceeded", "string_bytes_len exceeds max_string_bytes")
    has_index = (entry.encoding_flags & SECTION_FLAG_ITEM_INDEX) != 0
    if item_index_count != 0 and not has_index:
        raise BfabError("invalid_header", "item_index_count non-zero without SECTION_FLAG_ITEM_INDEX")
    if token_stream_len == 0:
        raise BfabError("truncated_input", "token_stream_len is 0")
    offsets_len = (string_count + 1) * 4
    expected_len = 16 + offsets_len + string_bytes_len + token_stream_len + item_index_count * 4
    if expected_len > byte_len:
        raise BfabError("truncated_input", "section payload shorter than expected_len")
    if expected_len < byte_len:
        raise BfabError("trailing_bytes", "section payload has trailing bytes past expected_len")

    # Step 4.4: str_offsets invariants + per-entry strict UTF-8.
    str_offsets = struct.unpack_from(f"<{string_count + 1}I", payload, 16)
    if str_offsets[0] != 0:
        raise BfabError("invalid_string_table", "str_offsets[0] != 0")
    for i in range(string_count):
        if str_offsets[i] > str_offsets[i + 1]:
            raise BfabError("invalid_string_table", f"non-monotonic str_offsets at {i}")
    if str_offsets[string_count] != string_bytes_len:
        raise BfabError("invalid_string_table", "str_offsets[S] != string_bytes_len")

    data_start = 16 + offsets_len
    str_data = payload[data_start : data_start + string_bytes_len]
    strings: list[str] = []
    for i in range(string_count):
        raw_entry = str_data[str_offsets[i] : str_offsets[i + 1]]
        try:
            strings.append(raw_entry.decode("utf-8", errors="strict"))
        except UnicodeDecodeError as exc:
            raise BfabError("invalid_utf8", f"invalid UTF-8 in string entry {i}: {exc}") from exc

    stream_start = data_start + string_bytes_len
    token_stream = payload[stream_start : stream_start + token_stream_len]

    # Step 4.5: item_index range and strict monotonicity.
    idx_start = stream_start + token_stream_len
    item_index: list[int] = []
    if item_index_count > 0:
        raw_index = struct.unpack_from(f"<{item_index_count}I", payload, idx_start)
        prev = -1
        for offset in raw_index:
            if offset >= token_stream_len:
                raise BfabError("invalid_item_index", f"item_index offset {offset} >= token_stream_len")
            if offset <= prev:
                raise BfabError("invalid_item_index", "item_index is not strictly increasing")
            prev = offset
            item_index.append(offset)

    return strings, token_stream, item_index


def _decode_one_value(
    token_stream: bytes,
    start_pos: int,
    strings: list[str],
    limits: BfabLimits,
    *,
    collect_index: bool,
) -> tuple[dict[str, Any], int, list[int]]:
    """Iteratively decode one complete S-expression starting at `start_pos`."""
    stream_len = len(token_stream)
    pos = start_pos
    string_count = len(strings)
    nodes = 0
    pending_children = 0
    observed_index: list[int] = []
    # Stack of [items_list, remaining_arity].
    stack: list[list[Any]] = []
    root: dict[str, Any] | None = None

    while True:
        if pos >= stream_len:
            raise BfabError("truncated_input", "EOF before completing S-expression")
        depth = len(stack)
        if collect_index and depth in (1, 2):
            observed_index.append(pos)

        nodes += 1
        if nodes > limits.max_nodes:
            raise BfabError("limit_exceeded", "decoded node count exceeds max_nodes")

        opcode = token_stream[pos]
        pos += 1
        if depth > 0:
            pending_children -= 1

        # List opcodes.
        if opcode <= OP_LIST_SMALL_MAX or opcode == OP_LIST_VARINT:
            if opcode <= OP_LIST_SMALL_MAX:
                arity = opcode
            else:
                arity, pos = decode_uleb128(token_stream, pos)
            if arity > limits.max_list_arity:
                raise BfabError("limit_exceeded", "list arity exceeds max_list_arity")
            if depth == limits.max_depth:
                raise BfabError("excessive_depth", "nesting exceeds max_depth")
            remaining_bytes = stream_len - pos
            if pending_children + arity > remaining_bytes:
                raise BfabError("child_bounds_exceeded", "pending children exceed remaining bytes")
            if arity == 0:
                val: dict[str, Any] | None = v_list([])
            else:
                pending_children += arity
                stack.append([[], arity])
                val = None
        elif OP_UINT_SMALL_BASE <= opcode <= OP_UINT_SMALL_MAX:
            val = v_uint(opcode - OP_UINT_SMALL_BASE)
        elif OP_UINT14_BASE <= opcode <= OP_UINT14_MAX:
            if pos >= stream_len:
                raise BfabError("truncated_input", "EOF inside Uint14 operand")
            lo = token_stream[pos]
            pos += 1
            val = v_uint(((opcode - OP_UINT14_BASE) << 8) | lo)
        elif OP_SYM_INLINE_BASE <= opcode <= OP_SYM_INLINE_MAX:
            sid = opcode - OP_SYM_INLINE_BASE
            if sid >= string_count:
                raise BfabError("string_index_out_of_bounds", f"SymInline {sid} >= {string_count}")
            val = v_sym(strings[sid])
        elif opcode in (OP_SYM_VARINT, OP_QUOTED_SYM, OP_STR):
            sid, pos = decode_uleb128(token_stream, pos)
            if sid > U32_MAX:
                raise BfabError("integer_overflow", "string index overflows u32")
            if sid >= string_count:
                raise BfabError("string_index_out_of_bounds", f"string index {sid} >= {string_count}")
            if opcode == OP_SYM_VARINT:
                val = v_sym(strings[sid])
            elif opcode == OP_QUOTED_SYM:
                val = v_qsym(strings[sid])
            else:
                val = v_str(strings[sid])
        elif opcode == OP_UINT_VARINT:
            uint_val, pos = decode_uleb128(token_stream, pos)
            val = v_uint(uint_val)
        elif opcode == OP_INT_VARINT:
            int_val, pos = decode_sleb128(token_stream, pos)
            val = v_int(int_val)
        elif opcode == OP_FLOAT64:
            if pos + 8 > stream_len:
                raise BfabError("truncated_input", "EOF inside Float64 operand")
            (bits,) = struct.unpack_from("<Q", token_stream, pos)
            pos += 8
            val = v_float_bits(bits)
        elif opcode == OP_BOOL_FALSE:
            val = v_bool(False)
        elif opcode == OP_BOOL_TRUE:
            val = v_bool(True)
        elif opcode == OP_SHORT_BOOL_FALSE:
            val = v_sbool(False)
        elif opcode == OP_SHORT_BOOL_TRUE:
            val = v_sbool(True)
        elif opcode == OP_NIL:
            val = v_nil()
        else:
            raise BfabError("invalid_opcode", f"reserved opcode {opcode:#04x}")

        if val is not None:
            while True:
                if not stack:
                    root = val
                    return root, pos, observed_index
                frame = stack[-1]
                frame[0].append(val)
                frame[1] -= 1
                if frame[1] > 0:
                    break
                stack.pop()
                val = v_list(frame[0])


def _decode_section(entry: TocEntry, payload: bytes, limits: BfabLimits) -> DecodedSection:
    strings, token_stream, item_index = _parse_section_tables(entry, payload, limits)
    has_index = (entry.encoding_flags & SECTION_FLAG_ITEM_INDEX) != 0
    root, end_pos, observed_index = _decode_one_value(
        token_stream, 0, strings, limits, collect_index=has_index
    )
    if end_pos < len(token_stream):
        raise BfabError("trailing_bytes", "trailing bytes after root S-expression")
    if has_index and observed_index != item_index:
        raise BfabError("invalid_item_index", "item_index does not match depth-1/depth-2 token starts")
    return DecodedSection(entry=entry, strings=strings, item_index=item_index, root=root)


def decode_container(data: bytes, limits: BfabLimits = DEFAULT_LIMITS) -> DecodedContainer:
    format_version, entries = _parse_header_and_toc(data, limits)
    sections = [
        _decode_section(entry, data[entry.byte_offset : entry.byte_offset + entry.byte_len], limits)
        for entry in entries
    ]
    return DecodedContainer(format_version=format_version, sections=sections)


def decode_section_by_name(
    data: bytes, name: str, limits: BfabLimits = DEFAULT_LIMITS
) -> DecodedSection | None:
    """Binary-search TOC and hash/decode only the sought section."""
    _, entries = _parse_header_and_toc(data, limits)
    target = name.encode("ascii")
    lo = 0
    hi = len(entries) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        curr = entries[mid].name.encode("ascii")
        if curr == target:
            entry = entries[mid]
            payload = data[entry.byte_offset : entry.byte_offset + entry.byte_len]
            return _decode_section(entry, payload, limits)
        if curr < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return None


def decode_item_at(
    data: bytes, section_name: str, item_pos: int, limits: BfabLimits = DEFAULT_LIMITS
) -> dict[str, Any]:
    """Direct-seek decode of one indexed subtree using ITEM_INDEX."""
    _, entries = _parse_header_and_toc(data, limits)
    entry = next((e for e in entries if e.name == section_name), None)
    if entry is None:
        raise KeyError(section_name)
    payload = data[entry.byte_offset : entry.byte_offset + entry.byte_len]
    strings, token_stream, item_index = _parse_section_tables(entry, payload, limits)
    offset = item_index[item_pos]
    subtree, _, _ = _decode_one_value(token_stream, offset, strings, limits, collect_index=False)
    return subtree


# ---------------------------------------------------------------------------
# Golden Vector Definitions
# ---------------------------------------------------------------------------


def _nested_unary(depth: int, leaf: dict[str, Any]) -> dict[str, Any]:
    node = leaf
    for _ in range(depth):
        node = v_list([node])
    return node


def _nested_unary_token_stream(depth: int, leaf_bytes: bytes) -> bytes:
    # Each unary list is ListSmall(1) = 0x01.
    return (b"\x01" * depth) + leaf_bytes


def _single_section_container(
    name: str,
    tier_schema: int,
    encoding_flags: int,
    payload: bytes,
) -> bytes:
    return encode_container_raw([(name, tier_schema, encoding_flags, payload)], sort_toc=False)


def _rewrite_header_checksum(buf: bytearray) -> bytes:
    section_count = struct.unpack_from("<I", buf, 8)[0]
    toc_end = HEADER_SIZE + section_count * TOC_ENTRY_SIZE
    digest = _header_toc_digest(bytes(buf[0:24]), bytes(buf[HEADER_SIZE:toc_end]))
    buf[24:56] = digest
    return bytes(buf)


def build_golden_vectors() -> tuple[dict[str, bytes], dict[str, Any]]:
    files: dict[str, bytes] = {}
    entries: list[dict[str, Any]] = []

    def add_valid(name: str, specs: list[tuple[str, int, dict[str, Any], bool]]) -> None:
        filename = f"{name}.bfab"
        blob, section_meta = encode_container(specs)
        files[filename] = blob
        entries.append(
            {
                "name": name,
                "file": filename,
                "expect": "valid",
                "byte_len": len(blob),
                "sha256": _sha256(blob).hex(),
                "sections": section_meta,
            }
        )

    def add_invalid(
        name: str,
        blob: bytes,
        error_kind: str,
        description: str,
        *,
        scope: str = "container",
        container_error_kind: str | None = None,
    ) -> None:
        filename = f"{name}.bfab"
        files[filename] = blob
        entry: dict[str, Any] = {
            "name": name,
            "file": filename,
            "expect": "error",
            "scope": scope,
            "error_kind": error_kind,
            "byte_len": len(blob),
            "sha256": _sha256(blob).hex(),
            "description": description,
        }
        if container_error_kind is not None:
            entry["container_error_kind"] = container_error_kind
        entries.append(entry)

    # --- Valid vectors ---

    # 1. Minimal container (empty string table, single #nil atom).
    add_valid("valid-minimal-nil", [("hir", 168, v_nil(), False)])

    # 2. All opcodes, atom identity distinctions, u64/i128 extremes, signed zero, NaN payloads.
    list_32 = v_list([v_uint(i) for i in range(32)])
    # Ensure at least 129 unique bare symbols so SymVarint(128) is exercised.
    extra_syms = v_list([v_sym(f"s{i:03d}") for i in range(130)])
    all_atoms_root = v_list(
        [
            v_sym("all-atoms"),
            v_list([]),
            list_32,
            # Distinctness pairs: +1 vs 1, +0 vs 0, |1| vs 1, |+1| vs +1, "1" vs 1.
            v_list([v_uint(1), v_int(1), v_qsym("1"), v_qsym("+1"), v_str("1")]),
            v_list([v_uint(0), v_int(0)]),
            # Distinctness pairs: long bool vs short bool vs nil.
            v_list([v_bool(True), v_bool(False), v_sbool(True), v_sbool(False), v_nil()]),
            # Quoted symbols & strings.
            v_list(
                [
                    v_qsym(""),
                    v_qsym("+++"),
                    v_qsym("with space"),
                    v_qsym("a\nb\x00c"),
                    v_qsym("lambda-λ"),
                    v_str(""),
                    v_str("hello"),
                    v_str("line1\nline2\r\t\"\\\x00"),
                    v_str("utf8-λ🚀"),
                ]
            ),
            # Unsigned integer opcode boundaries (UintSmall, Uint14, UintVarint).
            v_list(
                [
                    v_uint(0),
                    v_uint(15),
                    v_uint(16),
                    v_uint(128),
                    v_uint(16_383),
                    v_uint(16_384),
                    v_uint(U32_MAX),
                    v_uint(U64_MAX),
                ]
            ),
            # Signed i128 boundaries.
            v_list(
                [
                    v_int(0),
                    v_int(1),
                    v_int(-1),
                    v_int(63),
                    v_int(64),
                    v_int(-64),
                    v_int(-65),
                    v_int(1 << 64),
                    v_int(-(1 << 63)),
                    v_int(I128_MAX),
                    v_int(I128_MIN),
                ]
            ),
            # IEEE-754 binary64 bit preservation: +0.0, -0.0, subnormal, infinities, NaN payloads.
            v_list(
                [
                    v_float_bits(0x0000_0000_0000_0000),  # +0.0
                    v_float_bits(0x8000_0000_0000_0000),  # -0.0
                    v_float(1.5),
                    v_float_bits(0x0000_0000_0000_0001),  # min positive subnormal
                    v_float_bits(0x7FF0_0000_0000_0000),  # +inf
                    v_float_bits(0xFFF0_0000_0000_0000),  # -inf
                    v_float_bits(0x7FF8_0000_0000_0000),  # canonical quiet NaN
                    v_float_bits(0xFFF8_0123_4567_89AB),  # negative quiet NaN w/ payload
                    v_float_bits(0x7FF0_0000_0000_0042),  # signaling NaN w/ payload
                ]
            ),
            extra_syms,
        ]
    )
    add_valid("valid-all-atoms", [("hir", 168, all_atoms_root, False)])

    # 3. Multi-section with independent tier schema versions, per-section tables, and ITEM_INDEX.
    air_root = v_list([v_sym("air"), v_sym("span"), v_uint(10)])
    hir_root = v_list(
        [
            v_sym("hir"),
            v_list([v_sym("fn"), v_str("main"), v_list([v_sym("span"), v_uint(1), v_uint(42)])]),
            v_list([v_sym("span"), v_uint(2), v_uint(300)]),
            v_nil(),
        ]
    )
    lir_root = v_list([v_sym("lir"), v_uint(7), v_sym("span"), v_sym("ret")])
    add_valid(
        "valid-multisection-index",
        [
            ("air", 1, air_root, False),
            ("hir", 168, hir_root, True),
            ("lir", 1, lir_root, False),
        ],
    )

    # 4. Deterministic interning order (Group 1 freq desc + byte asc tie-break, Group 2 byte asc).
    intern_root = v_list(
        [
            v_sym("zeta"),
            v_sym("beta"),
            v_sym("alpha"),
            v_sym("beta"),
            v_sym("alpha"),
            v_sym("hot"),
            v_sym("hot"),
            v_sym("hot"),
            v_qsym("alpha"),  # shared with bare symbol slot
            v_str("hot"),  # shared with bare symbol slot
            v_str("z-str"),
            v_qsym("a-qsym"),
            v_str("m-str"),
        ]
    )
    add_valid("valid-intern-order", [("hir", 168, intern_root, False)])

    # 5. Exact MAX_DEPTH boundary (1024 nested unary lists wrapping #nil).
    # Store compact root_shape in manifest.json so JSON parsers with bounded recursion
    # (e.g. default serde_json depth 128) can load the manifest directly.
    depth_1024_blob, depth_1024_meta = encode_container(
        [("hir", 168, _nested_unary(1024, v_nil()), False)]
    )
    depth_1024_meta[0].pop("root")
    depth_1024_meta[0]["root_shape"] = {"kind": "nested_unary", "depth": 1024, "leaf": v_nil()}
    files["valid-depth-1024-atom.bfab"] = depth_1024_blob
    entries.append(
        {
            "name": "valid-depth-1024-atom",
            "file": "valid-depth-1024-atom.bfab",
            "expect": "valid",
            "byte_len": len(depth_1024_blob),
            "sha256": _sha256(depth_1024_blob).hex(),
            "sections": depth_1024_meta,
        }
    )

    # 6. Root atom with SECTION_FLAG_ITEM_INDEX enabled and item_index_count == 0.
    add_valid("valid-atom-with-empty-item-index", [("hir", 168, v_nil(), True)])

    # 7. Raw control characters and boundary UTF-8 scalar values.
    utf8_root = v_list(
        [
            v_str(""),
            v_str("\x00\n\r\t"),
            v_str("\u0080\u07ff\u0800\ud7ff\ue000\uffff\U00010000\U0010ffff"),
            v_qsym("\x00\n\r\t"),
            v_qsym("\u0080\U00010000\U0010ffff"),
        ]
    )
    add_valid("valid-raw-control-and-utf8", [("hir", 168, utf8_root, False)])

    # --- Helper valid baseline for targeted mutations ---
    base_nil_payload, base_nil_flags, _, _ = encode_section(v_nil(), include_item_index=False)
    base_nil = _single_section_container("hir", 168, base_nil_flags, base_nil_payload)

    # --- Invalid vectors (covering every BfabErrorKind) ---

    # bad_magic
    mut = bytearray(base_nil)
    mut[0:4] = b"NOPE"
    add_invalid("invalid-bad-magic", bytes(mut), "bad_magic", "header magic is not BFAB")

    # unsupported_format_version
    add_invalid(
        "invalid-unsupported-format-version",
        encode_container_raw([("hir", 168, 0, base_nil_payload)], format_version=2),
        "unsupported_format_version",
        "format_version is 2 instead of 1",
    )

    # unsupported_flags (header & section)
    add_invalid(
        "invalid-unsupported-header-flags",
        encode_container_raw([("hir", 168, 0, base_nil_payload)], header_flags=0x0001),
        "unsupported_flags",
        "reserved header flags bit set",
    )
    add_invalid(
        "invalid-unsupported-section-flags",
        encode_container_raw([("hir", 168, 0x0002, base_nil_payload)]),
        "unsupported_flags",
        "reserved TOC encoding_flags bit set",
    )

    # invalid_header
    add_invalid(
        "invalid-header-nonzero-reserved",
        encode_container_raw([("hir", 168, 0, base_nil_payload)], reserved=1),
        "invalid_header",
        "non-zero header reserved field",
    )
    add_invalid(
        "invalid-header-zero-sections",
        encode_container_raw([]),
        "invalid_header",
        "section_count is 0",
    )
    mut = bytearray(base_nil)
    mut[HEADER_SIZE + 1 : HEADER_SIZE + 4] = b"HIR"
    add_invalid(
        "invalid-section-name-bad-chars",
        _rewrite_header_checksum(mut),
        "invalid_header",
        "uppercase ASCII characters in section name",
    )
    mut = bytearray(base_nil)
    mut[HEADER_SIZE + 15] = 0x01
    add_invalid(
        "invalid-section-name-nonzero-pad",
        _rewrite_header_checksum(mut),
        "invalid_header",
        "non-zero trailing padding byte in section name",
    )
    bad_idx_payload = encode_section_payload([], bytes([OP_NIL]), [0])
    add_invalid(
        "invalid-unexpected-item-index-count",
        _single_section_container("hir", 168, 0, bad_idx_payload),
        "invalid_header",
        "item_index_count is 1 while SECTION_FLAG_ITEM_INDEX is clear",
    )

    # truncated_input
    add_invalid(
        "invalid-truncated-header",
        base_nil[:55],
        "truncated_input",
        "input truncated to 55 bytes (shorter than 56-byte header)",
    )
    add_invalid(
        "invalid-truncated-file-length",
        base_nil[:-1],
        "truncated_input",
        "input shorter than header file_length",
    )
    add_invalid(
        "invalid-truncated-section-header",
        _single_section_container("hir", 168, 0, b"\x00" * 19),
        "truncated_input",
        "section payload length is 19 (< 20-byte minimum)",
    )
    empty_ts_payload = struct.pack("<IIIII", 0, 0, 0, 0, 0)
    add_invalid(
        "invalid-truncated-empty-token-stream",
        _single_section_container("hir", 168, 0, empty_ts_payload),
        "truncated_input",
        "section token_stream_len is 0",
    )
    add_invalid(
        "invalid-truncated-unclosed-list",
        _single_section_container(
            "hir",
            168,
            0,
            encode_section_payload([], bytes([0x02, OP_FLOAT64]) + b"\x00" * 8),
        ),
        "truncated_input",
        "ListSmall(2) passing child-bounds check (9 remaining bytes >= 2) with only one Float64 child before EOF",
    )
    add_invalid(
        "invalid-truncated-varint",
        _single_section_container(
            "hir", 168, 0, encode_section_payload([], bytes([OP_UINT_VARINT, 0x80]))
        ),
        "truncated_input",
        "ULEB128 continuation bit set at EOF",
    )
    add_invalid(
        "invalid-truncated-float64",
        _single_section_container(
            "hir", 168, 0, encode_section_payload([], bytes([OP_FLOAT64, 1, 2, 3, 4, 5]))
        ),
        "truncated_input",
        "Float64 opcode with only 5 operand bytes",
    )

    # trailing_bytes
    add_invalid(
        "invalid-trailing-file-bytes",
        base_nil + b"\x00",
        "trailing_bytes",
        "one extra byte past header file_length",
    )
    # Gap of 1 byte between TOC end and section 0 (file_length includes gap).
    toc_end_1 = HEADER_SIZE + TOC_ENTRY_SIZE
    gapped_file_len = toc_end_1 + 1 + len(base_nil_payload)
    gapped_prefix = struct.pack("<4sHHIIQ", MAGIC, FORMAT_VERSION, 0, 1, 0, gapped_file_len)
    gapped_name_len, gapped_name = _pack_section_name("hir")
    gapped_toc = struct.pack(
        "<B15sIIQQ32s",
        gapped_name_len,
        gapped_name,
        168,
        0,
        toc_end_1 + 1,
        len(base_nil_payload),
        _sha256(base_nil_payload),
    )
    add_invalid(
        "invalid-trailing-section-gap",
        gapped_prefix + _header_toc_digest(gapped_prefix, gapped_toc) + gapped_toc + b"\x00" + base_nil_payload,
        "trailing_bytes",
        "1-byte gap between TOC end and section 0",
    )
    add_invalid(
        "invalid-trailing-section-payload",
        _single_section_container("hir", 168, 0, base_nil_payload + b"\x00"),
        "trailing_bytes",
        "one extra byte after expected section payload length",
    )
    add_invalid(
        "invalid-trailing-token-bytes",
        _single_section_container("hir", 168, 0, encode_section_payload([], bytes([OP_NIL, OP_NIL]))),
        "trailing_bytes",
        "second root atom after complete root S-expression",
    )

    # checksum_mismatch
    mut = bytearray(base_nil)
    mut[24] ^= 0x01
    add_invalid(
        "invalid-checksum-header-toc",
        bytes(mut),
        "checksum_mismatch",
        "1-bit flip in header_toc_sha256",
    )
    mut = bytearray(base_nil)
    mut[-1] ^= 0x01
    add_invalid(
        "invalid-checksum-section-payload",
        bytes(mut),
        "checksum_mismatch",
        "1-bit flip in section payload",
    )

    # duplicate_section & unsorted_toc
    add_invalid(
        "invalid-duplicate-section",
        encode_container_raw(
            [("hir", 168, 0, base_nil_payload), ("hir", 168, 0, base_nil_payload)],
            sort_toc=False,
        ),
        "duplicate_section",
        "two TOC entries named hir",
    )
    add_invalid(
        "invalid-unsorted-toc",
        encode_container_raw(
            [("lir", 1, 0, base_nil_payload), ("hir", 168, 0, base_nil_payload)],
            sort_toc=False,
        ),
        "unsorted_toc",
        "TOC entries ordered lir before hir",
    )

    # overlapping_sections (sorted, in-bounds, valid checksums)
    toc_end_2 = HEADER_SIZE + 2 * TOC_ENTRY_SIZE
    overlap_file_len = toc_end_2 + len(base_nil_payload) + 10
    ov_prefix = struct.pack("<4sHHIIQ", MAGIC, FORMAT_VERSION, 0, 2, 0, overlap_file_len)
    ov_n1_len, ov_n1 = _pack_section_name("air")
    ov_n2_len, ov_n2 = _pack_section_name("hir")
    ov_sha = _sha256(base_nil_payload)
    ov_toc = struct.pack(
        "<B15sIIQQ32s", ov_n1_len, ov_n1, 1, 0, toc_end_2, len(base_nil_payload), ov_sha
    ) + struct.pack(
        "<B15sIIQQ32s", ov_n2_len, ov_n2, 168, 0, toc_end_2 + 10, len(base_nil_payload), ov_sha
    )
    add_invalid(
        "invalid-overlapping-sections",
        ov_prefix + _header_toc_digest(ov_prefix, ov_toc) + ov_toc + base_nil_payload + b"\x00" * 10,
        "overlapping_sections",
        "sections air and hir share overlapping byte ranges",
    )

    # out_of_bounds_offset
    mut = bytearray(base_nil)
    struct.pack_into("<Q", mut, HEADER_SIZE + 24, toc_end_1 - 1)
    add_invalid(
        "invalid-offset-before-toc-end",
        _rewrite_header_checksum(mut),
        "out_of_bounds_offset",
        "section byte_offset < toc_end",
    )
    mut = bytearray(base_nil)
    struct.pack_into("<Q", mut, HEADER_SIZE + 24, U64_MAX - 3)
    add_invalid(
        "invalid-offset-u64-overflow",
        _rewrite_header_checksum(mut),
        "out_of_bounds_offset",
        "section byte_offset + byte_len overflows u64",
    )
    mut = bytearray(base_nil)
    struct.pack_into("<Q", mut, HEADER_SIZE + 24, toc_end_1 + 1)
    add_invalid(
        "invalid-offset-past-file-length",
        _rewrite_header_checksum(mut),
        "out_of_bounds_offset",
        "section byte_offset + byte_len exceeds file_length",
    )

    # limit_exceeded (all under default v1 limits, all tiny files)
    mut = bytearray(base_nil)
    struct.pack_into("<Q", mut, 16, DEFAULT_LIMITS.max_file_bytes + 1)
    add_invalid(
        "invalid-limit-file-bytes",
        bytes(mut),
        "limit_exceeded",
        "header file_length exceeds default max_file_bytes (256 MiB)",
    )
    lim_sec_prefix = struct.pack(
        "<4sHHIIQ", MAGIC, FORMAT_VERSION, 0, DEFAULT_LIMITS.max_sections + 1, 0, HEADER_SIZE
    )
    add_invalid(
        "invalid-limit-sections",
        lim_sec_prefix + b"\x00" * 32,
        "limit_exceeded",
        "section_count is 65 (exceeds default max_sections 64)",
    )
    lim_str_payload = struct.pack("<IIIII", DEFAULT_LIMITS.max_strings + 1, 0, 1, 0, 0)
    add_invalid(
        "invalid-limit-strings",
        _single_section_container("hir", 168, 0, lim_str_payload),
        "limit_exceeded",
        "section string_count exceeds default max_strings",
    )
    lim_sb_payload = struct.pack("<IIIII", 0, DEFAULT_LIMITS.max_string_bytes + 1, 1, 0, 0)
    add_invalid(
        "invalid-limit-string-bytes",
        _single_section_container("hir", 168, 0, lim_sb_payload),
        "limit_exceeded",
        "section string_bytes_len exceeds default max_string_bytes",
    )
    lim_arity_ts = bytes([OP_LIST_VARINT]) + encode_uleb128(DEFAULT_LIMITS.max_list_arity + 1)
    add_invalid(
        "invalid-limit-list-arity",
        _single_section_container("hir", 168, 0, encode_section_payload([], lim_arity_ts)),
        "limit_exceeded",
        "ListVarint arity exceeds default max_list_arity",
    )

    # invalid_string_table
    bad_st0 = struct.pack("<IIIII", 0, 0, 1, 0, 1) + bytes([OP_NIL])
    add_invalid(
        "invalid-string-table-nonzero-start",
        _single_section_container("hir", 168, 0, bad_st0),
        "invalid_string_table",
        "str_offsets[0] != 0",
    )
    bad_st_mono = struct.pack("<IIIIIII", 2, 2, 1, 0, 0, 2, 1) + b"ab" + bytes([OP_NIL])
    add_invalid(
        "invalid-string-table-nonmonotonic",
        _single_section_container("hir", 168, 0, bad_st_mono),
        "invalid_string_table",
        "str_offsets[1] > str_offsets[2]",
    )
    bad_st_end = struct.pack("<IIIIII", 1, 2, 1, 0, 0, 1) + b"ab" + bytes([OP_NIL])
    add_invalid(
        "invalid-string-table-bad-end",
        _single_section_container("hir", 168, 0, bad_st_end),
        "invalid_string_table",
        "str_offsets[S] != string_bytes_len",
    )

    # invalid_utf8
    bad_utf8_overlong = struct.pack("<IIIIII", 1, 2, 1, 0, 0, 2) + b"\xc0\xaf" + bytes([OP_NIL])
    add_invalid(
        "invalid-utf8-overlong",
        _single_section_container("hir", 168, 0, bad_utf8_overlong),
        "invalid_utf8",
        "overlong UTF-8 encoding C0 AF",
    )
    bad_utf8_surr = struct.pack("<IIIIII", 1, 3, 1, 0, 0, 3) + b"\xed\xa0\x80" + bytes([OP_NIL])
    add_invalid(
        "invalid-utf8-surrogate",
        _single_section_container("hir", 168, 0, bad_utf8_surr),
        "invalid_utf8",
        "UTF-16 surrogate ED A0 80 in string table",
    )
    # Valid whole arena (2-byte UTF-8 U+00E9 = C3 A9) split mid-codepoint across two entries.
    bad_utf8_split = struct.pack("<IIIIIII", 2, 2, 1, 0, 0, 1, 2) + b"\xc3\xa9" + bytes([OP_NIL])
    add_invalid(
        "invalid-utf8-split-across-entries",
        _single_section_container("hir", 168, 0, bad_utf8_split),
        "invalid_utf8",
        "valid arena UTF-8 split mid-codepoint between entry 0 and entry 1",
    )

    # string_index_out_of_bounds
    add_invalid(
        "invalid-string-index-oob",
        _single_section_container(
            "hir", 168, 0, encode_section_payload([], bytes([OP_SYM_INLINE_BASE]))
        ),
        "string_index_out_of_bounds",
        "SymInline(0) with empty string table",
    )

    # integer_overflow
    add_invalid(
        "invalid-uleb128-overflow",
        _single_section_container(
            "hir",
            168,
            0,
            encode_section_payload([], bytes([OP_UINT_VARINT]) + b"\x80" * 9 + b"\x02"),
        ),
        "integer_overflow",
        "10-byte ULEB128 with final byte 0x02 overflows u64",
    )
    add_invalid(
        "invalid-str-id-u32-overflow",
        _single_section_container(
            "hir",
            168,
            0,
            encode_section_payload([], bytes([OP_STR]) + encode_uleb128(U32_MAX + 1)),
        ),
        "integer_overflow",
        "Str operand 2^32 overflows u32 string index",
    )
    add_invalid(
        "invalid-sleb128-overflow",
        _single_section_container(
            "hir",
            168,
            0,
            encode_section_payload([], bytes([OP_INT_VARINT]) + b"\x80" * 18 + b"\x02"),
        ),
        "integer_overflow",
        "19-byte SLEB128 with final byte 0x02 overflows i128",
    )
    add_invalid(
        "invalid-sleb128-negative-overflow",
        _single_section_container(
            "hir",
            168,
            0,
            encode_section_payload([], bytes([OP_INT_VARINT]) + b"\x80" * 18 + b"\x7d"),
        ),
        "integer_overflow",
        "19-byte SLEB128 with final byte 0x7D underflows i128::MIN",
    )

    # non_canonical_varint
    add_invalid(
        "invalid-non-canonical-uleb128",
        _single_section_container(
            "hir", 168, 0, encode_section_payload([], bytes([OP_UINT_VARINT, 0x81, 0x00]))
        ),
        "non_canonical_varint",
        "overlong ULEB128 encoding 1 as 81 00",
    )
    add_invalid(
        "invalid-non-canonical-sleb128-pos",
        _single_section_container(
            "hir", 168, 0, encode_section_payload([], bytes([OP_INT_VARINT, 0x80, 0x00]))
        ),
        "non_canonical_varint",
        "overlong positive SLEB128 encoding 0 as 80 00",
    )
    add_invalid(
        "invalid-non-canonical-sleb128-neg",
        _single_section_container(
            "hir", 168, 0, encode_section_payload([], bytes([OP_INT_VARINT, 0xFF, 0x7F]))
        ),
        "non_canonical_varint",
        "overlong negative SLEB128 encoding -1 as FF 7F",
    )

    # invalid_opcode
    add_invalid(
        "invalid-reserved-opcode",
        _single_section_container("hir", 168, 0, encode_section_payload([], bytes([0xFC]))),
        "invalid_opcode",
        "reserved opcode 0xFC",
    )

    # child_bounds_exceeded
    bomb_ts = bytes([OP_LIST_VARINT]) + encode_uleb128(1000)
    add_invalid(
        "invalid-child-bounds-bomb",
        _single_section_container("hir", 168, 0, encode_section_payload([], bomb_ts)),
        "child_bounds_exceeded",
        "ListVarint(1000) with zero remaining bytes",
    )
    nested_bomb_ts = bytes([0x02, 0x02, OP_NIL, OP_NIL])
    add_invalid(
        "invalid-child-bounds-nested",
        _single_section_container("hir", 168, 0, encode_section_payload([], nested_bomb_ts)),
        "child_bounds_exceeded",
        "cumulative pending_children (3) exceeds remaining bytes (2)",
    )

    # excessive_depth
    add_invalid(
        "invalid-depth-1025",
        _single_section_container(
            "hir",
            168,
            0,
            encode_section_payload([], _nested_unary_token_stream(1025, bytes([OP_NIL]))),
        ),
        "excessive_depth",
        "1025 nested unary lists wrapping #nil",
    )
    add_invalid(
        "invalid-depth-1024-empty-list",
        _single_section_container(
            "hir",
            168,
            0,
            encode_section_payload([], _nested_unary_token_stream(1024, bytes([0x00]))),
        ),
        "excessive_depth",
        "1024 nested unary lists wrapping empty list ()",
    )

    # invalid_item_index
    idx_ts = bytes([0x02, 0x01, OP_NIL, OP_NIL])  # depth-1 at 1, depth-2 at 2, depth-1 at 3
    add_invalid(
        "invalid-item-index-oob",
        _single_section_container(
            "hir", 168, SECTION_FLAG_ITEM_INDEX, encode_section_payload([], idx_ts, [4])
        ),
        "invalid_item_index",
        "ITEM_INDEX offset >= token_stream_len",
    )
    add_invalid(
        "invalid-item-index-unsorted",
        _single_section_container(
            "hir", 168, SECTION_FLAG_ITEM_INDEX, encode_section_payload([], idx_ts, [2, 2])
        ),
        "invalid_item_index",
        "ITEM_INDEX contains duplicate non-increasing offset",
    )
    add_invalid(
        "invalid-item-index-mismatch",
        _single_section_container(
            "hir", 168, SECTION_FLAG_ITEM_INDEX, encode_section_payload([], idx_ts, [1, 3])
        ),
        "invalid_item_index",
        "ITEM_INDEX omits depth-2 child offset 2",
    )

    # signed_binary_forbidden (signing/envelope-layer guard)
    sig_trailer = (
        b"\n\n+++ signature ed25519 sha256:"
        + b"0" * 64
        + b"\nrole = \"publisher\"\n"
    )
    add_invalid(
        "invalid-signed-binary-trailer",
        base_nil + sig_trailer,
        "signed_binary_forbidden",
        "BFAB bytes with appended text v1 +++ signature trailer refused at signing layer",
        scope="signing",
        container_error_kind="trailing_bytes",
    )

    manifest = {
        "spec": "docs/design/bfab-v1-spec.md",
        "format_version": FORMAT_VERSION,
        "limits": DEFAULT_LIMITS.to_dict(),
        "vectors": entries,
    }
    return files, manifest


def write_golden_vectors() -> None:
    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    files, manifest = build_golden_vectors()
    for filename, blob in sorted(files.items()):
        (VECTORS_DIR / filename).write_bytes(blob)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Unit & Golden-Vector Verification Suite
# ---------------------------------------------------------------------------


def _materialize_expected_root(section_meta: dict[str, Any]) -> dict[str, Any]:
    if "root" in section_meta:
        return section_meta["root"]
    shape = section_meta["root_shape"]
    if shape["kind"] == "nested_unary":
        return _nested_unary(shape["depth"], shape["leaf"])
    raise ValueError(f"unknown root_shape kind: {shape['kind']!r}")


class BfabV1VectorsTest(unittest.TestCase):
    def test_committed_manifest_and_vectors_match_generator_byte_for_byte(self) -> None:
        self.assertTrue(MANIFEST_PATH.is_file(), f"missing {MANIFEST_PATH}")
        expected_files, expected_manifest = build_golden_vectors()
        committed_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(committed_manifest, expected_manifest)

        committed_bfabs = {p.name for p in VECTORS_DIR.glob("*.bfab")}
        self.assertEqual(committed_bfabs, set(expected_files.keys()))

        for filename, expected_bytes in sorted(expected_files.items()):
            actual_bytes = (VECTORS_DIR / filename).read_bytes()
            self.assertEqual(actual_bytes, expected_bytes, f"mismatch in {filename}")

    def test_every_error_kind_has_committed_vector(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        covered = {
            entry["error_kind"] for entry in manifest["vectors"] if entry["expect"] == "error"
        }
        self.assertEqual(covered, ERROR_KINDS)

    def test_all_committed_vectors_decode_or_refuse_as_specified(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for entry in manifest["vectors"]:
            blob = (VECTORS_DIR / entry["file"]).read_bytes()
            with self.subTest(vector=entry["name"]):
                self.assertEqual(len(blob), entry["byte_len"])
                self.assertEqual(_sha256(blob).hex(), entry["sha256"])

                if entry["expect"] == "valid":
                    decoded = decode_container(blob)
                    self.assertEqual(decoded.format_version, FORMAT_VERSION)
                    self.assertEqual(len(decoded.sections), len(entry["sections"]))
                    for sec, exp in zip(decoded.sections, entry["sections"], strict=True):
                        expected_root = _materialize_expected_root(exp)
                        self.assertEqual(sec.entry.name, exp["name"])
                        self.assertEqual(sec.entry.tier_schema_version, exp["tier_schema_version"])
                        self.assertEqual(sec.entry.encoding_flags, exp["encoding_flags"])
                        self.assertEqual(sec.strings, exp["string_table"])
                        self.assertEqual(sec.item_index, exp["item_index"])
                        self.assertEqual(sec.root, expected_root)
                        # Independent single-section binary-search decode.
                        sought = decode_section_by_name(blob, exp["name"])
                        assert sought is not None
                        self.assertEqual(sought.root, expected_root)
                    # Deterministic round-trip re-encode matches bytes identically.
                    reencoded, _ = encode_container(
                        [
                            (
                                exp["name"],
                                exp["tier_schema_version"],
                                _materialize_expected_root(exp),
                                bool(exp["encoding_flags"] & SECTION_FLAG_ITEM_INDEX),
                            )
                            for exp in entry["sections"]
                        ]
                    )
                    self.assertEqual(reencoded, blob)
                else:
                    if entry.get("scope") == "signing":
                        with self.assertRaises(BfabError) as ctx:
                            guard_text_signing_v1(blob)
                        self.assertEqual(ctx.exception.kind, entry["error_kind"])
                        if "container_error_kind" in entry:
                            with self.assertRaises(BfabError) as cctx:
                                decode_container(blob)
                            self.assertEqual(cctx.exception.kind, entry["container_error_kind"])
                    else:
                        with self.assertRaises(BfabError) as ctx:
                            decode_container(blob)
                        self.assertEqual(ctx.exception.kind, entry["error_kind"])

    def test_item_index_direct_seek_and_per_section_isolation(self) -> None:
        blob = (VECTORS_DIR / "valid-multisection-index.bfab").read_bytes()
        decoded = decode_container(blob)
        by_name = {sec.entry.name: sec for sec in decoded.sections}
        self.assertEqual(sorted(by_name.keys()), ["air", "hir", "lir"])
        # Verify "span" has independent table indices across sections.
        self.assertEqual(by_name["air"].strings.index("span"), 1)
        self.assertEqual(by_name["hir"].strings.index("span"), 0)
        self.assertEqual(by_name["lir"].strings.index("span"), 2)
        # Verify direct-seek decoding of every depth-1 / depth-2 entry in hir.
        hir = by_name["hir"]
        self.assertEqual(len(hir.item_index), 10)
        self.assertEqual(decode_item_at(blob, "hir", 0), hir.root["items"][0])
        self.assertEqual(decode_item_at(blob, "hir", 1), hir.root["items"][1])
        self.assertEqual(decode_item_at(blob, "hir", 2), hir.root["items"][1]["items"][0])
        self.assertEqual(decode_item_at(blob, "hir", 3), hir.root["items"][1]["items"][1])
        self.assertEqual(decode_item_at(blob, "hir", 4), hir.root["items"][1]["items"][2])
        self.assertEqual(decode_item_at(blob, "hir", 5), hir.root["items"][2])
        self.assertEqual(decode_item_at(blob, "hir", 9), hir.root["items"][3])

    def test_max_nodes_limit_enforced(self) -> None:
        blob, _ = encode_container([("hir", 168, v_list([v_nil(), v_nil(), v_nil()]), False)])
        with self.assertRaises(BfabError) as ctx:
            decode_container(blob, limits=BfabLimits(max_nodes=3))
        self.assertEqual(ctx.exception.kind, "limit_exceeded")
        self.assertEqual(len(decode_container(blob, limits=BfabLimits(max_nodes=4)).sections), 1)

    def test_atom_identity_and_float_bits_distinct(self) -> None:
        blob = (VECTORS_DIR / "valid-all-atoms.bfab").read_bytes()
        root = decode_container(blob).sections[0].root
        items = root["items"]
        # +1 vs 1 vs |1| vs |+1| vs "1"
        self.assertEqual(
            [x["kind"] for x in items[3]["items"]],
            ["uint", "int", "qsym", "qsym", "str"],
        )
        # +0.0 vs -0.0 and distinct NaN payloads
        float_bits = [x["bits_hex"] for x in items[9]["items"]]
        self.assertEqual(float_bits[0], "0x0000000000000000")
        self.assertEqual(float_bits[1], "0x8000000000000000")
        self.assertNotEqual(float_bits[0], float_bits[1])
        self.assertEqual(float_bits[6], "0x7ff8000000000000")
        self.assertEqual(float_bits[7], "0xfff80123456789ab")
        self.assertEqual(float_bits[8], "0x7ff0000000000042")

    def test_non_canonical_opcode_choice_accepted_by_decoder(self) -> None:
        # Encoders emit shortest opcode, but decoders accept e.g. UintVarint(5).
        payload = encode_section_payload([], bytes([OP_UINT_VARINT, 5]))
        blob = _single_section_container("hir", 168, 0, payload)
        root = decode_container(blob).sections[0].root
        self.assertEqual(root, v_uint(5))

    def test_text_signing_guard_refuses_all_bfab_prefixes(self) -> None:
        blob = (VECTORS_DIR / "valid-minimal-nil.bfab").read_bytes()
        with self.assertRaises(BfabError) as ctx:
            guard_text_signing_v1(blob)
        self.assertEqual(ctx.exception.kind, "signed_binary_forbidden")
        # Ordinary .fab text is unaffected.
        guard_text_signing_v1(b"+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n#nil\n")

    def test_leb128_boundary_round_trips(self) -> None:
        for val in (0, 1, 127, 128, 16_383, 16_384, (1 << 32) - 1, 1 << 63, U64_MAX):
            enc = encode_uleb128(val)
            dec, end = decode_uleb128(enc, 0)
            self.assertEqual((dec, end), (val, len(enc)))
        for val in (
            0,
            1,
            -1,
            63,
            64,
            -64,
            -65,
            (1 << 64) - 1,
            1 << 64,
            -(1 << 63),
            -(1 << 64),
            (1 << 126) - 1,
            1 << 126,
            -(1 << 126),
            -(1 << 126) - 1,
            I128_MAX,
            I128_MIN,
        ):
            enc = encode_sleb128(val)
            dec, end = decode_sleb128(enc, 0)
            self.assertEqual((dec, end), (val, len(enc)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BFAB v1 golden vector generator/verifier")
    parser.add_argument("--generate", action="store_true", help="regenerate committed vectors")
    args, remaining = parser.parse_known_args(argv)
    if args.generate:
        write_golden_vectors()
        files, _ = build_golden_vectors()
        total = sum(len(b) for b in files.values()) + MANIFEST_PATH.stat().st_size
        print(f"generated {len(files)} vectors + manifest.json ({total} bytes) in {VECTORS_DIR}")
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BfabV1VectorsTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
