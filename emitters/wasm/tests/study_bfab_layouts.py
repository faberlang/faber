#!/usr/bin/env python3
"""Reproducible BFAB vs compact-text HIR layout study harness (#350 / #309 / #297).

Captures real reduced HIR package transports (`package_omit_local_providers: true`)
via `bench_package_hir_scale.py` for:
  - m8  (2:2:535)
  - m12 (4:4:535)
  - m36 (16:4:535)
  - m80 (38:5:535)
and optionally real public package inputs (e.g.
`corpus/product/const-list-membership-across-modules`), strictly refusing full
local provider carriage on m36/m80.

Parses every S-expression payload using exact `crates/radix-sexp/src/sexp.rs`
value-model semantics (lists, bare symbols, bar-quoted symbols, strings,
exact signed `i128`, exact unsigned `u64`, IEEE-754 `f64`, `#true`/`#false`,
`#t`/`#f`, `#nil`), computes exact byte breakdowns for all candidate layouts,
verifies formulas against real encode/decode round-trips on representative
documents, and runs direct byte-backed scan microbenchmarks.

This is an experimental study harness only. It does NOT modify compiler or
emitter plugin behavior.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import stat
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bench_package_hir_scale as scale  # noqa: E402

# =============================================================================
# CONSTANTS — Exact framing, limits, and opcode definitions
# =============================================================================

MAX_DEPTH = 1024
I128_MIN = -(1 << 127)
I128_MAX = (1 << 127) - 1
U64_MAX = (1 << 64) - 1
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
I60_MIN = -(1 << 59)
I60_MAX = (1 << 59) - 1
U60_MAX = (1 << 60) - 1
I29_MIN = -(1 << 28)
I29_MAX = (1 << 28) - 1
U29_MAX = (1 << 29) - 1

# BFAB framing header: magic(4) + version(u16) + flags(u16) + hir_schema(u32) + root(u32) + section_count(u32)
BFAB_HEADER_BYTES = 20
BFAB_TOC_ENTRY_BYTES = 16  # kind(u32) + offset(u32) + byte_len(u32) + elem_count(u32)
ZLIB_HEADER_BYTES = 8  # magic(4) + uncompressed_len(u32)

# Packed token opcodes (1-byte tag, arity-prefixed lists — no close-paren byte)
OP_LIST_SMALL_BASE = 0x00  # 0x00..=0x1F: list with arity 0..=31
OP_LIST_SMALL_COUNT = 32
OP_UINT_SMALL_BASE = 0x20  # 0x20..=0x3F: unsigned int 0..=31
OP_UINT_SMALL_COUNT = 32
OP_SYM_SMALL_BASE = 0x40  # 0x40..=0xBF: top-128 interned bare symbols
OP_SYM_SMALL_COUNT = 128

OP_LIST_OPEN = 0xC0  # + ULEB128(arity)
OP_SYMBOL = 0xC1  # + ULEB128(str_id)
OP_QUOTED_SYMBOL = 0xC2  # + ULEB128(str_id)
OP_STR = 0xC3  # + ULEB128(str_id)
OP_UINT = 0xC4  # + ULEB128(val)
OP_INT = 0xC5  # + SLEB128(val)
OP_FLOAT64 = 0xC6  # + 8-byte LE IEEE-754 bits
OP_BOOL_FALSE = 0xC7
OP_BOOL_TRUE = 0xC8
OP_SHORT_BOOL_FALSE = 0xC9
OP_SHORT_BOOL_TRUE = 0xCA
OP_NIL = 0xCB

# Fixed-4B node tags (top 3 bits of u32; 29-bit payload)
F4_TAG_LIST = 0  # payload = list_id into list_first[N_lists + 1]
F4_TAG_SYMBOL = 1  # payload = str_id
F4_TAG_QUOTED_SYMBOL = 2  # payload = str_id
F4_TAG_STR = 3  # payload = str_id
F4_TAG_UINT_INLINE = 4  # payload = uint in 0..=2^29-1
F4_TAG_INT_INLINE = 5  # payload = two's-complement i29 in [-2^28, 2^28-1]
F4_TAG_WIDE = 6  # payload = index into wide_meta (8B/16B) / wide pool
F4_TAG_MISC = 7  # 0=Nil, 1=Bool(F), 2=Bool(T), 3=ShortBool(F), 4=ShortBool(T)

# Fixed-4B wide sub-kinds (1-byte tag in wide_kind[] or top bits of wide_offset[])
F4_WIDE_UINT64 = 0
F4_WIDE_INT128 = 1
F4_WIDE_FLOAT64 = 2

# Fixed-8B node tags (top 4 bits of u64; 60-bit payload)
F8_TAG_LIST = 0  # (arity: u28) << 32 | (subtree_nodes: u32)
F8_TAG_SYMBOL = 1  # str_id: u32
F8_TAG_QUOTED_SYMBOL = 2  # str_id: u32
F8_TAG_STR = 3  # str_id: u32
F8_TAG_UINT_INLINE = 4  # uint in 0..=2^60-1
F8_TAG_UINT_WIDE = 5  # wide_id -> 8B u64
F8_TAG_INT_INLINE = 6  # two's-complement i60 in [-2^59, 2^59-1]
F8_TAG_INT_WIDE = 7  # wide_id -> 16B i128
F8_TAG_FLOAT64 = 8  # wide_id -> 8B IEEE-754 bits
F8_TAG_BOOL = 9  # 0/1
F8_TAG_SHORT_BOOL = 10  # 0/1
F8_TAG_NIL = 11

# Fast token regex for streaming S-exp scanning (matches delimiters & quotes)
_DELIM_RE = re.compile(rb'[()";|\s]')
_NON_WS_RE = re.compile(rb'[^\s]')
_QUOTE_STOP_RE = re.compile(rb'["\\]')
_BAR_STOP_RE = re.compile(rb'[|\\]')
_BAD_CTRL_RE = re.compile(rb'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
_ALL_DIGITS_RE = re.compile(rb'^[0-9]+$')
_HEX16_RE = re.compile(rb'^[0-9a-fA-F]{16}$')
_VALID_TIERS = frozenset((b"ast", b"hir", b"mir", b"lir", b"nir"))

# =============================================================================
# VARINT HELPERS
# =============================================================================


def uleb128_len(value: int) -> int:
    if value < 0:
        raise ValueError(f"ULEB128 requires non-negative value, got {value}")
    n = 1
    while value >= 0x80:
        value >>= 7
        n += 1
    return n


def sleb128_len(value: int) -> int:
    n = 1
    while True:
        byte = value & 0x7F
        value >>= 7
        if (value == 0 and (byte & 0x40) == 0) or (value == -1 and (byte & 0x40) != 0):
            return n
        n += 1


def encode_uleb128(value: int, out: bytearray) -> None:
    if value < 0:
        raise ValueError(f"ULEB128 requires non-negative value, got {value}")
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def decode_uleb128(buf: bytes | bytearray | memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, pos
        shift += 7


def encode_sleb128(value: int, out: bytearray) -> None:
    while True:
        byte = value & 0x7F
        value >>= 7
        if (value == 0 and (byte & 0x40) == 0) or (value == -1 and (byte & 0x40) != 0):
            out.append(byte)
            return
        out.append(byte | 0x80)


def decode_sleb128(buf: bytes | bytearray | memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if (byte & 0x80) == 0:
            if byte & 0x40:
                result -= 1 << shift
            return result, pos


# =============================================================================
# S-EXPRESSION VALUE MODEL (matching crates/radix-sexp/src/sexp.rs)
# =============================================================================


@dataclass(frozen=True, slots=True)
class SexpNode:
    kind: str  # list | sym | qsym | str | uint | int | float | bool | sbool | nil
    value: Any = None

    def semantic_eq(self, other: "SexpNode") -> bool:
        if self.kind != other.kind:
            return False
        if self.kind == "list":
            a, b = self.value, other.value
            return len(a) == len(b) and all(x.semantic_eq(y) for x, y in zip(a, b))
        # float values are stored as exact uint64 IEEE-754 bit patterns so -0.0 and NaN payloads match.
        return self.value == other.value


def split_hir_section(doc: bytes) -> tuple[bytes, bytes, bytes]:
    """Return (prefix_bytes, hir_payload_bytes, suffix_bytes) for a `.fab` IR document.

    Mirrors `emitters/wasm/src/hir_parse.fab` section framing: preserves exact
    envelope bytes before `+++ sexp hir` and any trailing section after it.
    """
    if doc.startswith(b"\xef\xbb\xbf"):
        raise ValueError("unexpected UTF-8 BOM")
    n = len(doc)
    pos = 0
    count = 0
    selected = False
    active = False
    start = 0
    end = n
    prev_empty = True
    prev_start = 0
    section_start = 0

    while pos < n:
        line_start = pos
        nl = doc.find(b"\n", pos)
        if nl < 0:
            line_end = n
            next_pos = n
        else:
            line_end = nl
            next_pos = nl + 1
        raw_end = line_end
        if line_end > line_start and doc[line_end - 1] == 13:
            line_end -= 1
        if line_end - line_start >= 3 and doc[line_start : line_start + 3] == b"+++":
            line = doc[line_start:line_end]
            count += 1
            sec_end = line_start
            if count > 1 and prev_empty and prev_start >= section_start:
                sec_end = prev_start
            if active:
                end = sec_end
                active = False
            section_start = next_pos
            if line.startswith(b"+++ sexp "):
                words = line.split(b" ")
                if len(words) >= 3 and words[2] in _VALID_TIERS and words[2] == b"hir":
                    if selected:
                        raise ValueError("duplicate hir section")
                    selected = True
                    active = True
                    start = next_pos
        prev_empty = line_end == line_start
        prev_start = line_start
        pos = next_pos if next_pos > pos else raw_end + 1

    if count == 0:
        return b"", doc, b""
    if not selected:
        raise ValueError("missing +++ sexp hir section")
    final_end = n if active else end
    if start >= final_end or not doc[start:final_end].strip():
        raise ValueError("empty hir section")
    return doc[:start], doc[start:final_end], doc[final_end:]


def _numeric_shape(text: bytes) -> int:
    """0 = non-numeric, 1 = integer, 2 = float (exact match to radix_sexp::sexp::numeric_shape)."""
    if text.startswith((b"+", b"-")):
        body = text[1:]
    else:
        body = text
    if not body:
        return 0
    exp_idx = body.find(b"e")
    if exp_idx < 0:
        exp_idx = body.find(b"E")
    has_exp = False
    if exp_idx >= 0:
        exp = body[exp_idx + 1 :]
        if exp.startswith((b"+", b"-")):
            exp = exp[1:]
        if not exp or not _ALL_DIGITS_RE.match(exp):
            return 0
        mantissa = body[:exp_idx]
        has_exp = True
    else:
        mantissa = body
    dot_idx = mantissa.find(b".")
    if dot_idx >= 0:
        whole = mantissa[:dot_idx]
        frac = mantissa[dot_idx + 1 :]
        if not whole or not _ALL_DIGITS_RE.match(whole):
            return 0
        if frac and not _ALL_DIGITS_RE.match(frac):
            return 0
        return 2
    if not mantissa or not _ALL_DIGITS_RE.match(mantissa):
        return 0
    return 2 if has_exp else 1


def _parse_special_float_bits(text: bytes) -> int | None:
    if text == b"+nan.0":
        return struct.unpack("<Q", struct.pack("<d", math.nan))[0]
    if text == b"+inf.0":
        return struct.unpack("<Q", struct.pack("<d", math.inf))[0]
    if text == b"-inf.0":
        return struct.unpack("<Q", struct.pack("<d", -math.inf))[0]
    if text.startswith(b"+nan.0x") and len(text) == 23:
        hex_part = text[7:]
        if _HEX16_RE.match(hex_part):
            bits = int(hex_part, 16)
            val = struct.unpack("<d", struct.pack("<Q", bits))[0]
            if math.isnan(val):
                return bits
    return None


def _decode_quoted(data: bytes, start: int, quote: int) -> tuple[str, int]:
    """Decode double-quoted string or bar-quoted symbol starting at byte AFTER opening quote."""
    end = len(data)
    stop_re = _QUOTE_STOP_RE if quote == 34 else _BAR_STOP_RE
    pos = start
    parts: list[bytes] | None = None
    while True:
        m = stop_re.search(data, pos)
        if m is None:
            raise ValueError(f"unterminated quoted atom at byte {start - 1}")
        i = m.start()
        seg = data[pos:i]
        # Fast control-byte check matching radix_sexp::sexp (< 0x20 or 0x7f).
        if b"\n" in seg or b"\r" in seg or b"\t" in seg or _BAD_CTRL_RE.search(seg) is not None:
            raise ValueError(f"control byte in quoted atom at byte {pos}")
        ch = data[i]
        if ch == quote:
            if parts is None:
                return seg.decode("utf-8"), i + 1
            parts.append(seg)
            return b"".join(parts).decode("utf-8"), i + 1
        # Backslash escape
        if parts is None:
            parts = []
        parts.append(seg)
        esc_pos = i + 1
        if esc_pos >= end:
            raise ValueError("unterminated escape")
        ec = data[esc_pos]
        if ec == quote:
            parts.append(bytes((quote,)))
            pos = esc_pos + 1
        elif ec == 92:  # '\\'
            parts.append(b"\\")
            pos = esc_pos + 1
        elif ec == 110:  # 'n'
            parts.append(b"\n")
            pos = esc_pos + 1
        elif ec == 114:  # 'r'
            parts.append(b"\r")
            pos = esc_pos + 1
        elif ec == 116:  # 't'
            parts.append(b"\t")
            pos = esc_pos + 1
        elif ec == 120:  # 'x'
            hex_bytes = data[esc_pos + 1 : esc_pos + 3]
            if len(hex_bytes) != 2:
                raise ValueError("short \\x escape")
            code = int(hex_bytes, 16)
            parts.append(chr(code).encode("utf-8"))
            pos = esc_pos + 3
        else:
            raise ValueError(f"unknown escape \\{chr(ec)}")


def _skip_ignorable(data: bytes, pos: int) -> int:
    end = len(data)
    while pos < end:
        m = _NON_WS_RE.search(data, pos)
        if m is None:
            return end
        pos = m.start()
        if data[pos] == 59:  # ';'
            nl = data.find(b"\n", pos + 1)
            pos = end if nl < 0 else nl + 1
        else:
            return pos
    return end


def _classify_atom(text: bytes) -> tuple[str, Any]:
    """Classify a bare atom matching `crates/radix-sexp/src/sexp.rs`."""
    if text[0] == 35:  # '#'
        if text == b"#true":
            return "bool", True
        if text == b"#false":
            return "bool", False
        if text == b"#t":
            return "sbool", True
        if text == b"#f":
            return "sbool", False
        if text == b"#nil":
            return "nil", None
        raise ValueError(f"unknown # atom: {text!r}")
    for b in text:
        if b < 0x20 or b == 0x7F:
            raise ValueError(f"control byte {b:#x} in atom")
    special = _parse_special_float_bits(text)
    if special is not None:
        return "float", special
    shape = _numeric_shape(text)
    if shape == 1:
        if text[0] == 43:  # '+'
            val = int(text)
            if val < I128_MIN or val > I128_MAX:
                raise ValueError(f"integer out of i128 range: {text!r}")
            return "int", val
        if text[0] != 45:  # not '-'
            val = int(text)
            if val <= U64_MAX:
                return "uint", val
            if val > I128_MAX:
                raise ValueError(f"integer out of i128 range: {text!r}")
            return "int", val
        val = int(text)
        if val < I128_MIN:
            raise ValueError(f"integer out of i128 range: {text!r}")
        return "int", val
    if shape == 2:
        val = float(text)
        if not math.isfinite(val):
            raise ValueError(f"float out of range: {text!r}")
        bits = struct.unpack("<Q", struct.pack("<d", val))[0]
        return "float", bits
    return "sym", text.decode("utf-8")


def parse_sexp_tree(payload: bytes) -> SexpNode:
    """Parse a complete S-expression payload into a `SexpNode` tree (for tests & small docs)."""
    end = len(payload)
    pos = _skip_ignorable(payload, 0)
    if pos >= end:
        raise ValueError("expected a value")
    stack: list[list[SexpNode]] = []
    root: SexpNode | None = None

    while True:
        pos = _skip_ignorable(payload, pos)
        if pos >= end:
            if stack:
                raise ValueError("unterminated list")
            break
        b = payload[pos]
        if b == 40:  # '('
            if len(stack) >= MAX_DEPTH:
                raise ValueError("nesting is too deep")
            stack.append([])
            pos += 1
            continue
        if b == 41:  # ')'
            if not stack:
                raise ValueError("unexpected ')'")
            node = SexpNode("list", stack.pop())
            pos += 1
            if stack:
                stack[-1].append(node)
                continue
            root = node
            break
        if b == 34:  # '"'
            text, pos = _decode_quoted(payload, pos + 1, 34)
            node = SexpNode("str", text)
        elif b == 124:  # '|'
            text, pos = _decode_quoted(payload, pos + 1, 124)
            node = SexpNode("qsym", text)
        else:
            m = _DELIM_RE.search(payload, pos)
            atom_end = end if m is None else m.start()
            kind, val = _classify_atom(payload[pos:atom_end])
            node = SexpNode(kind, val)
            pos = atom_end
        if stack:
            stack[-1].append(node)
        else:
            root = node
            break

    pos = _skip_ignorable(payload, pos)
    if pos != end:
        raise ValueError(f"trailing content at byte {pos}")
    if root is None:
        raise ValueError("expected a value")
    return root


def _push_escaped_text(text: str, quote: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == quote:
            out.append("\\" + ch)
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\x{ord(ch):02x}")
        else:
            out.append(ch)
    return "".join(out)


def encode_compact_text(node: SexpNode) -> bytes:
    """Encode a `SexpNode` tree back to canonical compact S-expression UTF-8 bytes."""
    parts: list[str] = []
    stack: list[Any] = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            parts.append(item)
            continue
        k = item.kind
        if k == "list":
            children = item.value
            parts.append("(")
            stack.append(")")
            for idx in range(len(children) - 1, -1, -1):
                stack.append(children[idx])
                if idx > 0:
                    stack.append(" ")
        elif k == "sym":
            parts.append(item.value)
        elif k == "qsym":
            parts.append("|" + _push_escaped_text(item.value, "|") + "|")
        elif k == "str":
            parts.append('"' + _push_escaped_text(item.value, '"') + '"')
        elif k == "uint":
            parts.append(str(item.value))
        elif k == "int":
            v = item.value
            if 0 <= v <= U64_MAX:
                parts.append(f"+{v}")
            else:
                parts.append(str(v))
        elif k == "float":
            bits = item.value
            val = struct.unpack("<d", struct.pack("<Q", bits))[0]
            if math.isnan(val):
                parts.append(f"+nan.0x{bits:016x}")
            elif math.isinf(val):
                parts.append("+inf.0" if val > 0 else "-inf.0")
            else:
                s = repr(val)
                if "." not in s and "e" not in s and "E" not in s:
                    s += ".0"
                parts.append(s)
        elif k == "bool":
            parts.append("#true" if item.value else "#false")
        elif k == "sbool":
            parts.append("#t" if item.value else "#f")
        elif k == "nil":
            parts.append("#nil")
        else:
            raise ValueError(f"unknown kind {k!r}")
    return "".join(parts).encode("utf-8")


# =============================================================================
# STRING TABLE & BINARY CODECS (for exact round-trip verification & benches)
# =============================================================================


def build_string_table(
    sym_counts: collections.Counter[str],
    other_strings: set[str],
) -> tuple[list[str], dict[str, int], int]:
    """Assign ids 0..127 to hottest bare symbols (deterministic tie-break), rest sorted.

    Returns (strings_list, str_to_id, table_bytes).
    table_bytes = (U + 1) * 4 + sum(len(s.encode('utf-8'))).
    """
    hot_syms = sorted(sym_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    strings: list[str] = []
    seen: set[str] = set()
    for s, _cnt in hot_syms:
        strings.append(s)
        seen.add(s)
    rest = sorted(other_strings - seen)
    strings.extend(rest)
    str_to_id = {s: i for i, s in enumerate(strings)}
    utf8_bytes = sum(len(s.encode("utf-8")) for s in strings)
    table_bytes = (len(strings) + 1) * 4 + utf8_bytes
    return strings, str_to_id, table_bytes


def _collect_strings_from_tree(
    root: SexpNode,
) -> tuple[collections.Counter[str], set[str]]:
    sym_counts: collections.Counter[str] = collections.Counter()
    other: set[str] = set()
    stack = [root]
    while stack:
        n = stack.pop()
        if n.kind == "list":
            stack.extend(reversed(n.value))
        elif n.kind == "sym":
            sym_counts[n.value] += 1
        elif n.kind in ("qsym", "str"):
            other.add(n.value)
    return sym_counts, other


def _collect_top_level_item_paths(root: SexpNode) -> int:
    """Count top-level seek index entries: direct children of root + direct children of depth-1 lists."""
    if root.kind != "list":
        return 0
    count = len(root.value)
    for child in root.value:
        if child.kind == "list":
            count += len(child.value)
    return count


def encode_string_section(strings: list[str]) -> bytes:
    offsets = bytearray()
    payload = bytearray()
    cur = 0
    for s in strings:
        offsets.extend(struct.pack("<I", cur))
        b = s.encode("utf-8")
        payload.extend(b)
        cur += len(b)
    offsets.extend(struct.pack("<I", cur))
    return bytes(offsets) + bytes(payload)


def decode_string_section(buf: bytes, count: int) -> list[str]:
    out: list[str] = []
    base = (count + 1) * 4
    prev = struct.unpack_from("<I", buf, 0)[0]
    for i in range(1, count + 1):
        nxt = struct.unpack_from("<I", buf, i * 4)[0]
        out.append(buf[base + prev : base + nxt].decode("utf-8"))
        prev = nxt
    return out


def encode_packed_tokens(
    root: SexpNode,
    str_to_id: dict[str, int],
    *,
    with_item_index: bool = False,
) -> tuple[bytes, bytes]:
    """Encode a tree into (token_stream_bytes, item_index_bytes)."""
    out = bytearray()
    item_offsets: list[int] = []
    # Iterative encoding to avoid Python recursion limit up to MAX_DEPTH=1024
    work: list[tuple[SexpNode, int]] = [(root, 0)]
    while work:
        node, depth = work.pop()
        if with_item_index and (depth == 1 or depth == 2):
            item_offsets.append(len(out))
        k = node.kind
        if k == "list":
            children = node.value
            arity = len(children)
            if arity < OP_LIST_SMALL_COUNT:
                out.append(OP_LIST_SMALL_BASE + arity)
            else:
                out.append(OP_LIST_OPEN)
                encode_uleb128(arity, out)
            next_d = depth + 1
            for idx in range(arity - 1, -1, -1):
                work.append((children[idx], next_d))
        elif k == "sym":
            sid = str_to_id[node.value]
            if sid < OP_SYM_SMALL_COUNT:
                out.append(OP_SYM_SMALL_BASE + sid)
            else:
                out.append(OP_SYMBOL)
                encode_uleb128(sid, out)
        elif k == "qsym":
            out.append(OP_QUOTED_SYMBOL)
            encode_uleb128(str_to_id[node.value], out)
        elif k == "str":
            out.append(OP_STR)
            encode_uleb128(str_to_id[node.value], out)
        elif k == "uint":
            v = node.value
            if v < OP_UINT_SMALL_COUNT:
                out.append(OP_UINT_SMALL_BASE + v)
            else:
                out.append(OP_UINT)
                encode_uleb128(v, out)
        elif k == "int":
            out.append(OP_INT)
            encode_sleb128(node.value, out)
        elif k == "float":
            out.append(OP_FLOAT64)
            out.extend(struct.pack("<Q", node.value))
        elif k == "bool":
            out.append(OP_BOOL_TRUE if node.value else OP_BOOL_FALSE)
        elif k == "sbool":
            out.append(OP_SHORT_BOOL_TRUE if node.value else OP_SHORT_BOOL_FALSE)
        elif k == "nil":
            out.append(OP_NIL)
        else:
            raise ValueError(f"unknown kind {k!r}")

    idx_bytes = struct.pack(f"<{len(item_offsets)}I", *item_offsets) if item_offsets else b""
    return bytes(out), idx_bytes


def decode_packed_tokens(tokens: bytes, strings: list[str]) -> SexpNode:
    """Decode a packed token stream back into a `SexpNode` tree."""
    pos = 0
    end = len(tokens)
    # Stack of [remaining_count, items_list]
    stack: list[list[Any]] = []
    root: SexpNode | None = None

    while pos < end:
        op = tokens[pos]
        pos += 1
        if op < OP_LIST_SMALL_COUNT:
            arity = op
            if arity == 0:
                node = SexpNode("list", [])
            else:
                stack.append([arity, []])
                continue
        elif op < OP_SYM_SMALL_BASE:
            node = SexpNode("uint", op - OP_UINT_SMALL_BASE)
        elif op < OP_LIST_OPEN:
            node = SexpNode("sym", strings[op - OP_SYM_SMALL_BASE])
        elif op == OP_LIST_OPEN:
            arity, pos = decode_uleb128(tokens, pos)
            if arity == 0:
                node = SexpNode("list", [])
            else:
                stack.append([arity, []])
                continue
        elif op == OP_SYMBOL:
            sid, pos = decode_uleb128(tokens, pos)
            node = SexpNode("sym", strings[sid])
        elif op == OP_QUOTED_SYMBOL:
            sid, pos = decode_uleb128(tokens, pos)
            node = SexpNode("qsym", strings[sid])
        elif op == OP_STR:
            sid, pos = decode_uleb128(tokens, pos)
            node = SexpNode("str", strings[sid])
        elif op == OP_UINT:
            val, pos = decode_uleb128(tokens, pos)
            node = SexpNode("uint", val)
        elif op == OP_INT:
            val, pos = decode_sleb128(tokens, pos)
            node = SexpNode("int", val)
        elif op == OP_FLOAT64:
            bits = struct.unpack_from("<Q", tokens, pos)[0]
            pos += 8
            node = SexpNode("float", bits)
        elif op == OP_BOOL_FALSE:
            node = SexpNode("bool", False)
        elif op == OP_BOOL_TRUE:
            node = SexpNode("bool", True)
        elif op == OP_SHORT_BOOL_FALSE:
            node = SexpNode("sbool", False)
        elif op == OP_SHORT_BOOL_TRUE:
            node = SexpNode("sbool", True)
        elif op == OP_NIL:
            node = SexpNode("nil", None)
        else:
            raise ValueError(f"unknown opcode {op:#x}")

        while True:
            if not stack:
                root = node
                break
            top = stack[-1]
            top[1].append(node)
            top[0] -= 1
            if top[0] == 0:
                node = SexpNode("list", top[1])
                stack.pop()
            else:
                break
        if root is not None:
            break

    if pos != end or stack or root is None:
        raise ValueError("malformed packed token stream")
    return root


@dataclass
class Fixed4Encoded:
    nodes: bytes
    list_first: bytes
    kids: bytes
    wide_kinds: bytes
    wide_offsets: bytes
    wide_data: bytes
    root_id: int


def encode_fixed4(root: SexpNode, str_to_id: dict[str, int]) -> Fixed4Encoded:
    """Encode into 4-byte `u32` node records + `list_first[L+1]` + `kids[E]` + wide pool."""
    nodes: list[int] = []
    list_first: list[int] = []
    kids: list[int] = []
    wide_kinds = bytearray()
    wide_offsets: list[int] = []
    wide_data = bytearray()

    # Post-order iterative build
    order: list[SexpNode] = []
    visit = [root]
    while visit:
        cur = visit.pop()
        order.append(cur)
        if cur.kind == "list":
            visit.extend(cur.value)
    node_ids: dict[int, int] = {}
    for node in reversed(order):
        k = node.kind
        if k == "list":
            lid = len(list_first)
            list_first.append(len(kids))
            for ch in node.value:
                kids.append(node_ids[id(ch)])
            word = (F4_TAG_LIST << 29) | lid
        elif k == "sym":
            word = (F4_TAG_SYMBOL << 29) | str_to_id[node.value]
        elif k == "qsym":
            word = (F4_TAG_QUOTED_SYMBOL << 29) | str_to_id[node.value]
        elif k == "str":
            word = (F4_TAG_STR << 29) | str_to_id[node.value]
        elif k == "uint":
            v = node.value
            if v <= U29_MAX:
                word = (F4_TAG_UINT_INLINE << 29) | v
            else:
                wid = len(wide_kinds)
                wide_kinds.append(F4_WIDE_UINT64)
                wide_offsets.append(len(wide_data))
                wide_data.extend(struct.pack("<Q", v))
                word = (F4_TAG_WIDE << 29) | wid
        elif k == "int":
            v = node.value
            if I29_MIN <= v <= I29_MAX:
                word = (F4_TAG_INT_INLINE << 29) | (v & U29_MAX)
            else:
                wid = len(wide_kinds)
                wide_kinds.append(F4_WIDE_INT128)
                wide_offsets.append(len(wide_data))
                wide_data.extend(v.to_bytes(16, "little", signed=True))
                word = (F4_TAG_WIDE << 29) | wid
        elif k == "float":
            wid = len(wide_kinds)
            wide_kinds.append(F4_WIDE_FLOAT64)
            wide_offsets.append(len(wide_data))
            wide_data.extend(struct.pack("<Q", node.value))
            word = (F4_TAG_WIDE << 29) | wid
        elif k == "nil":
            word = (F4_TAG_MISC << 29) | 0
        elif k == "bool":
            word = (F4_TAG_MISC << 29) | (2 if node.value else 1)
        elif k == "sbool":
            word = (F4_TAG_MISC << 29) | (4 if node.value else 3)
        else:
            raise ValueError(f"unknown kind {k!r}")
        nid = len(nodes)
        nodes.append(word)
        node_ids[id(node)] = nid

    list_first.append(len(kids))
    return Fixed4Encoded(
        nodes=struct.pack(f"<{len(nodes)}I", *nodes),
        list_first=struct.pack(f"<{len(list_first)}I", *list_first),
        kids=struct.pack(f"<{len(kids)}I", *kids) if kids else b"",
        wide_kinds=bytes(wide_kinds),
        wide_offsets=struct.pack(f"<{len(wide_offsets)}I", *wide_offsets) if wide_offsets else b"",
        wide_data=bytes(wide_data),
        root_id=node_ids[id(root)],
    )


def decode_fixed4(enc: Fixed4Encoded, strings: list[str]) -> SexpNode:
    n_nodes = len(enc.nodes) // 4
    nodes_arr = struct.unpack(f"<{n_nodes}I", enc.nodes)
    list_first = struct.unpack(f"<{len(enc.list_first) // 4}I", enc.list_first)
    kids = struct.unpack(f"<{len(enc.kids) // 4}I", enc.kids) if enc.kids else ()
    wide_offsets = (
        struct.unpack(f"<{len(enc.wide_offsets) // 4}I", enc.wide_offsets)
        if enc.wide_offsets
        else ()
    )
    built: list[SexpNode] = []
    for word in nodes_arr:
        tag = word >> 29
        payload = word & U29_MAX
        if tag == F4_TAG_LIST:
            start = list_first[payload]
            end = list_first[payload + 1]
            built.append(SexpNode("list", [built[kids[i]] for i in range(start, end)]))
        elif tag == F4_TAG_SYMBOL:
            built.append(SexpNode("sym", strings[payload]))
        elif tag == F4_TAG_QUOTED_SYMBOL:
            built.append(SexpNode("qsym", strings[payload]))
        elif tag == F4_TAG_STR:
            built.append(SexpNode("str", strings[payload]))
        elif tag == F4_TAG_UINT_INLINE:
            built.append(SexpNode("uint", payload))
        elif tag == F4_TAG_INT_INLINE:
            v = payload - (1 << 29) if payload & (1 << 28) else payload
            built.append(SexpNode("int", v))
        elif tag == F4_TAG_WIDE:
            wk = enc.wide_kinds[payload]
            off = wide_offsets[payload]
            if wk == F4_WIDE_UINT64:
                built.append(SexpNode("uint", struct.unpack_from("<Q", enc.wide_data, off)[0]))
            elif wk == F4_WIDE_INT128:
                built.append(
                    SexpNode("int", int.from_bytes(enc.wide_data[off : off + 16], "little", signed=True))
                )
            else:
                built.append(SexpNode("float", struct.unpack_from("<Q", enc.wide_data, off)[0]))
        else:
            if payload == 0:
                built.append(SexpNode("nil", None))
            elif payload == 1:
                built.append(SexpNode("bool", False))
            elif payload == 2:
                built.append(SexpNode("bool", True))
            elif payload == 3:
                built.append(SexpNode("sbool", False))
            else:
                built.append(SexpNode("sbool", True))
    return built[enc.root_id]


@dataclass
class Fixed8Encoded:
    nodes: bytes
    wide8: bytes  # u64 and f64 values (8B each)
    wide16: bytes  # i128 values (16B each)


def encode_fixed8(root: SexpNode, str_to_id: dict[str, int]) -> Fixed8Encoded:
    """Encode into pre-order 8-byte `u64` node records with inline arity & subtree skip count."""
    nodes: list[int] = []
    wide8 = bytearray()
    wide16 = bytearray()
    mask60 = (1 << 60) - 1

    # Iterative pre-order with backpatching of subtree_nodes
    stack: list[tuple[SexpNode, int | None]] = [(root, None)]
    open_lists: list[tuple[int, int, int]] = []  # (node_idx, arity, start_idx)
    while stack:
        node, sentinel_idx = stack.pop()
        if sentinel_idx is not None:
            # Close list and patch skip count
            idx, arity = open_lists.pop()[:2]
            skip = len(nodes) - idx
            nodes[idx] = (F8_TAG_LIST << 60) | (arity << 32) | skip
            continue
        k = node.kind
        if k == "list":
            idx = len(nodes)
            arity = len(node.value)
            nodes.append(0)
            open_lists.append((idx, arity, idx))
            stack.append((node, idx))
            for ch in reversed(node.value):
                stack.append((ch, None))
        elif k == "sym":
            nodes.append((F8_TAG_SYMBOL << 60) | str_to_id[node.value])
        elif k == "qsym":
            nodes.append((F8_TAG_QUOTED_SYMBOL << 60) | str_to_id[node.value])
        elif k == "str":
            nodes.append((F8_TAG_STR << 60) | str_to_id[node.value])
        elif k == "uint":
            v = node.value
            if v <= U60_MAX:
                nodes.append((F8_TAG_UINT_INLINE << 60) | v)
            else:
                wid = len(wide8) // 8
                wide8.extend(struct.pack("<Q", v))
                nodes.append((F8_TAG_UINT_WIDE << 60) | wid)
        elif k == "int":
            v = node.value
            if I60_MIN <= v <= I60_MAX:
                nodes.append((F8_TAG_INT_INLINE << 60) | (v & mask60))
            else:
                wid = len(wide16) // 16
                wide16.extend(v.to_bytes(16, "little", signed=True))
                nodes.append((F8_TAG_INT_WIDE << 60) | wid)
        elif k == "float":
            wid = len(wide8) // 8
            wide8.extend(struct.pack("<Q", node.value))
            nodes.append((F8_TAG_FLOAT64 << 60) | wid)
        elif k == "bool":
            nodes.append((F8_TAG_BOOL << 60) | (1 if node.value else 0))
        elif k == "sbool":
            nodes.append((F8_TAG_SHORT_BOOL << 60) | (1 if node.value else 0))
        elif k == "nil":
            nodes.append(F8_TAG_NIL << 60)
        else:
            raise ValueError(f"unknown kind {k!r}")

    return Fixed8Encoded(
        nodes=struct.pack(f"<{len(nodes)}Q", *nodes),
        wide8=bytes(wide8),
        wide16=bytes(wide16),
    )


def decode_fixed8(enc: Fixed8Encoded, strings: list[str]) -> SexpNode:
    n_nodes = len(enc.nodes) // 8
    words = struct.unpack(f"<{n_nodes}Q", enc.nodes)
    mask60 = (1 << 60) - 1
    stack: list[list[Any]] = []
    root: SexpNode | None = None
    for w in words:
        tag = w >> 60
        payload = w & mask60
        if tag == F8_TAG_LIST:
            arity = payload >> 32
            if arity == 0:
                node = SexpNode("list", [])
            else:
                stack.append([arity, []])
                continue
        elif tag == F8_TAG_SYMBOL:
            node = SexpNode("sym", strings[payload])
        elif tag == F8_TAG_QUOTED_SYMBOL:
            node = SexpNode("qsym", strings[payload])
        elif tag == F8_TAG_STR:
            node = SexpNode("str", strings[payload])
        elif tag == F8_TAG_UINT_INLINE:
            node = SexpNode("uint", payload)
        elif tag == F8_TAG_UINT_WIDE:
            node = SexpNode("uint", struct.unpack_from("<Q", enc.wide8, payload * 8)[0])
        elif tag == F8_TAG_INT_INLINE:
            v = payload - (1 << 60) if payload & (1 << 59) else payload
            node = SexpNode("int", v)
        elif tag == F8_TAG_INT_WIDE:
            off = payload * 16
            node = SexpNode("int", int.from_bytes(enc.wide16[off : off + 16], "little", signed=True))
        elif tag == F8_TAG_FLOAT64:
            node = SexpNode("float", struct.unpack_from("<Q", enc.wide8, payload * 8)[0])
        elif tag == F8_TAG_BOOL:
            node = SexpNode("bool", payload != 0)
        elif tag == F8_TAG_SHORT_BOOL:
            node = SexpNode("sbool", payload != 0)
        else:
            node = SexpNode("nil", None)

        while True:
            if not stack:
                root = node
                break
            top = stack[-1]
            top[1].append(node)
            top[0] -= 1
            if top[0] == 0:
                node = SexpNode("list", top[1])
                stack.pop()
            else:
                break
        if root is not None:
            break
    if root is None:
        raise ValueError("empty fixed8 stream")
    return root


# =============================================================================
# STREAMING DOCUMENT ANALYZER (handles m80 without building full Python DOMs)
# =============================================================================


@dataclass
class DocStats:
    rel_path: str
    envelope_bytes: int
    compact_payload_bytes: int
    pretty_payload_bytes: int
    zlib1_payload_bytes: int
    node_counts: dict[str, int] = field(default_factory=dict)
    arity_hist: dict[str, int] = field(default_factory=dict)
    max_arity: int = 0
    max_depth: int = 0
    uint_buckets: dict[str, int] = field(default_factory=dict)
    int_buckets: dict[str, int] = field(default_factory=dict)
    total_nodes: int = 0
    total_edges: int = 0
    span_subtrees: int = 0
    span_descendant_nodes: int = 0
    span_payload_bytes: int = 0
    top_level_index_entries: int = 0
    # Per-doc exact payload byte sums for non-string-id tokens
    list_arity_varint_bytes: int = 0  # sum of (1 + uleb(a)) for a >= 32 + 1 for a < 32
    uint_varint_bytes: int = 0  # sum of 1 for < 32 + (1 + uleb(v)) for >= 32
    int_varint_bytes: int = 0  # sum of (1 + sleb(v))
    f4_wide_count: int = 0
    f4_wide_bytes: int = 0  # wide_kinds(1) + wide_offsets(4) + data(8 or 16)
    f8_wide8_count: int = 0
    f8_wide16_count: int = 0
    sym_counts: collections.Counter[str] = field(default_factory=collections.Counter)
    qsym_counts: collections.Counter[str] = field(default_factory=collections.Counter)
    str_counts: collections.Counter[str] = field(default_factory=collections.Counter)


def _arity_bucket(arity: int) -> str:
    if arity <= 4:
        return str(arity)
    if arity <= 8:
        return "5-8"
    if arity <= 16:
        return "9-16"
    if arity <= 31:
        return "17-31"
    if arity <= 63:
        return "32-63"
    if arity <= 255:
        return "64-255"
    return "256+"


def _uint_bucket(val: int) -> str:
    if val < 32:
        return "0-31"
    if val < 128:
        return "32-127"
    if val < (1 << 14):
        return "128-16383"
    if val <= U29_MAX:
        return "2^14-2^29-1"
    if val <= U60_MAX:
        return "2^29-2^60-1"
    return "2^60-u64max"


def _int_bucket(val: int) -> str:
    if -64 <= val < 64:
        return "-64..63"
    if -8192 <= val < 8192:
        return "-8192..8191"
    if I29_MIN <= val <= I29_MAX:
        return "fits_i29"
    if I60_MIN <= val <= I60_MAX:
        return "fits_i60"
    if I64_MIN <= val <= I64_MAX:
        return "fits_i64"
    return "needs_i128"


def analyze_document_streaming(
    rel_path: str,
    compact_doc: bytes,
    pretty_payload_bytes: int | None = None,
) -> DocStats:
    """Stream-parse one compact `.fab` HIR document into exact distributions and counters."""
    prefix, payload, suffix = split_hir_section(compact_doc)
    if _BAD_CTRL_RE.search(payload) is not None:
        raise ValueError(f"{rel_path}: disallowed control byte in payload")
    envelope_bytes = len(prefix) + len(suffix)
    zlib1_bytes = len(zlib.compress(payload, level=1))
    pretty_payload = pretty_payload_bytes if pretty_payload_bytes is not None else 0

    st = DocStats(
        rel_path=rel_path,
        envelope_bytes=envelope_bytes,
        compact_payload_bytes=len(payload),
        pretty_payload_bytes=max(0, pretty_payload),
        zlib1_payload_bytes=zlib1_bytes,
    )

    counts = collections.Counter()
    arities = collections.Counter()
    u_buckets = collections.Counter()
    i_buckets = collections.Counter()
    sym_counts = st.sym_counts
    qsym_counts = st.qsym_counts
    str_counts = st.str_counts

    end = len(payload)
    pos = 0
    # Stack entries: [child_count, is_head_checked, start_byte_pos, is_span]
    # Using parallel arrays avoids tuple allocation overhead on millions of lists.
    st_count: list[int] = []
    st_span_head: list[int] = []  # 0 = unchecked, 1 = span, 2 = not span
    st_start: list[int] = []
    span_depth = 0
    max_depth = 0
    max_arity = 0
    total_nodes = 0
    total_edges = 0
    top_seek = 0
    list_varint = 0
    uint_varint = 0
    int_varint = 0
    f4_wide_cnt = 0
    f4_wide_b = 0
    f8_w8 = 0
    f8_w16 = 0

    delim_search = _DELIM_RE.search
    non_ws_search = _NON_WS_RE.search

    while True:
        m_ws = non_ws_search(payload, pos)
        if m_ws is None:
            if st_count:
                raise ValueError(f"{rel_path}: unterminated list")
            break
        pos = m_ws.start()
        b = payload[pos]
        if b == 59:  # ';'
            nl = payload.find(b"\n", pos + 1)
            pos = end if nl < 0 else nl + 1
            continue
        if b == 40:  # '('
            depth = len(st_count)
            if depth >= MAX_DEPTH:
                raise ValueError(f"{rel_path}: nesting too deep")
            if depth == 1 or depth == 2:
                top_seek += 1
            if depth > 0:
                st_count[-1] += 1
                total_edges += 1
                if st_span_head[-1] == 0:
                    st_span_head[-1] = 2
            st_count.append(0)
            st_span_head.append(0)
            st_start.append(pos)
            if depth + 1 > max_depth:
                max_depth = depth + 1
            total_nodes += 1
            if span_depth > 0:
                st.span_descendant_nodes += 1
            counts["list"] += 1
            pos += 1
            continue
        if b == 41:  # ')'
            if not st_count:
                raise ValueError(f"{rel_path}: unexpected ')'")
            arity = st_count.pop()
            is_span = st_span_head.pop()
            start_b = st_start.pop()
            if arity > max_arity:
                max_arity = arity
            arities[_arity_bucket(arity)] += 1
            if arity < OP_LIST_SMALL_COUNT:
                list_varint += 1
            else:
                list_varint += 1 + uleb128_len(arity)
            if is_span == 1:
                span_depth -= 1
                if span_depth == 0:
                    st.span_payload_bytes += (pos + 1) - start_b
            pos += 1
            if not st_count:
                break
            continue

        depth = len(st_count)
        if depth == 1 or depth == 2:
            top_seek += 1
        if depth > 0:
            st_count[-1] += 1
            total_edges += 1
        total_nodes += 1
        if span_depth > 0:
            st.span_descendant_nodes += 1

        if b == 34:  # '"'
            if depth > 0 and st_span_head[-1] == 0:
                st_span_head[-1] = 2
            text, pos = _decode_quoted(payload, pos + 1, 34)
            counts["str"] += 1
            str_counts[text] += 1
        elif b == 124:  # '|'
            if depth > 0 and st_span_head[-1] == 0:
                st_span_head[-1] = 2
            text, pos = _decode_quoted(payload, pos + 1, 124)
            counts["qsym"] += 1
            qsym_counts[text] += 1
        else:
            m = delim_search(payload, pos)
            atom_end = end if m is None else m.start()
            raw = payload[pos:atom_end]
            pos = atom_end
            c0 = raw[0]
            # Fast path for common bare symbols (starts with letter, '$', '@', '_', etc.)
            if 97 <= c0 <= 122 or 65 <= c0 <= 90 or c0 in (36, 64, 95):
                counts["sym"] += 1
                sym_counts[raw.decode("utf-8")] += 1
                if depth > 0 and st_span_head[-1] == 0:
                    if raw == b"span" and depth > 1:
                        st_span_head[-1] = 1
                        if span_depth == 0:
                            # Count the enclosing `(span` list node + this `span` symbol itself.
                            st.span_descendant_nodes += 2
                        span_depth += 1
                        st.span_subtrees += 1
                    else:
                        st_span_head[-1] = 2
            else:
                if depth > 0 and st_span_head[-1] == 0:
                    st_span_head[-1] = 2
                kind, val = _classify_atom(raw)
                counts[kind] += 1
                if kind == "sym":
                    sym_counts[val] += 1
                elif kind == "uint":
                    u_buckets[_uint_bucket(val)] += 1
                    uint_varint += 1 if val < OP_UINT_SMALL_COUNT else 1 + uleb128_len(val)
                    if val > U29_MAX:
                        f4_wide_cnt += 1
                        f4_wide_b += 1 + 4 + 8
                    if val > U60_MAX:
                        f8_w8 += 1
                elif kind == "int":
                    i_buckets[_int_bucket(val)] += 1
                    int_varint += 1 + sleb128_len(val)
                    if val < I29_MIN or val > I29_MAX:
                        f4_wide_cnt += 1
                        f4_wide_b += 1 + 4 + 16
                    if val < I60_MIN or val > I60_MAX:
                        f8_w16 += 1
                elif kind == "float":
                    f4_wide_cnt += 1
                    f4_wide_b += 1 + 4 + 8
                    f8_w8 += 1

        if not st_count:
            break

    pos = _skip_ignorable(payload, pos)
    if pos != end:
        raise ValueError(f"{rel_path}: trailing content at byte {pos}")

    st.node_counts = dict(counts)
    st.arity_hist = dict(arities)
    st.max_arity = max_arity
    st.max_depth = max_depth
    st.uint_buckets = dict(u_buckets)
    st.int_buckets = dict(i_buckets)
    st.total_nodes = total_nodes
    st.total_edges = total_edges
    st.top_level_index_entries = top_seek
    st.list_arity_varint_bytes = list_varint
    st.uint_varint_bytes = uint_varint
    st.int_varint_bytes = int_varint
    st.f4_wide_count = f4_wide_cnt
    st.f4_wide_bytes = f4_wide_b
    st.f8_wide8_count = f8_w8
    st.f8_wide16_count = f8_w16
    return st


# =============================================================================
# EXACT BYTE BREAKDOWN CALCULATOR
# =============================================================================


def _compute_string_id_stream_bytes(
    sym_counts: collections.Counter[str],
    qsym_counts: collections.Counter[str],
    str_counts: collections.Counter[str],
    str_to_id: dict[str, int],
) -> tuple[int, int]:
    """Return (packed_str_ref_bytes, sym_small_hits)."""
    total = 0
    small_hits = 0
    for s, cnt in sym_counts.items():
        sid = str_to_id[s]
        if sid < OP_SYM_SMALL_COUNT:
            total += cnt
            small_hits += cnt
        else:
            total += cnt * (1 + uleb128_len(sid))
    for s, cnt in qsym_counts.items():
        total += cnt * (1 + uleb128_len(str_to_id[s]))
    for s, cnt in str_counts.items():
        total += cnt * (1 + uleb128_len(str_to_id[s]))
    return total, small_hits


def _build_global_string_table(docs: list[DocStats]) -> tuple[dict[str, int], int, int, int]:
    """Build shared package-wide string table; return (str_to_id, unique_count, utf8_bytes, table_bytes)."""
    sym_total: collections.Counter[str] = collections.Counter()
    other: set[str] = set()
    for d in docs:
        sym_total.update(d.sym_counts)
        other.update(d.qsym_counts.keys())
        other.update(d.str_counts.keys())
    strings, str_to_id, table_bytes = build_string_table(sym_total, other)
    utf8_bytes = table_bytes - (len(strings) + 1) * 4
    return str_to_id, len(strings), utf8_bytes, table_bytes


def compute_layout_table(
    docs: list[DocStats],
    package_json_bytes: int,
) -> dict[str, Any]:
    """Compute exact byte breakdowns for all candidate layouts across a captured package."""
    n_docs = len(docs)
    total_env = sum(d.envelope_bytes for d in docs)
    total_pretty_payload = sum(d.pretty_payload_bytes for d in docs)
    total_compact_payload = sum(d.compact_payload_bytes for d in docs)
    total_zlib1_payload = sum(d.zlib1_payload_bytes for d in docs)
    total_nodes = sum(d.total_nodes for d in docs)
    total_edges = sum(d.total_edges for d in docs)
    total_lists = sum(d.node_counts.get("list", 0) for d in docs)
    total_syms = sum(d.node_counts.get("sym", 0) for d in docs)
    total_qsyms = sum(d.node_counts.get("qsym", 0) for d in docs)
    total_strs = sum(d.node_counts.get("str", 0) for d in docs)
    total_floats = sum(d.node_counts.get("float", 0) for d in docs)
    total_bools = sum(d.node_counts.get("bool", 0) for d in docs)
    total_sbools = sum(d.node_counts.get("sbool", 0) for d in docs)
    total_nils = sum(d.node_counts.get("nil", 0) for d in docs)
    total_list_varint = sum(d.list_arity_varint_bytes for d in docs)
    total_uint_varint = sum(d.uint_varint_bytes for d in docs)
    total_int_varint = sum(d.int_varint_bytes for d in docs)
    total_f4_wide_b = sum(d.f4_wide_bytes for d in docs)
    total_f8_wide_b = sum(d.f8_wide8_count * 8 + d.f8_wide16_count * 16 for d in docs)
    total_seek_entries = sum(d.top_level_index_entries for d in docs)
    total_seek_bytes = total_seek_entries * 4
    total_span_subtrees = sum(d.span_subtrees for d in docs)
    total_span_nodes = sum(d.span_descendant_nodes for d in docs)
    total_span_bytes = sum(d.span_payload_bytes for d in docs)

    # Per-document string table aggregates
    per_doc_str_unique_sum = 0
    per_doc_str_table_bytes = 0
    per_doc_packed_str_ref_bytes = 0
    per_doc_sym_small_hits = 0
    for d in docs:
        other = set(d.qsym_counts.keys()) | set(d.str_counts.keys())
        strings, s2i, t_bytes = build_string_table(d.sym_counts, other)
        per_doc_str_unique_sum += len(strings)
        per_doc_str_table_bytes += t_bytes
        ref_b, hits = _compute_string_id_stream_bytes(d.sym_counts, d.qsym_counts, d.str_counts, s2i)
        per_doc_packed_str_ref_bytes += ref_b
        per_doc_sym_small_hits += hits

    # Shared package-wide string table
    shared_s2i, shared_str_unique, shared_str_utf8, shared_str_table_bytes = _build_global_string_table(docs)
    shared_packed_str_ref_bytes = 0
    shared_sym_small_hits = 0
    for d in docs:
        ref_b, hits = _compute_string_id_stream_bytes(d.sym_counts, d.qsym_counts, d.str_counts, shared_s2i)
        shared_packed_str_ref_bytes += ref_b
        shared_sym_small_hits += hits

    # Packed scalar fixed-width bytes (float=9B, bool/sbool/nil=1B each)
    packed_fixed_atoms = total_floats * 9 + total_bools + total_sbools + total_nils
    packed_non_str_stream = total_list_varint + total_uint_varint + total_int_varint + packed_fixed_atoms

    # Header + TOC exact costs:
    # - Fixed4 per-doc: sections = {nodes, list_first, kids, wide_kinds/offsets/data (1-3 if non-empty), strings}
    #   Count exact sections per doc (nodes + list_first + kids + strings = 4, + wide_meta/data if wide > 0)
    f4_hdr_per_doc = sum(
        BFAB_HEADER_BYTES + BFAB_TOC_ENTRY_BYTES * (4 + (3 if d.f4_wide_count > 0 else 0))
        for d in docs
    )
    f4_hdr_shared = (
        BFAB_HEADER_BYTES
        + BFAB_TOC_ENTRY_BYTES  # 1 package-level STRINGS section in shared container
        + sum(
            BFAB_HEADER_BYTES + BFAB_TOC_ENTRY_BYTES * (3 + (3 if d.f4_wide_count > 0 else 0))
            for d in docs
        )
    )
    f4_nodes_b = total_nodes * 4
    f4_list_first_b = (total_lists + n_docs) * 4
    f4_kids_b = total_edges * 4

    # Fixed8 per-doc: sections = {nodes, strings, [wide8], [wide16]}
    f8_hdr_per_doc = sum(
        BFAB_HEADER_BYTES
        + BFAB_TOC_ENTRY_BYTES * (2 + (1 if d.f8_wide8_count > 0 else 0) + (1 if d.f8_wide16_count > 0 else 0))
        for d in docs
    )
    f8_hdr_shared = (
        BFAB_HEADER_BYTES
        + BFAB_TOC_ENTRY_BYTES
        + sum(
            BFAB_HEADER_BYTES
            + BFAB_TOC_ENTRY_BYTES * (1 + (1 if d.f8_wide8_count > 0 else 0) + (1 if d.f8_wide16_count > 0 else 0))
            for d in docs
        )
    )
    f8_nodes_b = total_nodes * 8

    # Packed per-doc: sections = {tokens, strings, [item_index]}
    pk_hdr_per_doc = n_docs * (BFAB_HEADER_BYTES + BFAB_TOC_ENTRY_BYTES * 2)
    pk_hdr_per_doc_idx = n_docs * (BFAB_HEADER_BYTES + BFAB_TOC_ENTRY_BYTES * 3)
    pk_hdr_shared = BFAB_HEADER_BYTES + BFAB_TOC_ENTRY_BYTES + n_docs * (BFAB_HEADER_BYTES + BFAB_TOC_ENTRY_BYTES)
    pk_hdr_shared_idx = (
        BFAB_HEADER_BYTES + BFAB_TOC_ENTRY_BYTES + n_docs * (BFAB_HEADER_BYTES + BFAB_TOC_ENTRY_BYTES * 2)
    )

    def row(
        key: str,
        label: str,
        *,
        header_toc: int = 0,
        strings: int = 0,
        wide: int = 0,
        stream: int = 0,
        child_idx: int = 0,
        seek_idx: int = 0,
    ) -> dict[str, Any]:
        payload_total = header_toc + strings + wide + stream + child_idx + seek_idx
        return {
            "key": key,
            "label": label,
            "header_toc_bytes": header_toc,
            "string_table_bytes": strings,
            "wide_pool_bytes": wide,
            "stream_or_nodes_bytes": stream,
            "child_index_bytes": child_idx,
            "seek_index_bytes": seek_idx,
            "payload_total_bytes": payload_total,
            "with_envelope_bytes": payload_total + total_env,
            "ratio_vs_compact": round(payload_total / total_compact_payload, 4) if total_compact_payload else 0.0,
            "ratio_vs_pretty": round(payload_total / total_pretty_payload, 4) if total_pretty_payload else 0.0,
            "bytes_per_node": round(payload_total / total_nodes, 3) if total_nodes else 0.0,
        }

    layouts = [
        row("pretty_text", "Pretty text (historical baseline)", stream=total_pretty_payload),
        row("compact_text", "Compact text (B1/B2 baseline)", stream=total_compact_payload),
        row(
            "zlib1_compact",
            "Compact text + zlib level 1 (per-doc)",
            header_toc=n_docs * ZLIB_HEADER_BYTES,
            stream=total_zlib1_payload,
        ),
        row(
            "fixed4_per_doc",
            "Fixed 4B nodes + kids (per-doc strings)",
            header_toc=f4_hdr_per_doc,
            strings=per_doc_str_table_bytes,
            wide=total_f4_wide_b,
            stream=f4_nodes_b,
            child_idx=f4_list_first_b + f4_kids_b,
        ),
        row(
            "fixed4_shared",
            "Fixed 4B nodes + kids (shared strings)",
            header_toc=f4_hdr_shared,
            strings=shared_str_table_bytes,
            wide=total_f4_wide_b,
            stream=f4_nodes_b,
            child_idx=f4_list_first_b + f4_kids_b,
        ),
        row(
            "fixed8_per_doc",
            "Fixed 8B nodes w/ inline skip (per-doc strings)",
            header_toc=f8_hdr_per_doc,
            strings=per_doc_str_table_bytes,
            wide=total_f8_wide_b,
            stream=f8_nodes_b,
        ),
        row(
            "fixed8_shared",
            "Fixed 8B nodes w/ inline skip (shared strings)",
            header_toc=f8_hdr_shared,
            strings=shared_str_table_bytes,
            wide=total_f8_wide_b,
            stream=f8_nodes_b,
        ),
        row(
            "packed_per_doc",
            "Packed varint tokens (per-doc strings)",
            header_toc=pk_hdr_per_doc,
            strings=per_doc_str_table_bytes,
            stream=packed_non_str_stream + per_doc_packed_str_ref_bytes,
        ),
        row(
            "packed_per_doc_idx",
            "Packed varint tokens + item index (per-doc strings)",
            header_toc=pk_hdr_per_doc_idx,
            strings=per_doc_str_table_bytes,
            stream=packed_non_str_stream + per_doc_packed_str_ref_bytes,
            seek_idx=total_seek_bytes,
        ),
        row(
            "packed_shared",
            "Packed varint tokens (shared strings)",
            header_toc=pk_hdr_shared,
            strings=shared_str_table_bytes,
            stream=packed_non_str_stream + shared_packed_str_ref_bytes,
        ),
        row(
            "packed_shared_idx",
            "Packed varint tokens + item index (shared strings)",
            header_toc=pk_hdr_shared_idx,
            strings=shared_str_table_bytes,
            stream=packed_non_str_stream + shared_packed_str_ref_bytes,
            seek_idx=total_seek_bytes,
        ),
    ]

    # Merge distributions across package
    node_counts: collections.Counter[str] = collections.Counter()
    arity_hist: collections.Counter[str] = collections.Counter()
    uint_buckets: collections.Counter[str] = collections.Counter()
    int_buckets: collections.Counter[str] = collections.Counter()
    for d in docs:
        node_counts.update(d.node_counts)
        arity_hist.update(d.arity_hist)
        uint_buckets.update(d.uint_buckets)
        int_buckets.update(d.int_buckets)

    total_str_occurrences = total_syms + total_qsyms + total_strs
    return {
        "document_count": n_docs,
        "package_json_bytes": package_json_bytes,
        "envelope_bytes": total_env,
        "pretty_payload_bytes": total_pretty_payload,
        "compact_payload_bytes": total_compact_payload,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "max_depth": max((d.max_depth for d in docs), default=0),
        "max_arity": max((d.max_arity for d in docs), default=0),
        "node_counts": dict(node_counts),
        "arity_hist": dict(arity_hist),
        "uint_buckets": dict(uint_buckets),
        "int_buckets": dict(int_buckets),
        "span_stats": {
            "subtrees": total_span_subtrees,
            "descendant_nodes": total_span_nodes,
            "payload_bytes": total_span_bytes,
            "pct_of_nodes": round(100.0 * total_span_nodes / total_nodes, 2) if total_nodes else 0.0,
            "pct_of_compact_bytes": round(100.0 * total_span_bytes / total_compact_payload, 2) if total_compact_payload else 0.0,
        },
        "strings": {
            "total_occurrences": total_str_occurrences,
            "sym_occurrences": total_syms,
            "qsym_occurrences": total_qsyms,
            "str_occurrences": total_strs,
            "per_doc_unique_sum": per_doc_str_unique_sum,
            "shared_unique": shared_str_unique,
            "shared_utf8_bytes": shared_str_utf8,
            "per_doc_table_bytes": per_doc_str_table_bytes,
            "shared_table_bytes": shared_str_table_bytes,
            "duplication_ratio_shared": round(total_str_occurrences / shared_str_unique, 2) if shared_str_unique else 0.0,
            "duplication_ratio_per_doc": round(total_str_occurrences / per_doc_str_unique_sum, 2) if per_doc_str_unique_sum else 0.0,
            "per_doc_sym_small_hit_pct": round(100.0 * per_doc_sym_small_hits / total_syms, 2) if total_syms else 0.0,
            "shared_sym_small_hit_pct": round(100.0 * shared_sym_small_hits / total_syms, 2) if total_syms else 0.0,
        },
        "seek_index_entries": total_seek_entries,
        "layouts": layouts,
    }


# =============================================================================
# DIRECT BYTE-BACKED SCAN MICROBENCHMARKS (Python reference — NOT Faber/Wasm)
# =============================================================================


def _scan_compact_text_count(payload: bytes) -> tuple[int, int, int]:
    """Scan compact text payload directly from bytes counting (lists, syms, other_atoms)."""
    lists = 0
    syms = 0
    others = 0
    end = len(payload)
    pos = 0
    delim_search = _DELIM_RE.search
    while pos < end:
        b = payload[pos]
        if b == 40:
            lists += 1
            pos += 1
        elif b == 41 or b == 32 or b == 10 or b == 13 or b == 9:
            pos += 1
        elif b == 34 or b == 124:
            q = b
            others += 1
            pos += 1
            while pos < end:
                c = payload[pos]
                if c == 92:
                    pos += 2
                elif c == q:
                    pos += 1
                    break
                else:
                    pos += 1
        else:
            m = delim_search(payload, pos)
            pos = end if m is None else m.start()
            if 97 <= b <= 122 or 65 <= b <= 90 or b in (36, 64, 95):
                syms += 1
            else:
                others += 1
    return lists, syms, others


def _scan_packed_tokens_count(tokens: bytes) -> tuple[int, int, int]:
    """Scan packed varint token stream directly from bytes counting (lists, syms, other_atoms)."""
    lists = 0
    syms = 0
    others = 0
    pos = 0
    end = len(tokens)
    while pos < end:
        op = tokens[pos]
        pos += 1
        if op < OP_LIST_SMALL_COUNT:
            lists += 1
        elif op < OP_SYM_SMALL_BASE:
            others += 1
        elif op < OP_LIST_OPEN:
            syms += 1
        elif op == OP_LIST_OPEN:
            lists += 1
            while tokens[pos] & 0x80:
                pos += 1
            pos += 1
        elif op == OP_SYMBOL:
            syms += 1
            while tokens[pos] & 0x80:
                pos += 1
            pos += 1
        elif op in (OP_QUOTED_SYMBOL, OP_STR, OP_UINT, OP_INT):
            others += 1
            while tokens[pos] & 0x80:
                pos += 1
            pos += 1
        elif op == OP_FLOAT64:
            others += 1
            pos += 8
        else:
            others += 1
    return lists, syms, others


def _scan_fixed4_count(nodes_bytes: bytes) -> tuple[int, int, int]:
    """Scan fixed 4-byte node array via memoryview('I') counting (lists, syms, other_atoms)."""
    lists = 0
    syms = 0
    others = 0
    mv = memoryview(nodes_bytes).cast("I")
    for word in mv:
        tag = word >> 29
        if tag == F4_TAG_LIST:
            lists += 1
        elif tag == F4_TAG_SYMBOL:
            syms += 1
        else:
            others += 1
    return lists, syms, others


def _scan_fixed8_count(nodes_bytes: bytes) -> tuple[int, int, int]:
    """Scan fixed 8-byte node array via memoryview('Q') counting (lists, syms, other_atoms)."""
    lists = 0
    syms = 0
    others = 0
    mv = memoryview(nodes_bytes).cast("Q")
    for word in mv:
        tag = word >> 60
        if tag == F8_TAG_LIST:
            lists += 1
        elif tag == F8_TAG_SYMBOL:
            syms += 1
        else:
            others += 1
    return lists, syms, others


def _scan_fixed8_skip_spans(nodes_bytes: bytes, span_sym_id: int) -> tuple[int, int]:
    """Scan fixed 8-byte node array skipping `(span ...)` subtrees in O(1) via inline skip count."""
    visited = 0
    skipped = 0
    mv = memoryview(nodes_bytes).cast("Q")
    n = len(mv)
    i = 0
    list_tag = F8_TAG_LIST
    sym_word = (F8_TAG_SYMBOL << 60) | span_sym_id
    while i < n:
        w = mv[i]
        if (w >> 60) == list_tag and i + 1 < n and mv[i + 1] == sym_word:
            skip = w & 0xFFFFFFFF
            skipped += 1
            i += skip
            continue
        visited += 1
        i += 1
    return visited, skipped


def _scan_compact_skip_spans(payload: bytes) -> tuple[int, int]:
    """Scan compact text skipping `(span ...)` subtrees by matching balanced parens."""
    visited = 0
    skipped = 0
    end = len(payload)
    pos = 0
    delim_search = _DELIM_RE.search
    while pos < end:
        b = payload[pos]
        if b == 40:
            if payload[pos + 1 : pos + 6] in (b"span ", b"span)"):
                skipped += 1
                depth = 1
                pos += 5
                while pos < end and depth > 0:
                    c = payload[pos]
                    if c == 40:
                        depth += 1
                        pos += 1
                    elif c == 41:
                        depth -= 1
                        pos += 1
                    elif c == 34:
                        pos += 1
                        while pos < end:
                            sc = payload[pos]
                            if sc == 92:
                                pos += 2
                            elif sc == 34:
                                pos += 1
                                break
                            else:
                                pos += 1
                    else:
                        pos += 1
                continue
            visited += 1
            pos += 1
        elif b == 41 or b == 32 or b == 10 or b == 13 or b == 9:
            pos += 1
        elif b == 34 or b == 124:
            q = b
            visited += 1
            pos += 1
            while pos < end:
                c = payload[pos]
                if c == 92:
                    pos += 2
                elif c == q:
                    pos += 1
                    break
                else:
                    pos += 1
        else:
            m = delim_search(payload, pos)
            pos = end if m is None else m.start()
            visited += 1
    return visited, skipped


def benchmark_scan(compact_doc: bytes, *, repeats: int = 5) -> dict[str, Any]:
    """Benchmark Python reference direct byte-backed scans on one real HIR document."""
    _prefix, payload, _suffix = split_hir_section(compact_doc)
    tree = parse_sexp_tree(payload)
    sym_counts, other = _collect_strings_from_tree(tree)
    strings, str_to_id, str_table_bytes = build_string_table(sym_counts, other)
    packed_bytes, _ = encode_packed_tokens(tree, str_to_id)
    f4 = encode_fixed4(tree, str_to_id)
    f8 = encode_fixed8(tree, str_to_id)
    span_id = str_to_id.get("span", -1)

    # Sanity-check exact round-trip parity on this document before timing
    assert decode_packed_tokens(packed_bytes, strings).semantic_eq(tree)
    assert decode_fixed4(f4, strings).semantic_eq(tree)
    assert decode_fixed8(f8, strings).semantic_eq(tree)

    c_res = _scan_compact_text_count(payload)
    p_res = _scan_packed_tokens_count(packed_bytes)
    f4_res = _scan_fixed4_count(f4.nodes)
    f8_res = _scan_fixed8_count(f8.nodes)
    assert c_res == p_res == f4_res == f8_res, (c_res, p_res, f4_res, f8_res)
    total_nodes = sum(c_res)

    def bench(name: str, fn: Any, byte_len: int) -> dict[str, Any]:
        times: list[float] = []
        # 1 warmup
        fn()
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        med_s = scale._median(times)
        return {
            "name": name,
            "bytes": byte_len,
            "median_ms": round(med_s * 1000.0, 2),
            "nodes_per_s": round(total_nodes / med_s) if med_s > 0 else 0,
            "mib_per_s": round((byte_len / (1024 * 1024)) / med_s, 1) if med_s > 0 else 0.0,
        }

    results = [
        bench("compact_text_scan", lambda: _scan_compact_text_count(payload), len(payload)),
        bench("packed_tokens_scan", lambda: _scan_packed_tokens_count(packed_bytes), len(packed_bytes)),
        bench("fixed4_nodes_scan", lambda: _scan_fixed4_count(f4.nodes), len(f4.nodes)),
        bench("fixed8_nodes_scan", lambda: _scan_fixed8_count(f8.nodes), len(f8.nodes)),
    ]
    if span_id >= 0:
        results.append(bench("compact_skip_spans", lambda: _scan_compact_skip_spans(payload), len(payload)))
        results.append(bench("fixed8_skip_spans", lambda: _scan_fixed8_skip_spans(f8.nodes, span_id), len(f8.nodes)))

    return {
        "total_nodes": total_nodes,
        "compact_bytes": len(payload),
        "packed_token_bytes": len(packed_bytes),
        "string_table_bytes": str_table_bytes,
        "fixed4_nodes_bytes": len(f4.nodes),
        "fixed8_nodes_bytes": len(f8.nodes),
        "repeats": repeats,
        "note": "Python 3.13 reference microbenchmark (NOT Rust or Faber/Wasm runtime)",
        "scans": results,
    }


# =============================================================================
# TRANSPORT CAPTURE (using a local shim that advertises current HIR schema)
# =============================================================================


def detect_hir_schema_version(repo_root: pathlib.Path = REPO_ROOT) -> int:
    artifact_rs = repo_root / "crates" / "radix-hir-fhir" / "src" / "artifact.rs"
    text = artifact_rs.read_text(encoding="utf-8")
    m = re.search(r"pub\s+const\s+SCHEMA_VERSION:\s*u32\s*=\s*(\d+)\s*;", text)
    if not m:
        raise RuntimeError(f"could not detect HIR SCHEMA_VERSION in {artifact_rs}")
    return int(m.group(1))


def capture_package_documents(
    faber_bin: str,
    vendor_home: pathlib.Path | None,
    consumer_dir: pathlib.Path,
    dest_dir: pathlib.Path,
    *,
    hir_schema: int,
    compact_hir: bool,
    omit_local_providers: bool = True,
) -> tuple[int, list[tuple[str, pathlib.Path]]]:
    """Capture reduced HIR package documents via `faber emit --target wasm` + shim."""
    if dest_dir.exists():
        raise FileExistsError(f"capture destination already exists: {dest_dir}")
    with tempfile.TemporaryDirectory(prefix="faber-bfab-shim-") as tmp:
        root = pathlib.Path(tmp)
        home_dir = root / "home"
        emit_dir = home_dir / ".faber" / "emitters"
        emit_dir.mkdir(parents=True, exist_ok=True)
        caps = {
            "protocol_version": 1,
            "target": "wasm",
            "description": "BFAB H1 layout study capture shim",
            "output_extension": "wasm",
            "supports_package": True,
            "supports_build": True,
            "supports_run": False,
            "package_omit_local_providers": omit_local_providers,
            "package_compact_hir": compact_hir,
            "input_tiers": ["hir"],
            "schema_versions": {"hir": hir_schema},
        }
        caps_file = root / "caps.json"
        caps_file.write_text(json.dumps(caps), encoding="utf-8")
        shim = emit_dir / "faber-emit-wasm"
        shim.write_text(
            f'#!/bin/sh\nif [ "$1" = "capabilities" ]; then\n  cat "{caps_file}"\n'
            f'else\n  cp -R "$2" "{dest_dir}"\n  printf "\\0asm\\1\\0\\0\\0"\nfi\n',
            encoding="utf-8",
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        out_wasm = root / "out.wasm"
        cmd = [faber_bin, "emit", "--target", "wasm"]
        if vendor_home is not None:
            cmd.extend(["--library-home", str(vendor_home)])
        cmd.extend(["-o", str(out_wasm), str(consumer_dir)])
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"faber emit failed rc={proc.returncode}:\n{proc.stderr}\n{proc.stdout}")

    pkg_path = dest_dir / "package.json"
    pkg_bytes = pkg_path.stat().st_size
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    docs = [(mod["document"], dest_dir / mod["document"]) for mod in pkg["modules"]]
    return pkg_bytes, docs


def study_target(
    label: str,
    faber_bin: str,
    vendor_home: pathlib.Path | None,
    consumer_dir: pathlib.Path,
    *,
    hir_schema: int,
    run_scan_bench: bool = False,
    bench_repeats: int = 5,
) -> dict[str, Any]:
    """Capture pretty + compact reduced transports, analyze every doc, compute layout table."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"faber-bfab-{label}-") as tmp:
        root = pathlib.Path(tmp)
        compact_dir = root / "compact"
        pretty_dir = root / "pretty"
        pkg_bytes, compact_docs = capture_package_documents(
            faber_bin,
            vendor_home,
            consumer_dir,
            compact_dir,
            hir_schema=hir_schema,
            compact_hir=True,
            omit_local_providers=True,
        )
        _pretty_pkg_bytes, pretty_docs = capture_package_documents(
            faber_bin,
            vendor_home,
            consumer_dir,
            pretty_dir,
            hir_schema=hir_schema,
            compact_hir=False,
            omit_local_providers=True,
        )
        pretty_payload_sizes = {}
        for rel, p in pretty_docs:
            _pre, p_pay, _suf = split_hir_section(p.read_bytes())
            pretty_payload_sizes[rel] = len(p_pay)

        doc_stats: list[DocStats] = []
        largest_rel = ""
        largest_size = -1
        for rel, path in compact_docs:
            data = path.read_bytes()
            if len(data) > largest_size:
                largest_size = len(data)
                largest_rel = rel
            doc_stats.append(analyze_document_streaming(rel, data, pretty_payload_sizes.get(rel)))

        summary = compute_layout_table(doc_stats, pkg_bytes)
        scan_bench = None
        if run_scan_bench and largest_rel:
            scan_bench = benchmark_scan((compact_dir / largest_rel).read_bytes(), repeats=bench_repeats)
            scan_bench["document"] = largest_rel

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "label": label,
        "elapsed_s": elapsed_s,
        "largest_document": largest_rel,
        "largest_compact_bytes": largest_size,
        "summary": summary,
        "scan_benchmark": scan_bench,
    }


def _fmt_mib(b: int) -> str:
    return f"{b / (1024 * 1024):.2f} MiB"


def _fmt_kib(b: int) -> str:
    return f"{b / 1024:.1f} KiB"


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("## BFAB H1 Layout Study Summary")
    lines.append("")
    lines.append(
        f"- **Revision**: `{report['git_head']}` | **HIR schema**: `{report['hir_schema']}` | "
        f"**Host**: `{report['host']['machine']}` ({report['host']['cpu']}), Python `{report['host']['python']}`"
    )
    lines.append("")
    lines.append("### Corpus & Node Overview (reduced carriage, `package_omit_local_providers: true`)")
    lines.append("")
    lines.append("| Target | Docs | Total Nodes | Edges | Lists | Syms | Strs | Ints | Max Depth | Max Arity | `span` Nodes % | Unique Strs (Per-Doc Σ / Shared) | Dup Ratio (Shared) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for t in report["targets"]:
        s = t["summary"]
        nc = s["node_counts"]
        st = s["strings"]
        ints = nc.get("uint", 0) + nc.get("int", 0)
        lines.append(
            f"| `{t['label']}` | {s['document_count']} | {s['total_nodes']:,} | {s['total_edges']:,} | "
            f"{nc.get('list', 0):,} | {nc.get('sym', 0):,} | {nc.get('str', 0):,} | {ints:,} | "
            f"{s['max_depth']} | {s['max_arity']} | {s['span_stats']['pct_of_nodes']:.1f}% | "
            f"{st['per_doc_unique_sum']:,} / {st['shared_unique']:,} | {st['duplication_ratio_shared']:.1f}× |"
        )
    lines.append("")
    for t in report["targets"]:
        s = t["summary"]
        lines.append(f"### Layout Byte Breakdown: `{t['label']}`")
        lines.append("")
        lines.append("| Layout | Header/TOC | String Table | Wide Pool | Stream / Nodes | Child Idx | Seek Idx | Payload Total | vs Compact | vs Pretty | B/node |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in s["layouts"]:
            lines.append(
                f"| {row['label']} | {row['header_toc_bytes']:,} | {row['string_table_bytes']:,} | "
                f"{row['wide_pool_bytes']:,} | {row['stream_or_nodes_bytes']:,} | {row['child_index_bytes']:,} | "
                f"{row['seek_index_bytes']:,} | {row['payload_total_bytes']:,} | {row['ratio_vs_compact']:.2f}× | "
                f"{row['ratio_vs_pretty']:.2f}× | {row['bytes_per_node']:.2f} |"
            )
        lines.append("")
        if t["scan_benchmark"]:
            sb = t["scan_benchmark"]
            lines.append(f"**Scan microbenchmark (`{sb['document']}`, {sb['total_nodes']:,} nodes, {sb['note']}):**")
            lines.append("")
            lines.append("| Scan | Bytes | Median ms | Nodes/s | MiB/s |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for sc in sb["scans"]:
                lines.append(
                    f"| `{sc['name']}` | {sc['bytes']:,} | {sc['median_ms']:.2f} | {sc['nodes_per_s']:,} | {sc['mib_per_s']:.1f} |"
                )
            lines.append("")
    return "\n".join(lines)


def _git_head() -> str:
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def _cpu_brand() -> str:
    if sys.platform == "darwin":
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return platform.processor() or "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--faber", default=str(REPO_ROOT / "target" / "debug" / "faber-full"))
    ap.add_argument("--profiles", default="m8,m12,m36,m80")
    ap.add_argument("--package", action="append", default=[], help="Real package directory to study (relative or abs)")
    ap.add_argument("--bench-profile", default="m12", help="Which profile runs the scan microbenchmark (largest doc)")
    ap.add_argument("--bench-repeats", type=int, default=5)
    ap.add_argument("--json-out", type=pathlib.Path)
    ap.add_argument("--markdown-out", type=pathlib.Path)
    args = ap.parse_args(argv)

    profiles = scale._parse_profiles(args.profiles)
    # Enforce #350 safety invariant: reduced carriage only (never full on m36/m80).
    scale.validate_profile_modes(profiles, ["reduced"])
    hir_schema = detect_hir_schema_version()

    report: dict[str, Any] = {
        "study": "bfab-layout-study-h1",
        "git_head": _git_head(),
        "hir_schema": hir_schema,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu": _cpu_brand(),
            "python": platform.python_version(),
        },
        "targets": [],
    }

    for profile in profiles:
        print(f"[STUDY] profile={profile.label} (reduced carriage)...", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"faber-bfab-fix-{profile.label}-") as tmp:
            vendor_home, consumer_dir, _fstats = scale.build_diamond_fixture(pathlib.Path(tmp), profile)
            if args.bench_profile in scale.NAMED_PROFILES:
                run_bench = profile == scale.NAMED_PROFILES[args.bench_profile]
            else:
                run_bench = args.bench_profile in ("all", profile.label)
            res = study_target(
                profile.label,
                args.faber,
                vendor_home,
                consumer_dir,
                hir_schema=hir_schema,
                run_scan_bench=run_bench,
                bench_repeats=args.bench_repeats,
            )
            report["targets"].append(res)
            s = res["summary"]
            print(
                f"  done in {res['elapsed_s']:.2f}s: docs={s['document_count']} nodes={s['total_nodes']:,} "
                f"pretty={_fmt_mib(s['pretty_payload_bytes'])} compact={_fmt_mib(s['compact_payload_bytes'])}",
                flush=True,
            )

    for pkg_spec in args.package:
        pkg_path = pathlib.Path(pkg_spec)
        if not pkg_path.is_absolute():
            pkg_path = (REPO_ROOT / pkg_path).resolve()
        label = pkg_path.name
        print(f"[STUDY] package={label} ({pkg_path})...", flush=True)
        res = study_target(
            label,
            args.faber,
            None,
            pkg_path,
            hir_schema=hir_schema,
            run_scan_bench=(args.bench_profile in ("all", label)),
            bench_repeats=args.bench_repeats,
        )
        report["targets"].append(res)
        s = res["summary"]
        print(
            f"  done in {res['elapsed_s']:.2f}s: docs={s['document_count']} nodes={s['total_nodes']:,} "
            f"pretty={_fmt_kib(s['pretty_payload_bytes'])} compact={_fmt_kib(s['compact_payload_bytes'])}",
            flush=True,
        )

    md = render_markdown(report)
    print("\n" + md + "\n", flush=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
