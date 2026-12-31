"""Stdlib-only Faber Channel Wire v1 (FCH1) codec, routing payloads, and transports.

Matches ``crates/faber-channel-wire/src/protocol.rs``,
``crates/faber-channel-wire/src/routing.rs``, and
``docs/design/channel-wire-v1.md``.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from enum import IntEnum
import hashlib
import ipaddress
import os
import re
import socket
import ssl
import struct
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import urlsplit

MAGIC = b"FCH1"
HEADER_LEN = 28
HEADER_STRUCT = struct.Struct("<4sBBBBIIIHH I")  # 28 bytes LE
MAX_PAYLOAD_BYTES = 16 * 1024 * 1024
MAX_ROUTE_BYTES = 4096
MAX_VALUE_DEPTH = 64
DECODER_SHRINK_THRESHOLD = 64 * 1024

FLAG_END_STREAM = 1 << 0
DEFAULT_TTL = 128

MAX_LSA_ENDPOINTS = 16
MAX_ENDPOINT_LEN = 512
ENDPOINT_TRAILER = b"EP\x01"

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WS_MAX_CHUNK_BYTES = 512 * 1024
WS_MAX_CONTROL_BYTES = 125
WS_MAX_MESSAGE_BYTES = MAX_PAYLOAD_BYTES  # 16 MiB cap per frame and reassembled message
WS_OP_CONT = 0x0
WS_OP_TEXT = 0x1
WS_OP_BINARY = 0x2
WS_OP_CLOSE = 0x8
WS_OP_PING = 0x9
WS_OP_PONG = 0xA

_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_I64 = struct.Struct("<q")
_U64 = struct.Struct("<Q")
_F64 = struct.Struct("<d")
_HOST_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_PATH_ALLOWED = set(
    b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~!$&'()*+,;=:@/"
)


class ProtoError(Exception):
    """Raised on malformed FCH1 frames, values, routing payloads, or WS frames."""


class TransportClosedError(OSError):
    """Raised when the underlying stream or WebSocket closes cleanly."""


class FrameKind(IntEnum):
    HELLO = 1
    LSA = 2
    DBD = 3
    OPEN = 4
    SEND = 5
    ITEM = 6
    DONE = 7
    ERROR = 8
    CANCEL = 9
    PING = 10
    PONG = 11
    WINDOW_UPDATE = 12


@dataclass(slots=True)
class RawFrame:
    kind: FrameKind
    flags: int = 0
    ttl: int = 1
    hops: int = 0
    conv_id: int = 0
    seq: int = 0
    deadline_ms: int = 0
    route: str = ""
    payload: bytes = b""

    @classmethod
    def with_value(
        cls,
        kind: FrameKind,
        flags: int,
        ttl: int,
        conv_id: int,
        seq: int,
        route: str,
        value: Any,
        *,
        hops: int = 0,
        deadline_ms: int = 0,
    ) -> "RawFrame":
        return cls(
            kind=kind,
            flags=flags,
            ttl=ttl,
            hops=hops,
            conv_id=conv_id,
            seq=seq,
            deadline_ms=deadline_ms,
            route=route,
            payload=encode_value_vec(value),
        )

    def decode_payload(self) -> Any:
        return decode_value(self.payload)


@dataclass(slots=True, eq=True)
class LsaData:
    origin: int
    incarnation: int
    seq: int
    neighbors: list[int] = field(default_factory=list)
    routes: list[str] = field(default_factory=list)
    endpoints: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Dynamic Value codec (8 tags: 0=Nil..7=Float)
# ---------------------------------------------------------------------------


def encode_value(val: Any, out: bytearray) -> None:
    """Append canonical binary encoding of ``val`` onto ``out``."""
    if val is None:
        out.append(0)
    elif isinstance(val, bool):
        out.append(1)
        out.append(1 if val else 0)
    elif isinstance(val, int):
        if val < -(1 << 63) or val > (1 << 63) - 1:
            raise ProtoError(f"int out of i64 range: {val}")
        out.append(2)
        out.extend(_I64.pack(val))
    elif isinstance(val, str):
        raw = val.encode("utf-8")
        out.append(3)
        out.extend(_U32.pack(min(len(raw), 0xFFFFFFFF)))
        out.extend(raw)
    elif isinstance(val, (bytes, bytearray, memoryview)):
        raw = bytes(val)
        out.append(4)
        out.extend(_U32.pack(min(len(raw), 0xFFFFFFFF)))
        out.extend(raw)
    elif isinstance(val, (list, tuple)):
        out.append(5)
        out.extend(_U32.pack(min(len(val), 0xFFFFFFFF)))
        for item in val:
            encode_value(item, out)
    elif isinstance(val, Mapping):
        out.append(6)
        out.extend(_U32.pack(min(len(val), 0xFFFFFFFF)))
        for k, v in val.items():
            if not isinstance(k, str):
                raise ProtoError(f"map key must be str, got {type(k).__name__}")
            kb = k.encode("utf-8")
            out.extend(_U32.pack(min(len(kb), 0xFFFFFFFF)))
            out.extend(kb)
            encode_value(v, out)
    elif isinstance(val, float):
        out.append(7)
        out.extend(_F64.pack(val))
    else:
        raise ProtoError(f"unsupported FCH1 value type: {type(val).__name__}")


def encode_value_vec(val: Any) -> bytes:
    """Encode ``val`` into bytes (``None`` encodes as empty bytes ``b''``)."""
    if val is None:
        return b""
    out = bytearray()
    encode_value(val, out)
    return bytes(out)


def _read_bytes(data: bytes | bytearray | memoryview, pos: int, n: int) -> tuple[bytes, int]:
    end = pos + n
    if n < 0 or end > len(data):
        raise ProtoError("truncated value payload in channel frame")
    return bytes(data[pos:end]), end


def _decode_value_at(data: bytes | bytearray | memoryview, pos: int, depth: int) -> tuple[Any, int]:
    if depth > MAX_VALUE_DEPTH:
        raise ProtoError("value nesting depth exceeded limit")
    if pos >= len(data):
        raise ProtoError("truncated value payload in channel frame")
    tag = data[pos]
    pos += 1
    if tag == 0:
        return None, pos
    if tag == 1:
        raw, pos = _read_bytes(data, pos, 1)
        return raw[0] != 0, pos
    if tag == 2:
        raw, pos = _read_bytes(data, pos, 8)
        return _I64.unpack(raw)[0], pos
    if tag == 3:
        raw_len, pos = _read_bytes(data, pos, 4)
        length = _U32.unpack(raw_len)[0]
        raw, pos = _read_bytes(data, pos, length)
        try:
            return raw.decode("utf-8"), pos
        except UnicodeDecodeError as exc:
            raise ProtoError("invalid UTF-8 in channel frame") from exc
    if tag == 4:
        raw_len, pos = _read_bytes(data, pos, 4)
        length = _U32.unpack(raw_len)[0]
        return _read_bytes(data, pos, length)
    if tag == 5:
        raw_cnt, pos = _read_bytes(data, pos, 4)
        count = _U32.unpack(raw_cnt)[0]
        items: list[Any] = []
        for _ in range(count):
            item, pos = _decode_value_at(data, pos, depth + 1)
            items.append(item)
        return items, pos
    if tag == 6:
        raw_cnt, pos = _read_bytes(data, pos, 4)
        count = _U32.unpack(raw_cnt)[0]
        out: dict[str, Any] = {}
        for _ in range(count):
            raw_klen, pos = _read_bytes(data, pos, 4)
            klen = _U32.unpack(raw_klen)[0]
            kraw, pos = _read_bytes(data, pos, klen)
            try:
                key = kraw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ProtoError("invalid UTF-8 in channel frame") from exc
            val, pos = _decode_value_at(data, pos, depth + 1)
            out[key] = val
        return out, pos
    if tag == 7:
        raw, pos = _read_bytes(data, pos, 8)
        return _F64.unpack(raw)[0], pos
    raise ProtoError(f"invalid value tag in channel frame: {tag}")


def decode_value(data: bytes | bytearray | memoryview) -> Any:
    """Decode a complete binary ``Value`` payload (empty bytes -> ``None``)."""
    if not data:
        return None
    val, pos = _decode_value_at(data, 0, 0)
    if pos != len(data):
        raise ProtoError("trailing bytes in channel value payload")
    return val


def encode_window_update(credit_bytes: int) -> bytes:
    if not (0 <= credit_bytes <= 0xFFFFFFFF):
        raise ProtoError(f"window update out of u32 range: {credit_bytes}")
    return _U32.pack(credit_bytes)


def decode_window_update(data: bytes | bytearray | memoryview) -> Optional[int]:
    if len(data) != 4:
        return None
    return _U32.unpack(data)[0]


# ---------------------------------------------------------------------------
# Frame encoding & incremental stream decoder
# ---------------------------------------------------------------------------


def encode_raw_frame(frame: RawFrame) -> bytes:
    """Encode ``frame`` with the canonical 28-byte little-endian FCH1 header."""
    kind = FrameKind(frame.kind)
    route_bytes = frame.route.encode("utf-8")
    if len(route_bytes) > MAX_ROUTE_BYTES:
        raise ProtoError(f"channel route exceeds limit: {len(route_bytes)}")
    if len(frame.payload) > MAX_PAYLOAD_BYTES:
        raise ProtoError(f"channel payload exceeds limit: {len(frame.payload)}")
    header = HEADER_STRUCT.pack(
        MAGIC,
        int(kind),
        frame.flags & 0xFF,
        frame.ttl & 0xFF,
        frame.hops & 0xFF,
        frame.conv_id & 0xFFFFFFFF,
        frame.seq & 0xFFFFFFFF,
        frame.deadline_ms & 0xFFFFFFFF,
        len(route_bytes),
        0,  # reserved must be 0
        len(frame.payload),
    )
    return header + route_bytes + frame.payload


class FrameDecoder:
    """Incremental FCH1 stream decoder with automatic idle buffer shrinking."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._head = 0

    def pending_bytes(self) -> bytes:
        return bytes(self._buf[self._head :])

    def push(self, data: bytes | bytearray | memoryview) -> None:
        if self._head > 0 and self._head == len(self._buf):
            self._buf.clear()
            self._head = 0
        self._buf.extend(data)

    def next_frame(self) -> Optional[RawFrame]:
        avail_len = len(self._buf) - self._head
        if avail_len < HEADER_LEN:
            return None
        start = self._head
        (
            magic,
            kind_byte,
            flags,
            ttl,
            hops,
            conv_id,
            seq,
            deadline_ms,
            route_len,
            _reserved,
            payload_len,
        ) = HEADER_STRUCT.unpack_from(self._buf, start)
        if magic != MAGIC:
            raise ProtoError(f"bad channel frame magic: {magic!r}")
        try:
            kind = FrameKind(kind_byte)
        except ValueError as exc:
            raise ProtoError(f"invalid channel frame kind: {kind_byte}") from exc
        if route_len > MAX_ROUTE_BYTES:
            raise ProtoError(f"channel route exceeds limit: {route_len}")
        if payload_len > MAX_PAYLOAD_BYTES:
            raise ProtoError(f"channel payload exceeds limit: {payload_len}")
        route_end = HEADER_LEN + route_len
        total = route_end + payload_len
        if avail_len < total:
            return None
        route_raw = bytes(self._buf[start + HEADER_LEN : start + route_end])
        try:
            route = route_raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtoError("invalid UTF-8 in channel frame") from exc
        payload = bytes(self._buf[start + route_end : start + total])
        self._head += total
        if self._head == len(self._buf):
            if len(self._buf) > DECODER_SHRINK_THRESHOLD:
                self._buf = bytearray()
            else:
                self._buf.clear()
            self._head = 0
        elif self._head >= DECODER_SHRINK_THRESHOLD:
            del self._buf[: self._head]
            self._head = 0
        return RawFrame(
            kind=kind,
            flags=flags,
            ttl=ttl,
            hops=hops,
            conv_id=conv_id,
            seq=seq,
            deadline_ms=deadline_ms,
            route=route,
            payload=payload,
        )


# ---------------------------------------------------------------------------
# Compact routing payloads (LSA, DBD, endpoint validation, FNV-1a)
# ---------------------------------------------------------------------------


def fnv1a_64(text: str) -> int:
    h = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _valid_path(path: str) -> bool:
    i = 0
    raw = path.encode("ascii", errors="strict")
    while i < len(raw):
        b = raw[i]
        if b == ord("%"):
            if i + 2 >= len(raw):
                return False
            try:
                decoded = int(raw[i + 1 : i + 3].decode("ascii"), 16)
            except ValueError:
                return False
            if not (0x21 <= decoded <= 0x7E) or decoded == ord("\\"):
                return False
            i += 3
        elif b in _PATH_ALLOWED:
            i += 1
        else:
            return False
    return True


def _valid_host(host: str) -> bool:
    if not host or len(host) > 253:
        return False
    try:
        ip = ipaddress.IPv4Address(host)
        return not ip.is_unspecified
    except ValueError:
        pass
    if all(ch.isdigit() or ch == "." for ch in host):
        return False
    return all(_HOST_LABEL_RE.match(label) is not None for label in host.split("."))


def valid_mesh_endpoint(endpoint: str) -> bool:
    """Validate a dialable mesh endpoint matching ``routing::valid_mesh_endpoint``."""
    if len(endpoint) > MAX_ENDPOINT_LEN:
        return False
    if any(not (0x21 <= ord(ch) <= 0x7E) or ch == "\\" for ch in endpoint):
        return False
    if any(ch in endpoint for ch in ("?", "#", "@")):
        return False
    if "://" not in endpoint:
        return False
    scheme, rest = endpoint.split("://", 1)
    ws = scheme in ("ws", "wss")
    if not ws and scheme not in ("tcp", "tls"):
        return False
    if "/" in rest:
        authority, path = rest.split("/", 1)
        if not ws or not _valid_path(path):
            return False
    else:
        authority = rest
    if authority.startswith("["):
        if "]:" not in authority:
            return False
        host, port_str = authority[1:].split("]:", 1)
        try:
            ip = ipaddress.IPv6Address(host)
        except ValueError:
            return False
        mapped = ip.ipv4_mapped
        if ip.is_unspecified or (mapped is not None and mapped.is_unspecified):
            return False
    else:
        if ":" not in authority:
            return False
        host, port_str = authority.rsplit(":", 1)
        if not _valid_host(host):
            return False
    if not host or not port_str or not port_str.isascii() or not port_str.isdigit():
        return False
    port = int(port_str)
    return 1 <= port <= 65535


def encode_lsa(
    origin: int,
    incarnation: int,
    seq: int,
    neighbors: Sequence[int],
    routes: Sequence[str],
) -> bytes:
    nbrs = list(neighbors)[:0xFFFF]
    rts = list(routes)[:0xFFFF]
    out = bytearray()
    out.extend(_U16.pack(origin & 0xFFFF))
    out.extend(_U64.pack(incarnation & 0xFFFFFFFFFFFFFFFF))
    out.extend(_U64.pack(seq & 0xFFFFFFFFFFFFFFFF))
    out.extend(_U16.pack(len(nbrs)))
    for nbr in nbrs:
        out.extend(_U16.pack(nbr & 0xFFFF))
    out.extend(_U16.pack(len(rts)))
    for route in rts:
        rb = route.encode("utf-8")[:0xFFFF]
        out.extend(_U16.pack(len(rb)))
        out.extend(rb)
    return bytes(out)


def encode_lsa_with_endpoints(
    origin: int,
    incarnation: int,
    seq: int,
    neighbors: Sequence[int],
    routes: Sequence[str],
    endpoints: Sequence[str],
) -> Optional[bytes]:
    if len(endpoints) > MAX_LSA_ENDPOINTS or not all(
        valid_mesh_endpoint(ep) for ep in endpoints
    ):
        return None
    out = bytearray(encode_lsa(origin, incarnation, seq, neighbors, routes))
    if endpoints:
        out.extend(ENDPOINT_TRAILER)
        out.append(len(endpoints))
        for ep in endpoints:
            eb = ep.encode("utf-8")
            out.extend(_U16.pack(len(eb)))
            out.extend(eb)
    return bytes(out)


def decode_lsa(data: bytes | bytearray | memoryview) -> Optional[LsaData]:
    n = len(data)
    pos = 0
    if pos + 20 > n:
        return None
    origin = _U16.unpack_from(data, pos)[0]
    pos += 2
    incarnation = _U64.unpack_from(data, pos)[0]
    pos += 8
    seq = _U64.unpack_from(data, pos)[0]
    pos += 8
    nbr_count = _U16.unpack_from(data, pos)[0]
    pos += 2
    if pos + nbr_count * 2 + 2 > n:
        return None
    neighbors = [_U16.unpack_from(data, pos + i * 2)[0] for i in range(nbr_count)]
    pos += nbr_count * 2
    route_count = _U16.unpack_from(data, pos)[0]
    pos += 2
    routes: list[str] = []
    for _ in range(route_count):
        if pos + 2 > n:
            return None
        rlen = _U16.unpack_from(data, pos)[0]
        pos += 2
        if pos + rlen > n:
            return None
        try:
            routes.append(bytes(data[pos : pos + rlen]).decode("utf-8"))
        except UnicodeDecodeError:
            return None
        pos += rlen
    endpoints: list[str] = []
    if pos != n:
        if pos + len(ENDPOINT_TRAILER) + 1 > n:
            return None
        if bytes(data[pos : pos + len(ENDPOINT_TRAILER)]) != ENDPOINT_TRAILER:
            return None
        pos += len(ENDPOINT_TRAILER)
        count = data[pos]
        pos += 1
        if count == 0 or count > MAX_LSA_ENDPOINTS:
            return None
        for _ in range(count):
            if pos + 2 > n:
                return None
            elen = _U16.unpack_from(data, pos)[0]
            pos += 2
            if elen > MAX_ENDPOINT_LEN or pos + elen > n:
                return None
            try:
                ep = bytes(data[pos : pos + elen]).decode("utf-8")
            except UnicodeDecodeError:
                return None
            pos += elen
            if not valid_mesh_endpoint(ep):
                return None
            endpoints.append(ep)
    if pos != n:
        return None
    return LsaData(
        origin=origin,
        incarnation=incarnation,
        seq=seq,
        neighbors=neighbors,
        routes=routes,
        endpoints=endpoints,
    )


def encode_dbd_summary(entries: Sequence[tuple[int, int, int]]) -> bytes:
    capped = list(entries)[:0xFFFF]
    out = bytearray(_U16.pack(len(capped)))
    for origin, incarnation, seq in capped:
        out.extend(_U16.pack(origin & 0xFFFF))
        out.extend(_U64.pack(incarnation & 0xFFFFFFFFFFFFFFFF))
        out.extend(_U64.pack(seq & 0xFFFFFFFFFFFFFFFF))
    return bytes(out)


def decode_dbd_summary(data: bytes | bytearray | memoryview) -> Optional[list[tuple[int, int, int]]]:
    if len(data) < 2:
        return None
    count = _U16.unpack_from(data, 0)[0]
    if len(data) != 2 + count * 18:
        return None
    pos = 2
    out: list[tuple[int, int, int]] = []
    for _ in range(count):
        origin = _U16.unpack_from(data, pos)[0]
        incarnation = _U64.unpack_from(data, pos + 2)[0]
        seq = _U64.unpack_from(data, pos + 10)[0]
        pos += 18
        out.append((origin, incarnation, seq))
    return out


def encode_endpoint_dbd(entries: Sequence[tuple[int, int, int, bool]]) -> bytes:
    capped = list(entries)[:0xFFFF]
    out = bytearray(encode_dbd_summary([(o, i, s) for (o, i, s, _) in capped]))
    if any(has_ep for (_, _, _, has_ep) in capped):
        out.extend(ENDPOINT_TRAILER)
        for offset in range(0, len(capped), 8):
            bitmap = 0
            for idx, (_, _, _, has_ep) in enumerate(capped[offset : offset + 8]):
                if has_ep:
                    bitmap |= 1 << idx
            out.append(bitmap)
    return bytes(out)


def decode_endpoint_dbd(
    data: bytes | bytearray | memoryview,
) -> Optional[list[tuple[int, int, int, bool]]]:
    if len(data) < 2:
        return None
    count = _U16.unpack_from(data, 0)[0]
    summary_len = 2 + count * 18
    if len(data) < summary_len:
        return None
    summary = decode_dbd_summary(data[:summary_len])
    if summary is None:
        return None
    trailer = bytes(data[summary_len:])
    bitmap: Optional[bytes] = None
    if trailer:
        if not trailer.startswith(ENDPOINT_TRAILER):
            return None
        bitmap = trailer[len(ENDPOINT_TRAILER) :]
        expected_len = (count + 7) // 8
        if len(bitmap) != expected_len:
            return None
        remainder = count % 8
        if remainder != 0 and (bitmap[-1] >> remainder) != 0:
            return None
    out: list[tuple[int, int, int, bool]] = []
    for idx, (o, i, s) in enumerate(summary):
        known = bitmap is not None and ((bitmap[idx // 8] & (1 << (idx % 8))) != 0)
        out.append((o, i, s, known))
    return out


# ---------------------------------------------------------------------------
# Transports: Unix socket, TCP, TLS 1.3 mTLS, RFC 6455 WebSocket (ws/wss)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TlsConfig:
    ca: Optional[str] = None
    cert: Optional[str] = None
    key: Optional[str] = None
    server_name: Optional[str] = None
    pinned_sha256: list[str] = field(default_factory=list)


def _build_ssl_context(cfg: Optional[TlsConfig], server_hostname: str) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=cfg.ca if cfg and cfg.ca else None)
    if hasattr(ssl, "TLSVersion"):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    if cfg and (cfg.cert or cfg.key):
        if not (cfg.cert and cfg.key):
            raise ProtoError("both --tls-cert and --tls-key are required for mTLS")
        ctx.load_cert_chain(certfile=cfg.cert, keyfile=cfg.key)
    if not server_hostname:
        raise ProtoError("TLS server hostname is empty")
    return ctx


def _verify_pinned_peer(sock: ssl.SSLSocket, pinned: Sequence[str]) -> None:
    if not pinned:
        return
    der = sock.getpeercert(binary_form=True)
    if not der:
        raise ProtoError("TLS peer presented no certificate for pin verification")
    digest = hashlib.sha256(der).hexdigest().lower()
    allowed = {p.replace(":", "").strip().lower() for p in pinned if p.strip()}
    if digest not in allowed:
        raise ProtoError(f"TLS peer certificate SHA-256 pin mismatch: {digest}")


class SocketTransport:
    """FCH1 transport over Unix domain socket, TCP, or TLS 1.3 / mTLS."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._decoder = FrameDecoder()

    def settimeout(self, timeout: Optional[float]) -> None:
        self._sock.settimeout(timeout)

    def send_frame(self, frame: RawFrame) -> None:
        self._sock.sendall(encode_raw_frame(frame))

    def recv_frame(self) -> RawFrame:
        while True:
            frame = self._decoder.next_frame()
            if frame is not None:
                return frame
            chunk = self._sock.recv(65536)
            if not chunk:
                raise TransportClosedError("stream closed")
            self._decoder.push(chunk)

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


def _ws_mask(data: bytes, mask_key: bytes) -> bytes:
    if not data:
        return b""
    m = (mask_key * ((len(data) + 3) // 4))[: len(data)]
    return (int.from_bytes(data, "big") ^ int.from_bytes(m, "big")).to_bytes(
        len(data), "big"
    )


def _ws_encode_client_frame(opcode: int, payload: bytes, *, fin: bool = True) -> bytes:
    first = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    mask_key = os.urandom(4)
    header = bytearray([first])
    if length < 126:
        header.append(0x80 | length)
    elif length <= 0xFFFF:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    header.extend(mask_key)
    return bytes(header) + _ws_mask(payload, mask_key)


class WebSocketTransport:
    """Minimal RFC 6455 binary-only WebSocket transport carrying FCH1 bytes.

    Outbound writes are chunked at 512 KiB per binary WS frame, matching
    ``docs/design/channel-wire-v1.md``.
    """

    def __init__(self, sock: socket.socket, initial_bytes: bytes = b"") -> None:
        self._sock = sock
        self._raw_buf = bytearray(initial_bytes)
        self._decoder = FrameDecoder()
        self._frag_buf: Optional[bytearray] = None

    def settimeout(self, timeout: Optional[float]) -> None:
        self._sock.settimeout(timeout)

    def _read_more(self, needed: int) -> None:
        while len(self._raw_buf) < needed:
            chunk = self._sock.recv(65536)
            if not chunk:
                raise TransportClosedError("websocket closed")
            self._raw_buf.extend(chunk)

    def _consume(self, n: int) -> bytes:
        self._read_more(n)
        out = bytes(self._raw_buf[:n])
        del self._raw_buf[:n]
        return out

    def _send_ws_frame(self, opcode: int, payload: bytes) -> None:
        self._sock.sendall(_ws_encode_client_frame(opcode, payload, fin=True))

    def send_frame(self, frame: RawFrame) -> None:
        wire = encode_raw_frame(frame)
        if not wire:
            return
        for offset in range(0, len(wire), WS_MAX_CHUNK_BYTES):
            self._send_ws_frame(WS_OP_BINARY, wire[offset : offset + WS_MAX_CHUNK_BYTES])

    def _recv_ws_message(self) -> bytes:
        while True:
            b0, b1 = self._consume(2)
            fin = (b0 & 0x80) != 0
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            if masked:
                raise ProtoError("server sent masked WebSocket frame")
            raw_len = b1 & 0x7F
            if raw_len == 126:
                length = struct.unpack("!H", self._consume(2))[0]
                if length < 126:
                    raise ProtoError(f"non-minimal 16-bit WebSocket length: {length}")
            elif raw_len == 127:
                length = struct.unpack("!Q", self._consume(8))[0]
                if length & (1 << 63):
                    raise ProtoError("WebSocket 64-bit length has MSB set")
                if length <= 0xFFFF:
                    raise ProtoError(f"non-minimal 64-bit WebSocket length: {length}")
            else:
                length = raw_len

            if opcode >= 0x8:
                if not fin:
                    raise ProtoError("fragmented WebSocket control frame rejected")
                if length > WS_MAX_CONTROL_BYTES:
                    raise ProtoError(
                        f"oversized WebSocket control frame payload: {length}"
                    )
                if opcode not in (WS_OP_CLOSE, WS_OP_PING, WS_OP_PONG):
                    raise ProtoError(f"unsupported WebSocket control opcode: {opcode}")
                payload = self._consume(length) if length else b""
                if opcode == WS_OP_CLOSE:
                    raise TransportClosedError("websocket close frame received")
                if opcode == WS_OP_PING:
                    self._send_ws_frame(WS_OP_PONG, payload)
                continue

            if opcode == WS_OP_TEXT:
                raise ProtoError("text WebSocket frames are rejected on FCH1 links")
            if opcode == WS_OP_BINARY:
                if self._frag_buf is not None:
                    raise ProtoError("interleaved binary WebSocket frame")
                if length > WS_MAX_MESSAGE_BYTES:
                    raise ProtoError(f"WebSocket data frame exceeds 16 MiB cap: {length}")
                payload = self._consume(length) if length else b""
                if fin:
                    return payload
                self._frag_buf = bytearray(payload)
                continue
            if opcode == WS_OP_CONT:
                if self._frag_buf is None:
                    raise ProtoError("unexpected WebSocket continuation frame")
                if length > WS_MAX_MESSAGE_BYTES or (
                    len(self._frag_buf) + length > WS_MAX_MESSAGE_BYTES
                ):
                    raise ProtoError(
                        f"reassembled WebSocket message exceeds 16 MiB cap: "
                        f"{len(self._frag_buf) + length}"
                    )
                payload = self._consume(length) if length else b""
                self._frag_buf.extend(payload)
                if fin:
                    msg = bytes(self._frag_buf)
                    self._frag_buf = None
                    return msg
                continue
            raise ProtoError(f"unsupported WebSocket opcode: {opcode}")

    def recv_frame(self) -> RawFrame:
        while True:
            frame = self._decoder.next_frame()
            if frame is not None:
                return frame
            self._decoder.push(self._recv_ws_message())

    def close(self) -> None:
        try:
            self._send_ws_frame(WS_OP_CLOSE, struct.pack("!H", 1000))
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass


def _ws_handshake(
    sock: socket.socket,
    host_header: str,
    target: str,
    headers: Optional[Mapping[str, str]] = None,
) -> bytes:
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    expected_accept = base64.b64encode(
        hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
    ).decode("ascii")
    lines = [
        f"GET {target} HTTP/1.1",
        f"Host: {host_header}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {key}",
        "Sec-WebSocket-Version: 13",
    ]
    if headers:
        for k, v in headers.items():
            if "\r" in k or "\n" in k or "\r" in v or "\n" in v:
                raise ProtoError("invalid CR/LF in WebSocket header")
            lines.append(f"{k}: {v}")
    req = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
    sock.sendall(req)

    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            raise TransportClosedError("EOF during WebSocket handshake")
        buf.extend(chunk)
        if len(buf) > 65536:
            raise ProtoError("WebSocket handshake response too large")
    head, tail = bytes(buf).split(b"\r\n\r\n", 1)
    head_lines = head.decode("latin-1").split("\r\n")
    if not head_lines or " 101 " not in head_lines[0]:
        status = head_lines[0] if head_lines else "<empty>"
        raise ProtoError(f"WebSocket upgrade rejected: {status}")
    resp_headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    if resp_headers.get("upgrade", "").lower() != "websocket":
        raise ProtoError("missing Upgrade: websocket in handshake response")
    if resp_headers.get("sec-websocket-accept") != expected_accept:
        raise ProtoError("invalid Sec-WebSocket-Accept in handshake response")
    return tail


def _parse_unix_path(uri: str) -> str:
    if uri.startswith("unix://"):
        path = uri[len("unix://") :]
    elif uri.startswith("unix:"):
        path = uri[len("unix:") :]
    else:
        path = uri
    if not path:
        raise ProtoError(f"empty unix socket path in {uri!r}")
    return path


def connect_endpoint(
    uri: str,
    *,
    tls: Optional[TlsConfig] = None,
    ws_headers: Optional[Mapping[str, str]] = None,
    timeout: Optional[float] = 10.0,
    sock_factory: Optional[Callable[..., socket.socket]] = None,
) -> SocketTransport | WebSocketTransport:
    """Connect to a ``unix://``, ``tcp://``, ``tls://``, ``ws://``, or ``wss://`` endpoint."""
    if uri.startswith("unix:") or uri.startswith("/"):
        path = _parse_unix_path(uri)
        if not hasattr(socket, "AF_UNIX"):
            raise ProtoError("Unix domain sockets are unsupported on this platform")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(path)
        return SocketTransport(sock)

    parsed = urlsplit(uri)
    scheme = parsed.scheme.lower()
    if scheme not in ("tcp", "tls", "ws", "wss"):
        raise ProtoError(f"unsupported endpoint scheme in {uri!r}")
    host = parsed.hostname
    if not host:
        raise ProtoError(f"missing host in {uri!r}")
    port = parsed.port
    if port is None:
        if scheme == "ws":
            port = 80
        elif scheme == "wss":
            port = 443
        else:
            raise ProtoError(f"missing port in {uri!r}")

    if sock_factory is not None:
        raw_sock = sock_factory((host, port), timeout=timeout)
    else:
        raw_sock = socket.create_connection((host, port), timeout=timeout)
    raw_sock.settimeout(timeout)
    if scheme == "tcp":
        return SocketTransport(raw_sock)

    if scheme in ("tls", "wss"):
        server_name = (tls.server_name if tls and tls.server_name else None) or host
        ctx = _build_ssl_context(tls, server_name)
        wrapped = ctx.wrap_socket(raw_sock, server_hostname=server_name)
        if tls and tls.pinned_sha256:
            _verify_pinned_peer(wrapped, tls.pinned_sha256)
        raw_sock = wrapped

    if scheme == "tls":
        return SocketTransport(raw_sock)

    default_port = 443 if scheme == "wss" else 80
    host_display = f"[{host}]" if ":" in host else host
    host_header = host_display if port == default_port else f"{host_display}:{port}"
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    tail = _ws_handshake(raw_sock, host_header, target, headers=ws_headers)
    return WebSocketTransport(raw_sock, initial_bytes=tail)
