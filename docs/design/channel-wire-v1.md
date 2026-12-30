# Faber Channel Wire v1 (`FCH1`) Specification

Status: Canonical wire framing for `faber:channel`, `faber:mesh`, and external
peers interoperating with Faber over Unix domain sockets, TCP, TLS 1.3 / mTLS,
or RFC 6455 WebSockets (`ws://` and `wss://`).

Implementation authority: `crates/faber-channel-wire`.

---

## Design Goals

1. **Single framing across 1-hop peers and multi-hop meshes.** A point-to-point
   client/server peer and a multi-hop mesh router speak the exact same 28-byte
   header (`ttl = 1` for single-hop peers).
2. **Zero-copy multi-hop splicing.** Routing metadata (`kind`, `flags`, `ttl`,
   `hops`, `conv_id`, `seq`, `deadline_ms`, `route_len`, `payload_len`) lives in
   the fixed header while `payload` stays opaque bytes on transit hops, letting
   intermediate routers forward frames without decoding values or waking
   application threads.
3. **Explicit flow control and bounded memory.** Control frames bypass bulk
   stream shedding, `WindowUpdate` carries per-stream byte credits, and idle
   decoders shrink buffers back to `64 KiB`.
4. **External interoperability.** Any process in any language can sit on either
   end of a `.sock` or stream connection by implementing this 28-byte framing
   and the 8-tag value codec below; no Faber-specific broker daemon is required.

---

## Frame Layout (28-Byte Little-Endian Header)

Every frame is a contiguous sequence of `28 + route_len + payload_len` bytes:

| Offset | Size | Type | Field | Description |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | `[u8; 4]` | `magic` | ASCII `FCH1` (`0x46 0x43 0x48 0x31`) |
| 4 | 1 | `u8` | `kind` | `FrameKind` discriminator (1..=12) |
| 5 | 1 | `u8` | `flags` | Bit 0 (`0x01`): `FLAG_END_STREAM` |
| 6 | 1 | `u8` | `ttl` | Remaining hop budget (default `128`; `1` for direct peers) |
| 7 | 1 | `u8` | `hops` | Hops traversed so far (incremented on each relay hop) |
| 8 | 4 | `u32 LE` | `conv_id` | Link-local conversation identifier |
| 12 | 4 | `u32 LE` | `seq` | Per-conversation sequence counter |
| 16 | 4 | `u32 LE` | `deadline_ms` | Optional call deadline hint in milliseconds (`0` = none) |
| 20 | 2 | `u16 LE` | `route_len` | UTF-8 route byte length (max `4096`) |
| 22 | 2 | `u16 LE` | `reserved` | Must be `0` |
| 24 | 4 | `u32 LE` | `payload_len` | Opaque payload byte length (max `16,777,216`) |
| 28 | `route_len` | UTF-8 | `route` | Route string (present on `Open`, empty otherwise) |
| `28 + route_len` | `payload_len` | bytes | `payload` | Kind-specific payload |

### Frame Kinds

| Value | Name | Payload Format | Meaning |
| ---: | --- | --- | --- |
| 1 | `Hello` | Binary `Value` map | Mesh peer identity handshake (`kind`: `"mesh"`, `node_id`) |
| 2 | `Lsa` | Compact binary LSA | Link-State Advertisement (`origin`, `incarnation`, `seq`, neighbor list, local routes) |
| 3 | `Dbd` | Compact binary DBD | Link-State Database Description summary exchanged on link-up |
| 4 | `Open` | Binary `Value` | Opens a conversation on `route`; `FLAG_END_STREAM` marks a single-turn RPC |
| 5 | `Send` | Binary `Value` | Client-to-server payload on an open conversation |
| 6 | `Item` | Binary `Value` | Server-to-client payload; `FLAG_END_STREAM` piggybacks `Done` |
| 7 | `Done` | Empty / `Value::Nil` | Normal terminal completion |
| 8 | `Error` | Binary `Value` | Fault terminal (`Value::Str` or map carrying error facts) |
| 9 | `Cancel` | Empty / `Value::Nil` | Explicit cancellation of an open conversation |
| 10 | `Ping` | Optional bytes | Transport keepalive probe |
| 11 | `Pong` | Optional bytes | Transport keepalive reply |
| 12 | `WindowUpdate` | `u32 LE` (4 bytes) | Per-stream credit grant in bytes for receiver-paced flow control |

### Link-Local Conversation IDs

- On asymmetric client/server connections, the client allocates monotonically
  increasing non-zero `conv_id`s (`1, 2, 3, ...`).
- On symmetric peer-to-peer mesh links `(u, v)`, the lower-ID peer (`u < v`)
  allocates odd `conv_id`s (`1, 3, 5, ...`) and the higher-ID peer (`v > u`)
  allocates even `conv_id`s (`2, 4, 6, ...`), avoiding collisions with zero
  coordination round-trips.

---

## Dynamic `Value` Codec

An empty payload (`payload_len == 0`) decodes as `Value::Nil`. Non-empty value
payloads begin with a 1-byte tag (maximum nesting depth `64`):

| Tag | Variant | Wire Encoding |
| ---: | --- | --- |
| `0` | `Nil` | *(no payload)* |
| `1` | `Bool` | `u8` (`0` = false, non-zero = true) |
| `2` | `Int` | `i64 LE` |
| `3` | `Str` | `u32 LE` byte length + UTF-8 bytes |
| `4` | `Bytes` | `u32 LE` byte length + raw bytes |
| `5` | `List` | `u32 LE` item count + `count` encoded `Value`s |
| `6` | `Map` | `u32 LE` entry count + `count` pairs of (`u32 LE` key len + UTF-8 key + encoded `Value`) |
| `7` | `Float` | `u64 LE` IEEE 754 `f64` bit pattern |

---

## Compact Mesh Routing Payloads

### Endpoint advertisement

Endpoint advertisement is opt-in. A node replaces its advertised URI list with
`set_endpoints`; an empty list withdraws it. The returned boolean indicates
whether the list changed. Advertisements are visible mesh-wide, and discovery
returns endpoints for reachable remote origins with their node ID, hop count,
and next hop. Advertising an endpoint neither grants authorization nor causes
an automatic dial.

An advertisement contains at most 16 ASCII URIs, each at most 512 bytes. URIs
use `tcp`, `tls`, `ws`, or `wss`, with an explicit host and port; WebSocket URIs
may include a path. Query strings, userinfo, fragments, Unix endpoints, and
wildcard hosts are not allowed.

Mesh `Hello` value maps may include the optional integer `lsa_endpoints: 1`
to signal support for the endpoint extension. An LSA carries the extension only
on capable links and only when its advertisement is nonempty. Legacy LSA
encoding and DBD summaries remain unchanged. For capable links, a DBD may
indicate which ordered entries have nonempty endpoints; an equal-version LSA
is resent only to fill in endpoints missing at the peer.

### Link-State Advertisement (`FrameKind::Lsa`)

```text
[origin: u16 LE]
[incarnation: u64 LE]
[seq: u64 LE]
[nbr_count: u16 LE] [neighbor_id: u16 LE] * nbr_count
[route_count: u16 LE] ([route_len: u16 LE] [utf8_route]) * route_count
[optional: 0x45 0x50] [version: u8 = 1] [endpoint_count: u8]
    ([endpoint_len: u16 LE] [utf8_endpoint]) * endpoint_count
```

### Database Description Summary (`FrameKind::Dbd`)

```text
[entry_count: u16 LE]
([origin: u16 LE] [incarnation: u64 LE] [seq: u64 LE]) * entry_count
[optional: 0x45 0x50] [version: u8 = 1] [endpoint_bitmap: ceil(entry_count / 8) bytes]
```

The bitmap is least-significant-bit first and marks entries known to have
nonempty endpoint advertisements. Omit the trailer when none are marked.

---

## WebSocket Transport Binding (`ws://` and `wss://`)

When carried over RFC 6455 WebSockets (`ws://host[:port]/path` or `wss://host[:port]/path`):

- `FCH1` wire bytes travel exclusively inside **binary** WebSocket frames (`opcode = 2`); text frames are rejected as protocol errors.
- Outbound writes are chunked at **512 KiB** per WebSocket binary frame so `FCH1` payloads up to `16 MiB` never exceed 1 MiB edge-proxy WebSocket message limits while normal messages stay single-frame.
- Custom HTTP/1.1 Upgrade headers (such as `Authorization: Bearer ...`) authenticate clients during the `101 Switching Protocols` handshake before any `FCH1` frame is exchanged.
- On `faber:mesh`, `ws://`/`wss://` peer links always dial outbound regardless of `my_id < peer_id` (enabling NAT'd nodes to connect to a lower-ID relay such as Node 0), while `my_id < peer_id` continues to govern link-local `conv_id` odd/even parity and simultaneous-dial collision tie-breaking.
- Transit splices preserve half-closed bidirectional streams: `Done` from the initiator forwards without tearing down the splice, while terminal `Done`, `Item(FLAG_END_STREAM)`, `Error`, or `Cancel` from the responder (or `Error`/`Cancel` from the initiator) releases both halves. `WindowUpdate` frames splice zero-copy end-to-end.
