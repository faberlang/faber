/**
 * Canonical FCH1 binary wire framing, 8-tag Value codec, compact LSA/DBD
 * routing codecs, and Unix / TCP / TLS 1.3 mTLS / RFC 6455 WebSocket transports.
 *
 * Parity authority: `crates/faber-channel-wire/src/{protocol,routing}.rs` and
 * `crates/faber/src/commands/corpus/mesh/protocol.rs`.
 */

import crypto from "node:crypto";
import net from "node:net";
import tls from "node:tls";

export const MAGIC = Buffer.from("FCH1", "ascii");
export const HEADER_LEN = 28;
export const MAX_PAYLOAD_BYTES = 16 * 1024 * 1024;
export const MAX_ROUTE_BYTES = 4096;
export const MAX_VALUE_DEPTH = 64;
export const DECODER_SHRINK_THRESHOLD = 64 * 1024;
export const WS_CHUNK_BYTES = 512 * 1024;

export const FLAG_END_STREAM = 1 << 0;
export const DEFAULT_TTL = 128;

export const PROTOCOL_VERSION = 1;
export const COORD_REGISTER_ROUTE = "corpus:coord/register";
export const COORD_DRAIN_ROUTE = "corpus:coord/drain";

export const MAX_LSA_ENDPOINTS = 16;
const MAX_ENDPOINT_LEN = 512;
const ENDPOINT_TRAILER = Buffer.from([0x45, 0x50, 0x01]);
const WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

const utf8Decoder = new TextDecoder("utf-8", { fatal: true });
const FCH_TAG = Symbol("fch1.value");
const I64_MIN = -(1n << 63n);
const I64_MAX = (1n << 63n) - 1n;
const U64_MAX = (1n << 64n) - 1n;

export const FrameKind = Object.freeze({
  Hello: 1,
  Lsa: 2,
  Dbd: 3,
  Open: 4,
  Send: 5,
  Item: 6,
  Done: 7,
  Error: 8,
  Cancel: 9,
  Ping: 10,
  Pong: 11,
  WindowUpdate: 12,
});

export function isValidFrameKind(byte) {
  return Number.isInteger(byte) && byte >= 1 && byte <= 12;
}

export function workerRoute(id) {
  return `corpus:w/${id}`;
}

export function compileWorkerRoute(id) {
  return `corpus:compile/${id}`;
}

export function validateWorkerId(id) {
  if (typeof id !== "string" || id.length === 0) {
    throw new Error("invalid worker_id: must not be empty");
  }
  if (id.length > 128) {
    throw new Error(`invalid worker_id \`${id}\`: exceeds 128 bytes`);
  }
  if (!/^[A-Za-z0-9._-]+$/.test(id)) {
    throw new Error(`invalid worker_id \`${id}\`: contains disallowed characters`);
  }
}

export function fchInt(value) {
  const n = typeof value === "bigint" ? value : BigInt(value);
  if (n < I64_MIN || n > I64_MAX) {
    throw new RangeError(`i64 out of range: ${n}`);
  }
  return { [FCH_TAG]: 2, value: n };
}

export function fchFloat(value) {
  return { [FCH_TAG]: 7, value: Number(value) };
}

function isTagged(val) {
  return val !== null && typeof val === "object" && FCH_TAG in val;
}

function pushU32(chunks, value) {
  const b = Buffer.allocUnsafe(4);
  b.writeUInt32LE(value >>> 0, 0);
  chunks.push(b);
}

function encodeValueInto(val, chunks) {
  if (isTagged(val)) {
    const tag = val[FCH_TAG];
    if (tag === 2) {
      const b = Buffer.allocUnsafe(9);
      b[0] = 2;
      b.writeBigInt64LE(BigInt(val.value), 1);
      chunks.push(b);
      return;
    }
    if (tag === 7) {
      const b = Buffer.allocUnsafe(9);
      b[0] = 7;
      b.writeDoubleLE(Number(val.value), 1);
      chunks.push(b);
      return;
    }
    throw new Error(`unsupported tagged value: ${tag}`);
  }
  if (val === null || val === undefined) {
    chunks.push(Buffer.from([0]));
    return;
  }
  if (typeof val === "boolean") {
    chunks.push(Buffer.from([1, val ? 1 : 0]));
    return;
  }
  if (typeof val === "bigint") {
    if (val < I64_MIN || val > I64_MAX) {
      throw new RangeError(`i64 out of range: ${val}`);
    }
    const b = Buffer.allocUnsafe(9);
    b[0] = 2;
    b.writeBigInt64LE(val, 1);
    chunks.push(b);
    return;
  }
  if (typeof val === "number") {
    if (Number.isInteger(val) && !Object.is(val, -0) && Number.isSafeInteger(val)) {
      const b = Buffer.allocUnsafe(9);
      b[0] = 2;
      b.writeBigInt64LE(BigInt(val), 1);
      chunks.push(b);
    } else {
      const b = Buffer.allocUnsafe(9);
      b[0] = 7;
      b.writeDoubleLE(val, 1);
      chunks.push(b);
    }
    return;
  }
  if (typeof val === "string") {
    const raw = Buffer.from(val, "utf8");
    const hdr = Buffer.allocUnsafe(5);
    hdr[0] = 3;
    hdr.writeUInt32LE(raw.length, 1);
    chunks.push(hdr, raw);
    return;
  }
  if (Buffer.isBuffer(val) || val instanceof Uint8Array) {
    const raw = Buffer.isBuffer(val) ? val : Buffer.from(val.buffer, val.byteOffset, val.byteLength);
    const hdr = Buffer.allocUnsafe(5);
    hdr[0] = 4;
    hdr.writeUInt32LE(raw.length, 1);
    chunks.push(hdr, raw);
    return;
  }
  if (Array.isArray(val)) {
    const hdr = Buffer.allocUnsafe(5);
    hdr[0] = 5;
    hdr.writeUInt32LE(val.length, 1);
    chunks.push(hdr);
    for (const item of val) {
      encodeValueInto(item, chunks);
    }
    return;
  }
  if (val instanceof Map || typeof val === "object") {
    const entries = val instanceof Map ? Array.from(val.entries()) : Object.entries(val);
    const hdr = Buffer.allocUnsafe(5);
    hdr[0] = 6;
    hdr.writeUInt32LE(entries.length, 1);
    chunks.push(hdr);
    for (const [key, item] of entries) {
      const kb = Buffer.from(String(key), "utf8");
      pushU32(chunks, kb.length);
      chunks.push(kb);
      encodeValueInto(item, chunks);
    }
    return;
  }
  throw new TypeError(`unsupported FCH1 value type: ${typeof val}`);
}

export function encodeValue(val) {
  const chunks = [];
  encodeValueInto(val, chunks);
  return Buffer.concat(chunks);
}

/** Matches `encode_value_vec`: `Nil` encodes as zero bytes. */
export function encodeValueVec(val) {
  if (val === null || val === undefined) {
    return Buffer.alloc(0);
  }
  return encodeValue(val);
}

function readSlice(buf, state, len) {
  if (len < 0 || state.pos + len > buf.length) {
    throw new Error("truncated value payload in channel frame");
  }
  const slice = buf.subarray(state.pos, state.pos + len);
  state.pos += len;
  return slice;
}

function readU32(buf, state) {
  const slice = readSlice(buf, state, 4);
  return slice.readUInt32LE(0);
}

function decodeUtf8(slice) {
  try {
    return utf8Decoder.decode(slice);
  } catch {
    throw new Error("invalid UTF-8 in channel frame");
  }
}

function decodeValueAt(buf, state, depth, typed) {
  if (depth > MAX_VALUE_DEPTH) {
    throw new Error("value nesting depth exceeded limit");
  }
  const tag = readSlice(buf, state, 1)[0];
  switch (tag) {
    case 0:
      return typed ? { tag: 0, value: null } : null;
    case 1: {
      const b = readSlice(buf, state, 1)[0] !== 0;
      return typed ? { tag: 1, value: b } : b;
    }
    case 2: {
      const raw = readSlice(buf, state, 8);
      const bi = raw.readBigInt64LE(0);
      if (typed) {
        return { tag: 2, value: bi };
      }
      return bi >= BigInt(Number.MIN_SAFE_INTEGER) && bi <= BigInt(Number.MAX_SAFE_INTEGER)
        ? Number(bi)
        : bi;
    }
    case 3: {
      const len = readU32(buf, state);
      const s = decodeUtf8(readSlice(buf, state, len));
      return typed ? { tag: 3, value: s } : s;
    }
    case 4: {
      const len = readU32(buf, state);
      const b = Buffer.from(readSlice(buf, state, len));
      return typed ? { tag: 4, value: b } : b;
    }
    case 5: {
      const count = readU32(buf, state);
      const out = new Array(count);
      for (let i = 0; i < count; i++) {
        out[i] = decodeValueAt(buf, state, depth + 1, typed);
      }
      return typed ? { tag: 5, value: out } : out;
    }
    case 6: {
      const count = readU32(buf, state);
      const out = typed ? [] : Object.create(null);
      for (let i = 0; i < count; i++) {
        const klen = readU32(buf, state);
        const key = decodeUtf8(readSlice(buf, state, klen));
        const value = decodeValueAt(buf, state, depth + 1, typed);
        if (typed) {
          out.push([key, value]);
        } else {
          out[key] = value;
        }
      }
      return typed ? { tag: 6, value: out } : out;
    }
    case 7: {
      const raw = readSlice(buf, state, 8);
      const f = raw.readDoubleLE(0);
      return typed ? { tag: 7, value: f } : f;
    }
    default:
      throw new Error(`invalid value tag in channel frame: ${tag}`);
  }
}

export function decodeValue(input) {
  const buf = Buffer.isBuffer(input) ? input : Buffer.from(input);
  if (buf.length === 0) {
    return null;
  }
  const state = { pos: 0 };
  const val = decodeValueAt(buf, state, 0, false);
  if (state.pos !== buf.length) {
    throw new Error("trailing bytes in channel value payload");
  }
  return val;
}

export function decodeValueTyped(input) {
  const buf = Buffer.isBuffer(input) ? input : Buffer.from(input);
  if (buf.length === 0) {
    return { tag: 0, value: null };
  }
  const state = { pos: 0 };
  const val = decodeValueAt(buf, state, 0, true);
  if (state.pos !== buf.length) {
    throw new Error("trailing bytes in channel value payload");
  }
  return val;
}

export function encodeWindowUpdate(creditBytes) {
  const b = Buffer.allocUnsafe(4);
  b.writeUInt32LE(creditBytes >>> 0, 0);
  return b;
}

export function decodeWindowUpdate(input) {
  const buf = Buffer.isBuffer(input) ? input : Buffer.from(input);
  if (buf.length !== 4) {
    return null;
  }
  return buf.readUInt32LE(0);
}

export function encodeRawFrame(frame) {
  const kind = frame.kind;
  if (!isValidFrameKind(kind)) {
    throw new Error(`invalid channel frame kind: ${kind}`);
  }
  const routeBytes = frame.route ? Buffer.from(frame.route, "utf8") : Buffer.alloc(0);
  if (routeBytes.length > MAX_ROUTE_BYTES) {
    throw new Error(`channel route exceeds limit: ${routeBytes.length}`);
  }
  const payload = frame.payload
    ? Buffer.isBuffer(frame.payload)
      ? frame.payload
      : Buffer.from(frame.payload)
    : Buffer.alloc(0);
  if (payload.length > MAX_PAYLOAD_BYTES) {
    throw new Error(`channel payload exceeds limit: ${payload.length}`);
  }

  const out = Buffer.allocUnsafe(HEADER_LEN + routeBytes.length + payload.length);
  MAGIC.copy(out, 0);
  out[4] = kind;
  out[5] = (frame.flags ?? 0) & 0xff;
  out[6] = (frame.ttl ?? 1) & 0xff;
  out[7] = (frame.hops ?? 0) & 0xff;
  out.writeUInt32LE((frame.conv_id ?? 0) >>> 0, 8);
  out.writeUInt32LE((frame.seq ?? 0) >>> 0, 12);
  out.writeUInt32LE((frame.deadline_ms ?? 0) >>> 0, 16);
  out.writeUInt16LE(routeBytes.length, 20);
  out.writeUInt16LE(0, 22);
  out.writeUInt32LE(payload.length, 24);
  if (routeBytes.length > 0) {
    routeBytes.copy(out, HEADER_LEN);
  }
  if (payload.length > 0) {
    payload.copy(out, HEADER_LEN + routeBytes.length);
  }
  return out;
}

export function makeValueFrame(kind, flags, ttl, convId, seq, route, value, deadlineMs = 0) {
  return {
    kind,
    flags,
    ttl,
    hops: 0,
    conv_id: convId,
    seq,
    deadline_ms: deadlineMs,
    route: route ?? "",
    payload: encodeValueVec(value),
  };
}

export class FrameDecoder {
  constructor() {
    this._buf = Buffer.alloc(0);
    this._head = 0;
  }

  pendingBytes() {
    return this._buf.subarray(this._head);
  }

  capacity() {
    return this._buf.length;
  }

  push(data) {
    const chunk = Buffer.isBuffer(data) ? data : Buffer.from(data);
    if (chunk.length === 0) {
      return;
    }
    if (this._head > 0 && this._head === this._buf.length) {
      this._buf = chunk;
      this._head = 0;
      return;
    }
    if (this._head === 0 && this._buf.length === 0) {
      this._buf = chunk;
      return;
    }
    const avail = this._buf.subarray(this._head);
    this._buf = Buffer.concat([avail, chunk]);
    this._head = 0;
  }

  nextFrame() {
    const avail = this._buf.subarray(this._head);
    if (avail.length < HEADER_LEN) {
      return null;
    }
    if (!avail.subarray(0, 4).equals(MAGIC)) {
      throw new Error(`bad channel frame magic: ${avail.subarray(0, 4).toString("hex")}`);
    }
    const kind = avail[4];
    if (!isValidFrameKind(kind)) {
      throw new Error(`invalid channel frame kind: ${kind}`);
    }
    const flags = avail[5];
    const ttl = avail[6];
    const hops = avail[7];
    const conv_id = avail.readUInt32LE(8);
    const seq = avail.readUInt32LE(12);
    const deadline_ms = avail.readUInt32LE(16);
    const routeLen = avail.readUInt16LE(20);
    if (routeLen > MAX_ROUTE_BYTES) {
      throw new Error(`channel route exceeds limit: ${routeLen}`);
    }
    const payloadLen = avail.readUInt32LE(24);
    if (payloadLen > MAX_PAYLOAD_BYTES) {
      throw new Error(`channel payload exceeds limit: ${payloadLen}`);
    }
    const routeEnd = HEADER_LEN + routeLen;
    const total = routeEnd + payloadLen;
    if (avail.length < total) {
      return null;
    }
    const route = routeLen > 0 ? decodeUtf8(avail.subarray(HEADER_LEN, routeEnd)) : "";
    const payload = Buffer.from(avail.subarray(routeEnd, total));

    this._head += total;
    if (this._head === this._buf.length) {
      this._buf = Buffer.alloc(0);
      this._head = 0;
    } else if (this._head >= DECODER_SHRINK_THRESHOLD) {
      this._buf = Buffer.from(this._buf.subarray(this._head));
      this._head = 0;
    }

    return { kind, flags, ttl, hops, conv_id, seq, deadline_ms, route, payload };
  }
}

export function fnv1a64(text) {
  let hash = 0xcbf29ce484222325n;
  const prime = 0x0100000001b3n;
  for (const byte of Buffer.from(text, "utf8")) {
    hash ^= BigInt(byte);
    hash = (hash * prime) & U64_MAX;
  }
  return hash;
}

function validIpv4(host) {
  const parts = host.split(".");
  if (parts.length !== 4) {
    return null;
  }
  const nums = [];
  for (const p of parts) {
    if (!/^\d+$/.test(p) || (p.length > 1 && p.startsWith("0"))) {
      return null;
    }
    const n = Number(p);
    if (n < 0 || n > 255) {
      return null;
    }
    nums.push(n);
  }
  return nums;
}

function validHost(host) {
  const ip = validIpv4(host);
  if (ip) {
    return !(ip[0] === 0 && ip[1] === 0 && ip[2] === 0 && ip[3] === 0);
  }
  if (!host || host.length > 253 || /^[0-9.]+$/.test(host)) {
    return false;
  }
  return host.split(".").every(
    (label) =>
      label.length > 0 &&
      label.length <= 63 &&
      /^[A-Za-z0-9]/.test(label) &&
      /[A-Za-z0-9]$/.test(label) &&
      /^[A-Za-z0-9-]+$/.test(label),
  );
}

function validWsPath(path) {
  for (let i = 0; i < path.length; i++) {
    const code = path.charCodeAt(i);
    if (code === 0x25) {
      if (i + 2 >= path.length) {
        return false;
      }
      const hex = path.slice(i + 1, i + 3);
      if (!/^[0-9A-Fa-f]{2}$/.test(hex)) {
        return false;
      }
      const decoded = parseInt(hex, 16);
      if (decoded < 0x21 || decoded > 0x7e || decoded === 0x5c) {
        return false;
      }
      i += 2;
    } else if (!/^[A-Za-z0-9\-._~!$&'()*+,;=:@/]$/.test(path[i])) {
      return false;
    }
  }
  return true;
}

function isUnspecifiedIpv6(host) {
  if (!net.isIPv6(host)) {
    return true;
  }
  const lower = host.toLowerCase();
  if (lower.startsWith("::ffff:")) {
    const tail = lower.slice(7);
    const v4 = validIpv4(tail);
    if (v4) {
      return v4[0] === 0 && v4[1] === 0 && v4[2] === 0 && v4[3] === 0;
    }
  }
  const parts = lower.split("::");
  if (parts.length > 2) {
    return true;
  }
  const left = parts[0] ? parts[0].split(":") : [];
  const right = parts[1] ? parts[1].split(":") : [];
  const all = [...left, ...right];
  return all.every((seg) => seg === "" || parseInt(seg, 16) === 0);
}

export function validMeshEndpoint(endpoint) {
  if (
    typeof endpoint !== "string" ||
    endpoint.length > MAX_ENDPOINT_LEN ||
    !/^[\x21-\x7e]+$/.test(endpoint) ||
    endpoint.includes("\\") ||
    endpoint.includes("?") ||
    endpoint.includes("#") ||
    endpoint.includes("@")
  ) {
    return false;
  }
  const sep = endpoint.indexOf("://");
  if (sep < 0) {
    return false;
  }
  const scheme = endpoint.slice(0, sep);
  const rest = endpoint.slice(sep + 3);
  const ws = scheme === "ws" || scheme === "wss";
  if (!ws && scheme !== "tcp" && scheme !== "tls") {
    return false;
  }
  const slash = rest.indexOf("/");
  let authority = rest;
  if (slash >= 0) {
    if (!ws || !validWsPath(rest.slice(slash + 1))) {
      return false;
    }
    authority = rest.slice(0, slash);
  }
  let host;
  let port;
  if (authority.startsWith("[")) {
    const close = authority.indexOf("]:");
    if (close < 0) {
      return false;
    }
    host = authority.slice(1, close);
    port = authority.slice(close + 2);
    if (isUnspecifiedIpv6(host)) {
      return false;
    }
  } else {
    const colon = authority.lastIndexOf(":");
    if (colon < 0) {
      return false;
    }
    host = authority.slice(0, colon);
    port = authority.slice(colon + 1);
    if (!validHost(host)) {
      return false;
    }
  }
  if (!host || !port || !/^\d+$/.test(port)) {
    return false;
  }
  const portNum = Number(port);
  return portNum >= 1 && portNum <= 65535;
}

export function encodeLsa(origin, incarnation, seq, neighbors = [], routes = []) {
  const inc = BigInt(incarnation);
  const sq = BigInt(seq);
  const nbrCount = Math.min(neighbors.length, 0xffff);
  const routeCount = Math.min(routes.length, 0xffff);
  const routeBufs = routes.slice(0, routeCount).map((r) => Buffer.from(r, "utf8"));
  let size = 2 + 8 + 8 + 2 + nbrCount * 2 + 2;
  for (const rb of routeBufs) {
    size += 2 + Math.min(rb.length, 0xffff);
  }
  const out = Buffer.allocUnsafe(size);
  let pos = 0;
  out.writeUInt16LE(origin & 0xffff, pos);
  pos += 2;
  out.writeBigUInt64LE(inc, pos);
  pos += 8;
  out.writeBigUInt64LE(sq, pos);
  pos += 8;
  out.writeUInt16LE(nbrCount, pos);
  pos += 2;
  for (let i = 0; i < nbrCount; i++) {
    out.writeUInt16LE(neighbors[i] & 0xffff, pos);
    pos += 2;
  }
  out.writeUInt16LE(routeCount, pos);
  pos += 2;
  for (const rb of routeBufs) {
    const rlen = Math.min(rb.length, 0xffff);
    out.writeUInt16LE(rlen, pos);
    pos += 2;
    rb.copy(out, pos, 0, rlen);
    pos += rlen;
  }
  return out;
}

export function encodeLsaWithEndpoints(
  origin,
  incarnation,
  seq,
  neighbors = [],
  routes = [],
  endpoints = [],
) {
  if (endpoints.length > MAX_LSA_ENDPOINTS || !endpoints.every(validMeshEndpoint)) {
    return null;
  }
  const base = encodeLsa(origin, incarnation, seq, neighbors, routes);
  if (endpoints.length === 0) {
    return base;
  }
  const epBufs = endpoints.map((e) => Buffer.from(e, "utf8"));
  let trailerSize = ENDPOINT_TRAILER.length + 1;
  for (const eb of epBufs) {
    trailerSize += 2 + eb.length;
  }
  const trailer = Buffer.allocUnsafe(trailerSize);
  let pos = 0;
  ENDPOINT_TRAILER.copy(trailer, pos);
  pos += ENDPOINT_TRAILER.length;
  trailer[pos++] = endpoints.length;
  for (const eb of epBufs) {
    trailer.writeUInt16LE(eb.length, pos);
    pos += 2;
    eb.copy(trailer, pos);
    pos += eb.length;
  }
  return Buffer.concat([base, trailer]);
}

export function decodeLsa(input) {
  const buf = Buffer.isBuffer(input) ? input : Buffer.from(input);
  let pos = 0;
  const need = (n) => {
    if (pos + n > buf.length) {
      return null;
    }
    const start = pos;
    pos += n;
    return buf.subarray(start, pos);
  };
  const originRaw = need(2);
  const incRaw = need(8);
  const seqRaw = need(8);
  const nbrCountRaw = need(2);
  if (!originRaw || !incRaw || !seqRaw || !nbrCountRaw) {
    return null;
  }
  const origin = originRaw.readUInt16LE(0);
  const incarnation = incRaw.readBigUInt64LE(0);
  const seq = seqRaw.readBigUInt64LE(0);
  const nbrCount = nbrCountRaw.readUInt16LE(0);
  const neighbors = [];
  for (let i = 0; i < nbrCount; i++) {
    const raw = need(2);
    if (!raw) {
      return null;
    }
    neighbors.push(raw.readUInt16LE(0));
  }
  const routeCountRaw = need(2);
  if (!routeCountRaw) {
    return null;
  }
  const routeCount = routeCountRaw.readUInt16LE(0);
  const routes = [];
  for (let i = 0; i < routeCount; i++) {
    const lenRaw = need(2);
    if (!lenRaw) {
      return null;
    }
    const rraw = need(lenRaw.readUInt16LE(0));
    if (!rraw) {
      return null;
    }
    try {
      routes.push(decodeUtf8(rraw));
    } catch {
      return null;
    }
  }
  const endpoints = [];
  if (pos !== buf.length) {
    const tr = need(ENDPOINT_TRAILER.length);
    if (!tr || !tr.equals(ENDPOINT_TRAILER)) {
      return null;
    }
    const countRaw = need(1);
    if (!countRaw) {
      return null;
    }
    const count = countRaw[0];
    if (count === 0 || count > MAX_LSA_ENDPOINTS) {
      return null;
    }
    for (let i = 0; i < count; i++) {
      const lenRaw = need(2);
      if (!lenRaw) {
        return null;
      }
      const len = lenRaw.readUInt16LE(0);
      if (len > MAX_ENDPOINT_LEN) {
        return null;
      }
      const eraw = need(len);
      if (!eraw) {
        return null;
      }
      let ep;
      try {
        ep = decodeUtf8(eraw);
      } catch {
        return null;
      }
      if (!validMeshEndpoint(ep)) {
        return null;
      }
      endpoints.push(ep);
    }
  }
  if (pos !== buf.length) {
    return null;
  }
  return { origin, incarnation, seq, neighbors, routes, endpoints };
}

export function encodeDbdSummary(entries) {
  const count = Math.min(entries.length, 0xffff);
  const out = Buffer.allocUnsafe(2 + count * 18);
  out.writeUInt16LE(count, 0);
  let pos = 2;
  for (let i = 0; i < count; i++) {
    const [origin, incarnation, seq] = entries[i];
    out.writeUInt16LE(origin & 0xffff, pos);
    out.writeBigUInt64LE(BigInt(incarnation), pos + 2);
    out.writeBigUInt64LE(BigInt(seq), pos + 10);
    pos += 18;
  }
  return out;
}

export function decodeDbdSummary(input) {
  const buf = Buffer.isBuffer(input) ? input : Buffer.from(input);
  if (buf.length < 2) {
    return null;
  }
  const count = buf.readUInt16LE(0);
  if (buf.length !== 2 + count * 18) {
    return null;
  }
  const out = [];
  let pos = 2;
  for (let i = 0; i < count; i++) {
    out.push([
      buf.readUInt16LE(pos),
      buf.readBigUInt64LE(pos + 2),
      buf.readBigUInt64LE(pos + 10),
    ]);
    pos += 18;
  }
  return out;
}

export function encodeEndpointDbd(entries) {
  const capped = entries.slice(0, 0xffff);
  const base = encodeDbdSummary(capped.map(([o, i, s]) => [o, i, s]));
  if (!capped.some((e) => e[3])) {
    return base;
  }
  const bitmapLen = Math.ceil(capped.length / 8);
  const trailer = Buffer.alloc(ENDPOINT_TRAILER.length + bitmapLen);
  ENDPOINT_TRAILER.copy(trailer, 0);
  for (let i = 0; i < capped.length; i++) {
    if (capped[i][3]) {
      trailer[ENDPOINT_TRAILER.length + (i >> 3)] |= 1 << (i & 7);
    }
  }
  return Buffer.concat([base, trailer]);
}

export function decodeEndpointDbd(input) {
  const buf = Buffer.isBuffer(input) ? input : Buffer.from(input);
  if (buf.length < 2) {
    return null;
  }
  const count = buf.readUInt16LE(0);
  const summaryLen = 2 + count * 18;
  if (buf.length < summaryLen) {
    return null;
  }
  const summary = decodeDbdSummary(buf.subarray(0, summaryLen));
  if (!summary) {
    return null;
  }
  const trailer = buf.subarray(summaryLen);
  let bitmap = null;
  if (trailer.length > 0) {
    if (trailer.length < ENDPOINT_TRAILER.length) {
      return null;
    }
    if (!trailer.subarray(0, ENDPOINT_TRAILER.length).equals(ENDPOINT_TRAILER)) {
      return null;
    }
    bitmap = trailer.subarray(ENDPOINT_TRAILER.length);
    if (bitmap.length !== Math.ceil(count / 8)) {
      return null;
    }
    const rem = count % 8;
    if (rem !== 0 && (bitmap[bitmap.length - 1] >> rem) !== 0) {
      return null;
    }
  }
  return summary.map(([o, i, s], idx) => [
    o,
    i,
    s,
    bitmap !== null && (bitmap[idx >> 3] & (1 << (idx & 7))) !== 0,
  ]);
}

export function isWsEndpoint(endpoint) {
  return endpoint.startsWith("ws://") || endpoint.startsWith("wss://");
}

export function parseEndpoint(endpoint) {
  if (endpoint.startsWith("unix://")) {
    return { scheme: "unix", path: endpoint.slice("unix://".length) };
  }
  if (endpoint.startsWith("unix:")) {
    return { scheme: "unix", path: endpoint.slice("unix:".length) };
  }
  if (endpoint.startsWith("/") || endpoint.startsWith("./")) {
    return { scheme: "unix", path: endpoint };
  }
  const u = new URL(endpoint);
  const scheme = u.protocol.slice(0, -1);
  if (scheme !== "tcp" && scheme !== "tls" && scheme !== "ws" && scheme !== "wss") {
    throw new Error(`unsupported FCH1 endpoint scheme: ${scheme}`);
  }
  const defaultPort = scheme === "wss" || scheme === "tls" ? 443 : 80;
  const port = u.port ? Number(u.port) : defaultPort;
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`invalid port in endpoint: ${endpoint}`);
  }
  const host = u.hostname.replace(/^\[|\]$/g, "");
  return {
    scheme,
    host,
    port,
    path: `${u.pathname || "/"}${u.search || ""}`,
    hostHeader: u.port ? `${u.hostname}:${u.port}` : u.hostname,
  };
}

function buildTlsOptions(parsed, tlsOpts = {}) {
  const out = {
    host: parsed.host,
    port: parsed.port,
    minVersion: "TLSv1.3",
  };
  if (tlsOpts.cert) out.cert = tlsOpts.cert;
  if (tlsOpts.key) out.key = tlsOpts.key;
  if (tlsOpts.ca) out.ca = tlsOpts.ca;
  if (tlsOpts.serverName) out.servername = tlsOpts.serverName;
  else if (!net.isIP(parsed.host)) out.servername = parsed.host;
  if (tlsOpts.rejectUnauthorized !== undefined) {
    out.rejectUnauthorized = tlsOpts.rejectUnauthorized;
  }
  return out;
}

function encodeWsClientFrame(opcode, payload, fin = true) {
  const mask = crypto.randomBytes(4);
  const len = payload.length;
  let hdr;
  if (len < 126) {
    hdr = Buffer.allocUnsafe(6);
    hdr[1] = 0x80 | len;
  } else if (len <= 0xffff) {
    hdr = Buffer.allocUnsafe(8);
    hdr[1] = 0x80 | 126;
    hdr.writeUInt16BE(len, 2);
  } else {
    hdr = Buffer.allocUnsafe(14);
    hdr[1] = 0x80 | 127;
    hdr.writeBigUInt64BE(BigInt(len), 2);
  }
  hdr[0] = (fin ? 0x80 : 0x00) | (opcode & 0x0f);
  mask.copy(hdr, hdr.length - 4);
  const masked = Buffer.allocUnsafe(len);
  for (let i = 0; i < len; i++) {
    masked[i] = payload[i] ^ mask[i & 3];
  }
  return Buffer.concat([hdr, masked]);
}

async function openWsTransport(parsed, opts) {
  const socket = await new Promise((resolve, reject) => {
    const s =
      parsed.scheme === "wss"
        ? tls.connect(buildTlsOptions(parsed, opts.tls))
        : net.createConnection({ host: parsed.host, port: parsed.port });
    const onErr = (err) => reject(err);
    s.once("error", onErr);
    s.once(parsed.scheme === "wss" ? "secureConnect" : "connect", () => {
      s.removeListener("error", onErr);
      resolve(s);
    });
  });

  const key = crypto.randomBytes(16).toString("base64");
  const expectedAccept = crypto
    .createHash("sha1")
    .update(key + WS_GUID)
    .digest("base64");

  const lines = [
    `GET ${parsed.path} HTTP/1.1`,
    `Host: ${parsed.hostHeader}`,
    "Upgrade: websocket",
    "Connection: Upgrade",
    `Sec-WebSocket-Key: ${key}`,
    "Sec-WebSocket-Version: 13",
  ];
  for (const [k, v] of Object.entries(opts.wsHeaders ?? {})) {
    lines.push(`${k}: ${v}`);
  }
  socket.write(`${lines.join("\r\n")}\r\n\r\n`);

  const leftover = await new Promise((resolve, reject) => {
    let head = Buffer.alloc(0);
    const cleanup = () => {
      socket.removeListener("data", onData);
      socket.removeListener("error", onError);
      socket.removeListener("close", onClose);
    };
    const onError = (err) => {
      cleanup();
      reject(err);
    };
    const onClose = () => {
      cleanup();
      reject(new Error("WebSocket handshake closed before 101 Switching Protocols"));
    };
    const onData = (chunk) => {
      head = Buffer.concat([head, chunk]);
      const idx = head.indexOf("\r\n\r\n");
      if (idx < 0) {
        if (head.length > 65536) {
          cleanup();
          socket.destroy();
          reject(new Error("WebSocket handshake header exceeded 64 KiB"));
        }
        return;
      }
      const headerText = head.subarray(0, idx).toString("latin1");
      const rest = head.subarray(idx + 4);
      const headerLines = headerText.split("\r\n");
      if (!/^HTTP\/1\.1 101\b/.test(headerLines[0] ?? "")) {
        cleanup();
        socket.destroy();
        reject(new Error(`WebSocket upgrade rejected: ${headerLines[0] ?? ""}`));
        return;
      }
      let accept = null;
      for (let i = 1; i < headerLines.length; i++) {
        const colon = headerLines[i].indexOf(":");
        if (colon > 0) {
          const name = headerLines[i].slice(0, colon).trim().toLowerCase();
          if (name === "sec-websocket-accept") {
            accept = headerLines[i].slice(colon + 1).trim();
          }
        }
      }
      if (accept !== expectedAccept) {
        cleanup();
        socket.destroy();
        reject(new Error("WebSocket Sec-WebSocket-Accept mismatch"));
        return;
      }
      cleanup();
      resolve(rest);
    };
    socket.on("data", onData);
    socket.once("error", onError);
    socket.once("close", onClose);
  });

  let rxBuf = Buffer.alloc(0);
  let fragChunks = [];
  let inFrag = false;
  let onBytes = () => {};
  let onError = () => {};
  let onClose = () => {};

  const drainWs = () => {
    while (rxBuf.length >= 2) {
      const b0 = rxBuf[0];
      const b1 = rxBuf[1];
      const fin = (b0 & 0x80) !== 0;
      const opcode = b0 & 0x0f;
      const masked = (b1 & 0x80) !== 0;
      let len = b1 & 0x7f;
      let off = 2;
      if (len === 126) {
        if (rxBuf.length < 4) return;
        len = rxBuf.readUInt16BE(2);
        off = 4;
      } else if (len === 127) {
        if (rxBuf.length < 10) return;
        const bigLen = rxBuf.readBigUInt64BE(2);
        if (bigLen > BigInt(MAX_PAYLOAD_BYTES + MAX_ROUTE_BYTES + HEADER_LEN + 1024)) {
          throw new Error(`WebSocket frame too large: ${bigLen}`);
        }
        len = Number(bigLen);
        off = 10;
      }
      const maskLen = masked ? 4 : 0;
      if (rxBuf.length < off + maskLen + len) return;
      let payload = Buffer.from(rxBuf.subarray(off + maskLen, off + maskLen + len));
      if (masked) {
        const mask = rxBuf.subarray(off, off + 4);
        for (let i = 0; i < payload.length; i++) {
          payload[i] ^= mask[i & 3];
        }
      }
      rxBuf = rxBuf.subarray(off + maskLen + len);

      if (opcode === 0x1) {
        throw new Error("FCH1 WebSocket protocol error: text frames are forbidden");
      }
      if (opcode === 0x2) {
        if (inFrag) {
          throw new Error("WebSocket protocol error: unexpected binary frame during fragment");
        }
        if (fin) {
          onBytes(payload);
        } else {
          inFrag = true;
          fragChunks = [payload];
        }
      } else if (opcode === 0x0) {
        if (!inFrag) {
          throw new Error("WebSocket protocol error: unexpected continuation frame");
        }
        fragChunks.push(payload);
        if (fin) {
          const full = Buffer.concat(fragChunks);
          fragChunks = [];
          inFrag = false;
          onBytes(full);
        }
      } else if (opcode === 0x9) {
        if (!socket.destroyed) {
          socket.write(encodeWsClientFrame(0x0a, payload, true));
        }
      } else if (opcode === 0x0a) {
        // Pong ignored.
      } else if (opcode === 0x8) {
        if (!socket.destroyed) {
          socket.end(encodeWsClientFrame(0x08, Buffer.alloc(0), true));
        }
        return;
      } else {
        throw new Error(`WebSocket protocol error: unsupported opcode ${opcode}`);
      }
    }
  };

  socket.on("data", (chunk) => {
    try {
      rxBuf = rxBuf.length === 0 ? chunk : Buffer.concat([rxBuf, chunk]);
      drainWs();
    } catch (err) {
      socket.destroy();
      onError(err);
    }
  });
  socket.on("error", (err) => onError(err));
  socket.on("close", () => onClose());

  return {
    write(buf) {
      if (socket.destroyed) return;
      if (buf.length <= WS_CHUNK_BYTES) {
        socket.write(encodeWsClientFrame(0x2, buf, true));
        return;
      }
      for (let off = 0; off < buf.length; off += WS_CHUNK_BYTES) {
        const end = Math.min(off + WS_CHUNK_BYTES, buf.length);
        const first = off === 0;
        const last = end === buf.length;
        socket.write(encodeWsClientFrame(first ? 0x2 : 0x0, buf.subarray(off, end), last));
      }
    },
    close() {
      if (!socket.destroyed) {
        socket.end(encodeWsClientFrame(0x8, Buffer.alloc(0), true));
      }
    },
    attach(handlers) {
      onBytes = handlers.onBytes;
      onError = handlers.onError;
      onClose = handlers.onClose;
      if (leftover.length > 0) {
        try {
          rxBuf = leftover;
          drainWs();
        } catch (err) {
          socket.destroy();
          onError(err);
        }
      }
    },
  };
}

function openStreamTransport(parsed, opts) {
  return new Promise((resolve, reject) => {
    let socket;
    if (parsed.scheme === "unix") {
      socket = net.createConnection({ path: parsed.path });
    } else if (parsed.scheme === "tls") {
      socket = tls.connect(buildTlsOptions(parsed, opts.tls));
    } else {
      socket = net.createConnection({ host: parsed.host, port: parsed.port });
    }
    const connectEvent = parsed.scheme === "tls" ? "secureConnect" : "connect";
    const onErr = (err) => reject(err);
    socket.once("error", onErr);
    socket.once(connectEvent, () => {
      socket.removeListener("error", onErr);
      resolve({
        write(buf) {
          if (!socket.destroyed) {
            socket.write(buf);
          }
        },
        close() {
          if (!socket.destroyed) {
            socket.end();
          }
        },
        attach(handlers) {
          socket.on("data", handlers.onBytes);
          socket.on("error", handlers.onError);
          socket.on("close", handlers.onClose);
        },
      });
    });
  });
}

export class Fch1Connection {
  constructor(transport) {
    this._transport = transport;
    this._decoder = new FrameDecoder();
    this._onFrame = () => {};
    this._onError = () => {};
    this._onClose = () => {};
    this._closing = false;
    this._closed = false;

    this._transport.attach({
      onBytes: (chunk) => {
        try {
          this._decoder.push(chunk);
          let frame;
          while ((frame = this._decoder.nextFrame()) !== null) {
            this._onFrame(frame);
          }
        } catch (err) {
          this._onError(err);
          this.close();
        }
      },
      onError: (err) => this._onError(err),
      onClose: () => {
        if (!this._closed) {
          this._closed = true;
          this._onClose();
        }
      },
    });
  }

  onFrame(handler) {
    this._onFrame = handler;
  }

  onError(handler) {
    this._onError = handler;
  }

  onClose(handler) {
    this._onClose = handler;
  }

  sendFrame(frame) {
    if (this._closing || this._closed) {
      return;
    }
    this._transport.write(encodeRawFrame(frame));
  }

  close() {
    if (this._closing || this._closed) {
      return;
    }
    this._closing = true;
    this._transport.close();
  }
}

export async function connectFch1(endpoint, opts = {}) {
  const parsed = parseEndpoint(endpoint);
  const transport =
    parsed.scheme === "ws" || parsed.scheme === "wss"
      ? await openWsTransport(parsed, opts)
      : await openStreamTransport(parsed, opts);
  return new Fch1Connection(transport);
}
